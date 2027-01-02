"""VNCCS Character Generator.

Replacement node for the Step 1 Pose Generation -> Upscaler -> BG Remove
subgraph chain. It executes the same processing stages internally and exposes a
DOM widget for stage previews/settings.
"""
from ..operation_logger import log_event, log_stage, logged_operation, log_prompts, log_pipe_assets

from .generator_context import _LIVE_GENERATOR_CONTEXTS, _generator_context_key, _remember_generator_context, _get_generator_context, scoped_cache_dir, _forget_generator_context, generator_execution_lock, serialized_generator
from .progress_state import begin_progress, record_progress, progress_snapshot, PROGRESS_EPOCH
from .preview_runtime import run_preview_job
from .additional_poses import destination as additional_poses_destination, sprite_paths as additional_pose_sprite_paths

import base64
import gc
import io
import json
import math
import os
import random
import re
import shutil
import threading
import uuid
import time
from copy import deepcopy
from urllib.parse import urlencode

import numpy as np
import torch
import torch.nn.functional as F
from aiohttp import web
from PIL import Image, ImageOps

try:
    import folder_paths
except Exception:  # pragma: no cover - ComfyUI runtime import
    folder_paths = None

try:
    import nodes as comfy_nodes
except Exception:  # pragma: no cover
    comfy_nodes = None

try:
    import server
except Exception:  # pragma: no cover
    server = None

try:
    import comfy.model_management as model_management
except Exception:  # pragma: no cover
    model_management = None

from .runtime_cleanup import inference_stage, invoke_node
from .runtime_model_download import ensure_runtime_model
from . import h3_image
from .h3_still import h3_still_samples, require_h3_still_support
from .vnccs_pipe import VNCCS_Pipe
from .vnccs_flux_klein_encoder import VNCCS_Flux_Klein_Encoder, _image_dimensions
from .vnccs_control_center import (
    H3_LUCID_DREAMS,
    _model_file_for_load,
    _apply_lora_standard,
    _find_model_on_disk,
    _rel_within_folder,
    _entry_kind,
    _resolve_model_download_path,
    _validate_downloaded_model_file,
    _create_download_staging_file,
    _download_with_progress,
)
from .qi2_viggle import viggle_turbo_sigmas
from .snapback import VNCCSSnapback, _premultiply, _unpremultiply
from .vnccs_utils import VNCCSChromaKey, VNCCS_MaskExtractor, _flatten_image_tensors, _as_bool, _ensure_float01
from ..utils import (
    atomic_output_path,
    basename_agnostic,
    base_output_dir,
    character_dir,
    ensure_safe_name,
    is_path_under,
    load_character_info,
    load_config,
    require_existing_costume,
    normalize_filesystem_path,
    safe_join_under,
    staged_image_batch,
    image_publication,
    archive_current_image_batch,
    privileged_route,
    character_storage_lock,
    _link_or_copy,
)


SEEDVR_ATTENTION_MODES = ("sdpa", "flash_attn_2", "flash_attn_3", "sageattn_2", "sageattn_3")
SEEDVR_HF_REPO = "Comfy-Org/SeedVR2"
SEEDVR_HF_REVISION = "a457bf495efbd40ea92f699f7d2b5d2febeca176"
SEEDVR_MODEL_FILES = (
    "seedvr2_3b_fp16.safetensors",
    "seedvr2_3b_fp8_e4m3fn.safetensors",
    "seedvr2_7b_fp16.safetensors",
    "seedvr2_7b_fp8_e4m3fn_mixed_block35_fp16.safetensors",
    "seedvr2_7b_sharp_fp16.safetensors",
    "seedvr2_7b_sharp_fp8_e4m3fn_mixed_block35_fp16.safetensors",
)
SEEDVR_VAE_FILES = ("ema_vae_fp16.safetensors",)
_SEEDVR_DOWNLOAD_STATUS = {}
_SEEDVR_DOWNLOAD_LOCK = threading.Lock()
_DEFAULT_FACE_DETECTOR = "bbox/face_yolov8m.pt"
_DEFAULT_FACE_SAM = "sam_vit_b_01ec64.pth"
MAX_SEED = 0xFFFFFFFFFFFFFFFF
REGENERATE_SEED_SHIFT_MAX = 1_000_000
UPSCALER_STAGES = {"upscaler", "source_upscaler", "original_upscaler", "naked_upscaler"}


def _available_seedvr_attention_modes():
    modes = ["sdpa"]
    try:
        from flash_attn import flash_attn_varlen_func as _flash_attn_v2
        import flash_attn_2_cuda as _flash_attn_v2_cuda
        if _flash_attn_v2 and _flash_attn_v2_cuda:
            modes.append("flash_attn_2")
    except (ImportError, OSError, RuntimeError, ValueError):
        pass
    try:
        from flash_attn_interface import flash_attn_varlen_func as _flash_attn_v3
        modes.append("flash_attn_3")
    except (ImportError, OSError, RuntimeError, ValueError):
        pass
    try:
        from sageattention import sageattn_varlen as _sageattn_v2
        modes.append("sageattn_2")
    except (ImportError, OSError, RuntimeError, ValueError):
        pass
    try:
        from sageattn3 import sageattn3_blackwell as _sageattn_v3
        modes.append("sageattn_3")
    except (ImportError, OSError, RuntimeError, ValueError):
        try:
            from sageattention import sageattn_blackwell as _sageattn_v3
            modes.append("sageattn_3")
        except (ImportError, OSError, RuntimeError, ValueError):
            pass
    return modes


def _detect_seedvr_attention_mode():
    available = set(_available_seedvr_attention_modes())
    for mode in ("flash_attn_3", "flash_attn_2", "sageattn_3", "sageattn_2", "sdpa"):
        if mode in available:
            return mode
    return "sdpa"


def _coerce_image_batch(item):
    if not torch.is_tensor(item):
        return None
    tensor = item
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 4:
        return None
    if tensor.shape[-1] not in (1, 3, 4):
        raise ValueError("Expected grayscale, RGB or RGBA images")
    return _ensure_float01(tensor)


def _resize_image_batch(batch, target_hw, mode="bilinear"):
    if not torch.is_tensor(batch) or batch.ndim != 4 or target_hw is None:
        return batch
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    if target_h <= 0 or target_w <= 0 or (batch.shape[1], batch.shape[2]) == (target_h, target_w):
        return batch
    resize_mode = str(mode or "bilinear")
    kwargs = {"align_corners": False} if resize_mode in {"bilinear", "bicubic"} else {}
    resized = torch.nn.functional.interpolate(
        batch.movedim(-1, 1),
        size=(target_h, target_w),
        mode=resize_mode,
        **kwargs,
    )
    return resized.movedim(1, -1).clamp(0.0, 1.0)


def _normalize_channels(batch, target_channels):
    if not torch.is_tensor(batch) or batch.ndim != 4:
        return batch
    channels = batch.shape[-1]
    if channels == target_channels:
        return batch
    if channels > target_channels:
        return batch[..., :target_channels]
    if channels == 1 and target_channels >= 3:
        rgb = batch.expand(-1, -1, -1, 3)
        if target_channels == 4:
            alpha = torch.ones((*rgb.shape[:-1], 1), dtype=rgb.dtype, device=rgb.device)
            return torch.cat([rgb, alpha], dim=-1)
        return rgb
    pad_channels = target_channels - channels
    if target_channels == 4 and channels == 3:
        pad = torch.ones((*batch.shape[:-1], 1), dtype=batch.dtype, device=batch.device)
    else:
        pad = torch.zeros((*batch.shape[:-1], pad_channels), dtype=batch.dtype, device=batch.device)
    return torch.cat([batch, pad], dim=-1)


def normalize_image_batch(items, target_hw=None, mode="bilinear", stage="batch"):
    tensors = [_coerce_image_batch(item) for item in _flatten_image_tensors(items)]
    tensors = [item for item in tensors if item is not None]
    if not tensors:
        return None

    if target_hw is None:
        target_hw = (int(tensors[0].shape[1]), int(tensors[0].shape[2]))

    target_channels = max(int(item.shape[-1]) for item in tensors)
    if target_channels not in (1, 3, 4):
        target_channels = 4 if target_channels > 3 else 3

    shapes = [(int(item.shape[1]), int(item.shape[2]), int(item.shape[3])) for item in tensors]
    target_shape = (int(target_hw[0]), int(target_hw[1]), target_channels)
    if any(shape != target_shape for shape in shapes):
        log_event("diagnostic", component="Generator", level="debug", message=f'Normalizing {stage}: {len(tensors)} image(s), shapes={shapes}, target={target_shape}')

    normalized = []
    for item in tensors:
        item = _normalize_channels(item, target_channels)
        item = _resize_image_batch(item, target_hw, mode=mode)
        normalized.append(item)
    return torch.cat(normalized, dim=0)


def resize_mask_batch(mask, target_hw, mode="bilinear"):
    if mask is None or target_hw is None:
        return mask
    if not torch.is_tensor(mask):
        return mask
    item = mask
    if item.ndim == 2:
        item = item.unsqueeze(0)
    if item.ndim == 3:
        item = item.unsqueeze(1)
    elif item.ndim == 4 and item.shape[-1] == 1:
        item = item.movedim(-1, 1)
    elif item.ndim == 4 and item.shape[1] != 1:
        item = item[:, :1]
    if item.ndim != 4:
        return mask
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    if (item.shape[-2], item.shape[-1]) != (target_h, target_w):
        resize_mode = str(mode or "bilinear")
        kwargs = {"align_corners": False} if resize_mode in {"bilinear", "bicubic"} else {}
        item = torch.nn.functional.interpolate(
            item.float(),
            size=(target_h, target_w),
            mode=resize_mode,
            **kwargs,
        )
    return item[:, 0].clamp(0.0, 1.0)


def _qi2_reference_image(image):
    if not torch.is_tensor(image) or image.ndim not in {3, 4} or image.shape[-1] not in {3, 4}:
        raise ValueError("Qwen Image 2.1 references must be RGB or RGBA IMAGE tensors.")
    if image.numel() == 0:
        raise ValueError("Qwen Image 2.1 references must contain a non-empty image.")
    if image.shape[-1] == 4:
        alpha = image[..., 3:4].clamp(0.0, 1.0)
        return image[..., :3] * alpha + (1.0 - alpha)
    return image


def _first_tensor(value):
    if isinstance(value, tuple):
        value = value[0]
    if isinstance(value, list):
        if not value:
            return None
        normalized = normalize_image_batch(value, stage="preview")
        if normalized is not None:
            return normalized
        return value[0]
    return value


@inference_stage()
def _call_comfy_node(class_name, **kwargs):
    vnccs_node_id = kwargs.pop("_vnccs_node_id", None)
    mappings = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", {}) if comfy_nodes else {}
    cls = mappings.get(class_name)
    if cls is None:
        cls = {"VNCCS_Flux_Klein_Encoder": VNCCS_Flux_Klein_Encoder}.get(class_name)
    if vnccs_node_id != "background_creator":
        if class_name in {"TextEncodeQwenImage21", "MiniMaxH3ReferenceToVideo", "MiniMaxH3ImageConditioning"}:
            log_prompts(class_name, positive=kwargs.get("prompt"), negative=kwargs.get("negative_prompt"))
        elif class_name == "TextGenerate":
            options = kwargs.get("sampling_mode")
            if isinstance(options, dict):
                log_event("generation_settings", context="Text generation settings", max_length=kwargs.get("max_length"),
                          seed=options.get("seed"), temperature=options.get("temperature"),
                          top_k=options.get("top_k"), top_p=options.get("top_p"))
            if kwargs.get("system_prompt") is None:
                # These rewriters combine a long system template with the user request.
                # Their callers log the original request separately.
                log_event("prompts", context="Text generation", user=kwargs.get("prompt"),
                          level="debug", truncate=False, display_text=kwargs.get("prompt"))
            else:
                log_prompts("Text generation", system=kwargs["system_prompt"], user=kwargs.get("prompt"))
    return invoke_node(cls, class_name, kwargs, node_id=vnccs_node_id)


def apply_viggle_turbo_lora(model, lora_name, strength=1.0):
    """Apply Viggle through ComfyUI so DynamicVRAM owns every adapter tensor."""
    patched = _call_comfy_node(
        "LoraLoaderModelOnly",
        model=model,
        lora_name=lora_name,
        strength_model=strength,
    )[0]
    log_event("lora_applied", model=lora_name, strength=strength, clip_strength=0.0)
    return patched


def _h3_memory_label(model):
    device = getattr(model, "load_device", None)
    if device is None or not torch.cuda.is_available():
        return ""
    device = torch.device(device)
    if device.type != "cuda":
        return ""
    free, total = torch.cuda.mem_get_info(device)
    mib = 1024 ** 2
    return (
        f"; CUDA allocated {torch.cuda.memory_allocated(device) / mib:.0f} MiB"
        f", reserved {torch.cuda.memory_reserved(device) / mib:.0f} MiB"
        f", device free {free / mib:.0f}/{total / mib:.0f} MiB"
    )


def _tensor_to_png_data_url(image, max_items=12):
    image = _first_tensor(image)
    if image is None or not torch.is_tensor(image):
        return None
    try:
        tensor = image.detach().cpu().clamp(0, 1)
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        previews = []
        for item in tensor[:max_items]:
            array = (item.numpy() * 255).astype(np.uint8)
            mode = "RGBA" if array.shape[-1] == 4 else "RGB"
            pil = Image.fromarray(array, mode=mode)
            buffer = io.BytesIO()
            pil.save(buffer, format="PNG")
            previews.append("data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"))
        return previews
    except Exception:
        return None


def _safe_cache_part(value, fallback="node"):
    value = str(value or "").strip() or fallback
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value)
    return safe or fallback


def _is_under(base, path):
    return is_path_under(base, path)


def _safe_character_root(character_name=""):
    character_name = str(character_name or "").strip()
    if not character_name:
        return None
    try:
        return character_dir(character_name)
    except Exception:
        return None


def _character_cache_dir_from_sheets_path(sheets_path, character_name="", unique_id=None, scope=None):
    character_root = _character_root_from_sheets_path(sheets_path, character_name)
    if not character_root:
        return None
    if unique_id:
        return scoped_cache_dir(os.path.join(character_root, "cache", "poses", _safe_cache_part(unique_id)), scope)
    return scoped_cache_dir(os.path.join(character_root, "cache", "poses", "shared"), scope)


def _character_root_from_sheets_path(sheets_path, character_name=""):
    fallback_root = _safe_character_root(character_name)
    if isinstance(sheets_path, list):
        sheets_path = sheets_path[0] if sheets_path else ""
    sheets_path = normalize_filesystem_path(sheets_path)
    if sheets_path:
        abs_sheets_path = os.path.abspath(sheets_path)
        output_root = base_output_dir()
        if _is_under(output_root, abs_sheets_path):
            parts = os.path.relpath(abs_sheets_path, output_root).split(os.sep)
            if len(parts) > 1 and parts[1] == "Sheets":
                return safe_join_under(output_root, parts[0])
            if os.path.isdir(abs_sheets_path):
                return abs_sheets_path
        elif fallback_root:
            return fallback_root

    return fallback_root


def _safe_cache_dir(cache_dir):
    if not cache_dir:
        return ""
    cache_abs = os.path.abspath(normalize_filesystem_path(cache_dir))
    if "cache" not in normalize_filesystem_path(cache_abs).split(os.sep):
        return ""
    roots = [base_output_dir()]
    if folder_paths is not None:
        roots.append(os.path.join(folder_paths.get_output_directory(), "VNCCS", "Backgrounds"))
    for root in roots:
        if _is_under(root, cache_abs):
            try:
                return safe_join_under(root, os.path.relpath(cache_abs, root))
            except ValueError:
                return ""
    return ""


def _safe_existing_character_image_path(path, character_name=""):
    path = normalize_filesystem_path(path)
    if not path:
        return ""
    root = _safe_character_root(character_name)
    if not root:
        return ""
    abs_path = os.path.abspath(path)
    if not _is_under(root, abs_path) or not os.path.exists(abs_path):
        return ""
    try:
        abs_path = safe_join_under(root, os.path.relpath(abs_path, root))
    except ValueError:
        return ""
    parts = os.path.relpath(abs_path, root).split(os.sep)
    if parts[0] == "Sheets":
        log_event("diagnostic", component="Generator", level="debug", message=f'Ignoring deprecated sheet image source: {abs_path}')
        return ""
    if os.path.splitext(abs_path)[1].lower() not in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
        return ""
    return abs_path


def _safe_emotion_output_prefix(prefix, character_name="", root_name="Sprites"):
    prefix = normalize_filesystem_path(prefix)
    if not prefix:
        return ""
    root = _safe_character_root(character_name)
    if not root:
        return ""
    output_root = os.path.join(root, root_name)
    abs_prefix = os.path.abspath(prefix)
    if not _is_under(output_root, abs_prefix):
        return ""
    try:
        return safe_join_under(root, root_name, os.path.relpath(abs_prefix, output_root))
    except ValueError:
        return ""


def _safe_sprite_set(value, fallback="Naked"):
    try:
        return ensure_safe_name(str(value or fallback).strip() or fallback, "sprite_set")
    except Exception:
        return fallback


def _costume_name_from_sheets_path(sheets_path, fallback="Naked"):
    if isinstance(sheets_path, list):
        sheets_path = sheets_path[0] if sheets_path else ""
    character_root = _character_root_from_sheets_path(sheets_path)
    if character_root:
        parts = os.path.relpath(os.path.abspath(normalize_filesystem_path(sheets_path)), character_root).split(os.sep)
        if len(parts) > 1 and parts[0] == "Sheets":
            return _safe_sprite_set(parts[1], fallback)
    return _safe_sprite_set(fallback, "Naked")


def _view_url_for_output_path(path):
    if folder_paths is None:
        return None
    try:
        output_dir = os.path.abspath(folder_paths.get_output_directory())
        abs_path = os.path.abspath(path)
        rel = os.path.relpath(abs_path, output_dir)
        if rel.startswith(".."):
            return None
        subfolder = os.path.dirname(rel).replace(os.sep, "/")
        query = urlencode({
            "filename": os.path.basename(rel),
            "subfolder": subfolder,
            "type": "output",
            "t": os.stat(abs_path).st_mtime_ns,
        })
        return f"/view?{query}"
    except Exception:
        return None


def _tensor_to_preview_urls(image, unique_id, stage, cache_dir=None, max_items=12, start_index=0):
    image = _first_tensor(image)
    if image is None or not torch.is_tensor(image):
        return None
    cache_dir = _safe_cache_dir(cache_dir)
    if not cache_dir or folder_paths is None:
        return _tensor_to_png_data_url(image, max_items=max_items)

    try:
        tensor = image.detach().cpu().clamp(0, 1)
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)

        out_dir = cache_dir
        os.makedirs(out_dir, exist_ok=True)

        previews = []
        for index, item in enumerate(tensor[:max_items], start=int(start_index) + 1):
            array = (item.numpy() * 255).astype(np.uint8)
            mode = "RGBA" if array.shape[-1] == 4 else "RGB"
            pil = Image.fromarray(array, mode=mode)
            filename = f"{stage}_{index:02d}.png"
            path = safe_join_under(out_dir, filename)
            pil.save(path, format="PNG")
            previews.append(_view_url_for_output_path(path) or path)
        return previews
    except Exception:
        return _tensor_to_png_data_url(image, max_items=max_items)


def _rotate_preview_cache(cache_dir):
    cache_dir = _safe_cache_dir(cache_dir)
    if not cache_dir:
        return
    image_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    try:
        os.makedirs(cache_dir, exist_ok=True)
        version_dir = os.path.join(cache_dir, "V1")
        if os.path.isdir(version_dir):
            shutil.rmtree(version_dir)

        files = [
            filename for filename in os.listdir(cache_dir)
            if (os.path.isfile(os.path.join(cache_dir, filename))
                and os.path.splitext(filename)[1].lower() in image_exts)
            or (filename in UPSCALER_STAGES and os.path.isdir(safe_join_under(cache_dir, filename)))
        ]
        if not files:
            return

        os.makedirs(version_dir, exist_ok=True)
        for filename in files:
            os.replace(os.path.join(cache_dir, filename), os.path.join(version_dir, filename))
    except Exception as exc:
        log_event('warning', component='Generator', level='warning', message=f"Failed to rotate cache directory '{cache_dir}': {exc}", error=str(exc))


def _cached_image_dir(cache_dir, key):
    cache_dir = _safe_cache_dir(cache_dir)
    if not cache_dir:
        return ""
    safe_key = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in str(key))
    try:
        return safe_join_under(cache_dir, "_stage_cache", f"{safe_key}.images")
    except ValueError:
        return ""


def _save_cached_images(cache_dir, key, images):
    if not cache_dir or not torch.is_tensor(images):
        return False
    directory = _cached_image_dir(cache_dir, key)
    if not directory:
        raise OSError("No writable generator image cache path")
    if images.ndim != 4 or not images.shape[0] or images.shape[-1] not in (1, 3, 4):
        raise ValueError("Generator cache requires a non-empty grayscale, RGB, or RGBA image batch")
    count = images.shape[0]

    def remove_obsolete_frames(staged, _backup):
        for name in os.listdir(staged):
            if re.fullmatch(r"[0-9]{4,}\.png", name) and int(name[:-4]) > count:
                os.unlink(os.path.join(staged, name))

    with staged_image_batch(directory, version_existing=False, before_publish=remove_obsolete_frames) as staged:
        for index, image in enumerate(images, start=1):
            pixels = image.detach().cpu().float().clamp(0, 1).numpy()
            if pixels.shape[-1] == 1:
                frame = Image.fromarray((pixels[..., 0] * 65535).round().astype(np.uint16))
            else:
                frame = Image.fromarray((pixels * 255).astype(np.uint8))
            frame.save(os.path.join(staged, f"{index:04d}.png"), format="PNG")
        with open(os.path.join(staged, "count"), "w", encoding="ascii") as handle:
            handle.write(str(count))
    return True


def _load_cached_images(cache_dir, key):
    directory = _cached_image_dir(cache_dir, key)
    if not directory:
        return None
    try:
        with character_storage_lock(directory):
            if not os.path.isdir(directory):
                return None
            with open(safe_join_under(directory, "count"), encoding="ascii") as handle:
                count = int(handle.read())
            if not 0 < count < len(os.listdir(directory)):
                raise ValueError("Invalid cached image count")
            for index in range(count):
                path = safe_join_under(directory, f"{index + 1:04d}.png")
                with Image.open(path, formats=["PNG"]) as image:
                    if image.mode in ("I", "I;16"):
                        pixels = np.array(image, dtype=np.float32)[..., None] / 65535.0
                    elif image.mode in ("RGB", "RGBA"):
                        pixels = np.array(image, dtype=np.float32) / 255.0
                    else:
                        raise ValueError("Invalid cached image mode")
                if index == 0:
                    batch = np.empty((count, *pixels.shape), dtype=np.float32)
                if pixels.shape != batch.shape[1:]:
                    raise ValueError("Cached images have different dimensions or channels")
                batch[index] = pixels
        return torch.from_numpy(batch)
    except Exception as exc:
        log_event('warning', component='Generator', level='warning', message=f"Failed to load cached images '{key}': {exc}", error=str(exc))
        return None


def _upscaled_image_paths(cache_dir, stage, count):
    cache_dir = _safe_cache_dir(cache_dir)
    if not cache_dir or stage not in UPSCALER_STAGES or not count:
        return []
    directory = safe_join_under(cache_dir, stage)
    # Existing runs kept these PNGs directly in the workflow cache.
    if not os.path.isdir(directory):
        directory = cache_dir
    return [safe_join_under(directory, f"{stage}_{index:02d}.png") for index in range(1, count + 1)]


def _load_upscaled_images(cache_dir, stage, count):
    batch = None
    try:
        for index, path in enumerate(_upscaled_image_paths(cache_dir, stage, count)):
            with Image.open(path) as image:
                mode = "RGBA" if "A" in image.getbands() else "RGB"
                item = torch.from_numpy(np.array(image.convert(mode), dtype=np.float32) / 255.0)
            if batch is None:
                batch = torch.empty((count, *item.shape), dtype=item.dtype)
            if item.shape != batch.shape[1:]:
                raise ValueError("Upscaled image dimensions or channels do not match")
            batch[index] = item
        return batch
    except (OSError, ValueError, RuntimeError) as exc:
        log_event('warning', component='Generator', level='warning', message=f"Failed to load upscaled images '{stage}': {exc}", error=str(exc))
        return None


def _save_run_inputs(cache_dir, **items):
    cache_dir = _safe_cache_dir(cache_dir)
    if not cache_dir:
        return False
    base = safe_join_under(cache_dir, "_stage_cache")
    revision = uuid.uuid4().hex
    created = set()
    committed = False
    try:
        meta = {"created_at": time.time(), "items": {}}
        for key, value in items.items():
            image_list = isinstance(value, list) and value and all(torch.is_tensor(item) for item in value)
            if torch.is_tensor(value) or image_list:
                descriptors = []
                for index, image in enumerate(value if image_list else [value]):
                    if image.ndim == 3:
                        image = image.unsqueeze(0)
                    image_key = f"input_{key}_{revision}_{index}"
                    path = _cached_image_dir(cache_dir, image_key)
                    created.add(path)
                    if not _save_cached_images(cache_dir, image_key, image):
                        raise OSError(f"Could not cache required input '{key}'")
                    descriptors.append({"type": "image", "shape": list(image.shape), "image_key": image_key})
                meta["items"][key] = {"type": "image_list", "items": descriptors} if image_list else descriptors[0]
            else:
                meta["items"][key] = {"type": "json", "value": value}
        with atomic_output_path(safe_join_under(base, "inputs.json")) as temporary:
            with open(temporary, "w", encoding="utf-8") as handle:
                json.dump(meta, handle, ensure_ascii=False, indent=2)
        committed = True
        return True
    finally:
        # A failed transaction never publishes new metadata with old images.
        # Cleanup is optional; only files referenced by inputs.json are usable.
        try:
            names = os.listdir(base) if committed else []
        except OSError:
            names = []
        obsolete = created if not committed else {
            os.path.join(base, name) for name in names
            if re.fullmatch(r"input_.+_[0-9a-f]{32}_[0-9]+\.images", name) and os.path.join(base, name) not in created
        }
        for path in obsolete:
            try:
                shutil.rmtree(path)
            except OSError:
                pass


def _load_run_inputs(cache_dir, keys=None):
    cache_dir = _safe_cache_dir(cache_dir)
    if not cache_dir:
        return {}
    try:
        path = safe_join_under(cache_dir, "_stage_cache", "inputs.json")
        with open(path, "r", encoding="utf-8") as handle:
            meta = json.load(handle)
        result = {}
        requested = set(keys) if keys is not None else None
        for key, item in (meta.get("items") or {}).items():
            if requested is not None and key not in requested:
                continue
            if item.get("type") in {"image", "image_list"}:
                values = []
                for descriptor in item["items"] if item["type"] == "image_list" else [item]:
                    value = _load_cached_images(cache_dir, descriptor["image_key"])
                    if value is None or list(value.shape) != descriptor["shape"]:
                        return {}
                    values.append(value)
                result[key] = values if item["type"] == "image_list" else values[0]
            elif item.get("type") == "json":
                result[key] = item.get("value")
            else:
                return {}
        return result
    except FileNotFoundError:
        return {}
    except Exception as exc:
        log_event('warning', component='Generator', level='warning', message=f'Failed to load cached run inputs: {exc}', error=str(exc))
        return {}


def _shift_seed_value(seed, shift):
    try:
        base = int(seed or 0)
    except Exception:
        base = 0
    shifted = (base + int(shift or 0)) & MAX_SEED
    return shifted or int(shift or 1)


def _temporarily_shift_pipe_seed(pipe, shift):
    if pipe is None:
        return lambda: None

    attrs = {}
    for attr in ("seed_int", "seed"):
        if hasattr(pipe, attr):
            attrs[attr] = getattr(pipe, attr)

    shifted = _shift_seed_value(attrs.get("seed_int", attrs.get("seed", 0)), shift)
    setattr(pipe, "seed_int", shifted)
    if "seed" in attrs:
        setattr(pipe, "seed", shifted)

    def restore():
        for attr in ("seed_int", "seed"):
            if attr in attrs:
                setattr(pipe, attr, attrs[attr])
            elif hasattr(pipe, attr):
                try:
                    delattr(pipe, attr)
                except Exception:
                    pass

    return restore


def _shift_emotion_data_seeds(emotion_data, shift):
    items = emotion_data if isinstance(emotion_data, list) else [emotion_data]
    shifted_items = []
    for item in items:
        if isinstance(item, dict):
            copied = dict(item)
            copied["seed"] = _shift_seed_value(copied.get("seed", 0), shift)
            shifted_items.append(copied)
            continue

        try:
            parsed = json.loads(str(item or ""))
        except Exception:
            shifted_items.append(item)
            continue

        if isinstance(parsed, dict):
            parsed = dict(parsed)
            parsed["seed"] = _shift_seed_value(parsed.get("seed", 0), shift)
            shifted_items.append(parsed)
        else:
            shifted_items.append(item)
    return shifted_items


GENERATOR_QWEN_INSTRUCTION = (
    "Describe the character and their key features (body shape, physical characteristics, clothing, "
    "items, accessories). Then explain how the user's text instruction should alter or modify the "
    "character. Generate a new image that meets the user's requirements while maintaining consistency "
    "with the original character where appropriate."
)
QI2_EMOTION_PROMPT_TEMPLATE = (
    "Upscale face image.\n"
    "Make character's face emotion {emotion}\n"
    "Change only face. Keep original neck colour, clothes and hairs\n"
    "keep character's clothes"
)


DEFAULT_WIDGET_DATA = {
    "common": {
        "target_size": 1024,
    },
    "snapback": {
        key: spec["default"] for key, (_, spec) in VNCCSSnapback.INPUT_TYPES()["required"].items()
        if "default" in spec
    },
    "upscaler": {
        "mode": "seedvr",
        "model": "seedvr2_3b_fp8_e4m3fn.safetensors",
        "vae": "ema_vae_fp16.safetensors",
        "device": "cuda:0",
        "offload_device": "cpu",
        "seed": 42,
        "inherit_pipe_seed": True,
        "resolution": 2048,
        "max_resolution": 3840,
        "batch_size": 1,
        "uniform_batch_size": False,
        "color_correction": "lab",
        "temporal_overlap": 0,
        "prepend_frames": 0,
        "input_noise_scale": 0,
        "latent_noise_scale": 0,
        "blocks_to_swap": 0,
        "swap_io_components": False,
        "cache_dit": True,
        "attention_mode": _detect_seedvr_attention_mode(),
        "attention_mode_manual": False,
        "encode_tiled": True,
        "encode_tile_size": 1024,
        "encode_tile_overlap": 128,
        "decode_tiled": True,
        "decode_tile_size": 1024,
        "decode_tile_overlap": 128,
        "tile_debug": "false",
        "cache_vae": False,
        "enable_debug": False,
    },
    "bg_remove": {
        "preset": "balanced",
        "use_preset_values": True,
        "tolerance": 0.15,
        "softness": 0.12,
        "despill_strength": 0.65,
        "edge_width": 3,
        "matte_cleanup": 0.10,
        "foreground_recover": 0.35,
        "edge_decontaminate": 0.75,
        "edge_choke": 0.08,
        "matte_method": "screen_matte",
        "screen_mode": "from_background",
        "output_mode": "straight_rgba",
    },
    "pose_generation": {
        "target_size": 1024,
        "override_resolution": False,
        "resolution": 1024,
        "upscale_method": "lanczos",
        "crop_method": "disabled",
        "image1_name": "image 1",
        "image2_name": "image 2",
        "image3_name": "image 3",
        "weight1": 1.0,
        "weight2": 1.0,
        "weight3": 1.0,
        "vl_size": 384,
        "background_color": "from_generator",
        "latent_image_index": 1,
        "instruction": GENERATOR_QWEN_INSTRUCTION,
    },
    "pose_sampler": {
        "inherit_pipe": True,
        "seed": 0,
        "steps": 20,
        "cfg": 1.0,
        "sampler_name": "euler",
        "scheduler": "simple",
        "denoise": 1.0,
    },
    "vae_decode": {
        "tile_size": 512,
        "overlap": 64,
        "temporal_size": 64,
        "temporal_overlap": 8,
    },
    "emotion_generation": {
        "task_batch_size": 0,
        "target_size": 2048,
        "face_denoise": 0.55,
        "use_sam": False,
        "bbox_model": _DEFAULT_FACE_DETECTOR,
        "segm_model": _DEFAULT_FACE_DETECTOR,
        "sam_model": _DEFAULT_FACE_SAM,
        "sam_device_mode": "AUTO",
        "guide_size": 1536,
        "guide_size_for": True,
        "max_size": 1536,
        "inherit_pipe_sampler": True,
        "sampler_name": "euler",
        "scheduler": "simple",
        "feather": 50,
        "noise_mask": True,
        "force_inpaint": True,
        "bbox_threshold": 0.5,
        "bbox_dilation": 50,
        "qi2_prompt_template": QI2_EMOTION_PROMPT_TEMPLATE,
        "bbox_crop_factor": 3.0,
        "sam_detection_hint": "center-1",
        "sam_dilation": 0,
        "sam_threshold": 0.93,
        "sam_bbox_expansion": 0,
        "sam_mask_hint_threshold": 0.7,
        "sam_mask_hint_use_negative": "False",
        "drop_size": 10,
        "cycle": 1,
        "inpaint_model": False,
        "noise_mask_feather": 20,
        "tiled_encode": True,
        "tiled_decode": True,
        "matte_expand_radius": 8,
        "matte_feather_radius": 4,
        "chroma_context": 16,
    },
    "remove_clothes": {
        "prompt": "Dress character: White underwear",
        "target_size": 1024,
        "upscale_method": "lanczos",
        "crop_method": "disabled",
        "image1_name": "image 1",
        "image2_name": "image 2",
        "image3_name": "image 3",
        "weight1": 1.0,
        "weight2": 1.0,
        "weight3": 1.0,
        "vl_size": 384,
        "background_color": "White",
        "latent_image_index": 1,
        "instruction": GENERATOR_QWEN_INSTRUCTION,
    },
    "remove_clothes_sampler": {
        "inherit_pipe": True,
        "seed": 0,
        "steps": 20,
        "cfg": 1.0,
        "sampler_name": "euler",
        "scheduler": "simple",
        "denoise": 1.0,
    },
}


def _upscaler_mode(settings):
    mode = str(settings.get("mode", "seedvr") or "seedvr").strip().lower()
    # Old workflows must not silently start the heavier SeedVR replacement.
    return "off" if mode == "gan" else mode


def _normalize_upscaler_settings(settings):
    upscaler = settings.get("upscaler") if isinstance(settings, dict) else None
    if isinstance(upscaler, dict):
        upscaler["mode"] = _upscaler_mode(upscaler)
        upscaler.pop("gan_model", None)
    return settings


CHROMA_KEY_PRESETS = {
    "ultra_light": {
        "tolerance": 0.0,
        "softness": 0.08,
        "despill_strength": 0.35,
        "edge_width": 2,
        "matte_cleanup": 0.05,
        "foreground_recover": 0.20,
        "edge_decontaminate": 0.45,
        "edge_choke": 0.00,
        "matte_method": "chroma_soft",
        "output_mode": "straight_rgba",
    },
    "light": {
        "tolerance": 0.10,
        "softness": 0.10,
        "despill_strength": 0.50,
        "edge_width": 2,
        "matte_cleanup": 0.06,
        "foreground_recover": 0.25,
        "edge_decontaminate": 0.60,
        "edge_choke": 0.03,
        "matte_method": "chroma_soft",
        "output_mode": "straight_rgba",
    },
    "balanced": {
        "tolerance": 0.15,
        "softness": 0.12,
        "despill_strength": 0.65,
        "edge_width": 3,
        "matte_cleanup": 0.10,
        "foreground_recover": 0.35,
        "edge_decontaminate": 0.75,
        "edge_choke": 0.08,
        "matte_method": "screen_matte",
        "output_mode": "straight_rgba",
    },
    "strong": {
        "tolerance": 0.18,
        "softness": 0.14,
        "despill_strength": 0.80,
        "edge_width": 3,
        "matte_cleanup": 0.14,
        "foreground_recover": 0.45,
        "edge_decontaminate": 0.85,
        "edge_choke": 0.12,
        "matte_method": "screen_matte",
        "output_mode": "straight_rgba",
    },
    "aggressive": {
        "tolerance": 0.22,
        "softness": 0.16,
        "despill_strength": 1.00,
        "edge_width": 4,
        "matte_cleanup": 0.20,
        "foreground_recover": 0.55,
        "edge_decontaminate": 0.95,
        "edge_choke": 0.18,
        "matte_method": "screen_matte",
        "output_mode": "straight_rgba",
    },
}

QI2_POSE_GENERATION_LORA_NAME = "VNCCS Pose Studio QI2"
IDEOGRAM_POSE_GENERATION_LORA_NAME = "VNCCS Pose Studio Ideogram 4.6"
CLOTHES_CORE_LORA_NAME = "VNCCS Clothes Core"
KLEIN_POSE_GENERATION_LORA_NAME = "VNCCS Pose Studio Klein9b"
KLEIN_CLOTHES_CORE_LORA_NAME = "VNCCS Clothes Core Klein9b"
H3_POSE_GENERATION_LORA_NAME = "PoseStudio"
NATIVE_BACKGROUND_PROMPT = "Transparent background with alpha channel."
# The generator keeps only the first decoded frame. The reference workflow's
# zero-second duration expression resolves to H3's minimum valid clip: 5 frames.
H3_FRAME_COUNT = 5


def _resolution_scale_value(value, default=1024, *, h3_image_mode=False):
    """Clamp the stored scale (MP × 1024) to the active model's range."""
    maximum = h3_image.MAX_TARGET_SIZE if h3_image_mode else 4096
    if h3_image_mode:
        default = h3_image.DEFAULT_TARGET_SIZE
    try:
        scale = int(round(float(value)))
    except (TypeError, ValueError, OverflowError):
        scale = int(default)
    return max(1024, min(maximum, scale))


def _resolution_scale_megapixels(value, default=1024):
    return _resolution_scale_value(value, default=default) / 1024.0


def _qi2_scale(target_size):
    """Return the displayed megapixels and the corresponding QI2 encoder resolution."""
    megapixels = math.floor(_resolution_scale_megapixels(target_size) * 10 + 0.5) / 10
    return megapixels, 32 * round(32 * math.sqrt(megapixels))


class VNCCS_CharacterGenerator:
    OUTPUT_NODE = True
    INPUT_IS_LIST = True
    _generator_type = "VNCCS_CharacterGenerator"
    _archive_original_sprites = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "poses": ("IMAGE",),
                "character": ("IMAGE",),
                "pipe": ("VNCCS_PIPE",),
                "prompt": ("STRING", {"default": "", "multiline": False, "dynamicPrompts": True}),
                "background": (["Green", "Blue", "White", "Alpha"], {"default": "Green"}),
                "widget_data": ("STRING", {"default": json.dumps(DEFAULT_WIDGET_DATA), "multiline": True}),
            },
            "optional": {
                "sheets_path": ("STRING", {"default": "", "forceInput": True}),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("sheet", "faces", "pose_generation", "upscaled")
    FUNCTION = "process"
    CATEGORY = "VNCCS"
    DESCRIPTION = "Replacement for VNCCS Pose Generation, Upscaler, and BG Remove subgraphs."

    def _settings(self, widget_data, pipe=None):
        data = self._widget_data(widget_data)
        merged = json.loads(json.dumps(DEFAULT_WIDGET_DATA))
        pipe = self._unwrap_scalar(pipe)
        kind = _entry_kind(getattr(pipe, "model_entry", None)) or str(getattr(pipe, "model_kind", "")).lower()
        if kind == "ideogram4.6":
            merged["pose_generation"]["target_size"] = merged["common"]["target_size"] = 3072
            merged["bg_remove"]["preset"] = "Native"
        elif kind == "minimaxh3" and getattr(pipe, "audio_vae", None) is None:
            for section in ("common", "pose_generation", "remove_clothes"):
                merged[section]["target_size"] = h3_image.DEFAULT_TARGET_SIZE
        for section, values in (data or {}).items():
            if isinstance(values, dict) and section in merged:
                merged[section].update(values)
        legacy_seedvr_model = str(merged["upscaler"].get("model", ""))
        if legacy_seedvr_model.startswith("seedvr2_ema_") or legacy_seedvr_model.endswith(".gguf"):
            merged["upscaler"]["model"] = "seedvr2_3b_fp8_e4m3fn.safetensors"
        if merged["upscaler"].get("color_correction") not in {"lab", "wavelet", "adain", "none"}:
            merged["upscaler"]["color_correction"] = "lab"
        return _normalize_upscaler_settings(merged)

    def _sampler_settings(self, pipe_values, settings):
        settings = settings if isinstance(settings, dict) else {}
        inherit_pipe = _as_bool(settings.get("inherit_pipe", True), True)
        source = pipe_values if inherit_pipe else settings
        return {
            "seed": int(source.get("seed", pipe_values["seed"])),
            "steps": max(1, int(source.get("steps", pipe_values["steps"]))),
            "cfg": float(source.get("cfg", pipe_values["cfg"])),
            "sampler_name": str(source.get("sampler_name", source.get("sampler", pipe_values["sampler"]))),
            "scheduler": str(source.get("scheduler", pipe_values["scheduler"])),
            "denoise": max(0.0, min(1.0, float(settings.get("denoise", 1.0)))),
        }

    def _qwen_settings(self, settings, background):
        settings = settings if isinstance(settings, dict) else {}
        defaults = DEFAULT_WIDGET_DATA["pose_generation"]
        configured_background = str(settings.get("background_color", "from_generator") or "from_generator")
        if configured_background.strip().lower() in {"from_generator", "generator", "auto"}:
            configured_background = str(background or "White")
        return {
            "target_size": int(settings.get("target_size", defaults["target_size"])),
            "upscale_method": str(settings.get("upscale_method", defaults["upscale_method"])),
            "crop_method": str(settings.get("crop_method", defaults["crop_method"])),
            "image1_name": str(settings.get("image1_name", defaults["image1_name"])),
            "image2_name": str(settings.get("image2_name", defaults["image2_name"])),
            "image3_name": str(settings.get("image3_name", defaults["image3_name"])),
            "weight1": float(settings.get("weight1", defaults["weight1"])),
            "weight2": float(settings.get("weight2", defaults["weight2"])),
            "weight3": float(settings.get("weight3", defaults["weight3"])),
            "vl_size": int(settings.get("vl_size", defaults["vl_size"])),
            "background_color": configured_background,
            "latent_image_index": int(settings.get("latent_image_index", defaults["latent_image_index"])),
            "instruction": str(settings.get("instruction", defaults["instruction"])),
        }

    def _vae_decode_settings(self, settings):
        settings = settings if isinstance(settings, dict) else {}
        defaults = DEFAULT_WIDGET_DATA["vae_decode"]
        return {
            "tile_size": int(settings.get("tile_size", defaults["tile_size"])),
            "overlap": int(settings.get("overlap", defaults["overlap"])),
            "temporal_size": int(settings.get("temporal_size", defaults["temporal_size"])),
            "temporal_overlap": int(settings.get("temporal_overlap", defaults["temporal_overlap"])),
        }

    def _widget_data(self, widget_data):
        widget_data = self._unwrap_scalar(widget_data)
        data = json.loads(widget_data) if isinstance(widget_data, str) and widget_data.strip() else {}
        if not isinstance(data, dict):
            raise ValueError("Generator settings must be an object")
        for section in (*DEFAULT_WIDGET_DATA, "ui"):
            if section in data and not isinstance(data[section], dict):
                raise ValueError(f"{section} settings must be an object")
        bg_remove = data.get("bg_remove", {})
        for key in tuple(bg_remove):
            if key == "use_sam3_details_recovery" or key.startswith("sam3_"):
                del bg_remove[key]
        return data

    def _unwrap_scalar(self, value):
        if isinstance(value, list):
            return value[0] if value else None
        return value

    def _begin_progress(self, payload, unique_id):
        ui = payload.get("ui") if isinstance(payload, dict) else None
        self._progress_run = uuid.uuid4().hex
        request_id = ui.get("progress_request_id") if isinstance(ui, dict) else None
        self._progress_request = request_id if isinstance(request_id, str) and len(request_id) <= 100 else None
        self._progress_character = payload.get("character_name")
        if isinstance(self._progress_character, str) and self._progress_character:
            costume = payload.get("costume_name") or payload.get("costume")
            log_event("generation_settings", context="Sprite generation", character=self._progress_character,
                      costume=costume if isinstance(costume, str) else None,
                      regenerate_from=self._regenerate_from(payload) or None)
        self._progress_scope = begin_progress(
            ui.get("progress_scope") if isinstance(ui, dict) else None,
            self._unwrap_scalar(unique_id), self._progress_run,
            self._regenerate_from(payload), self._regenerate_index(payload) is not None,
            request_id=self._progress_request,
            character_name=self._progress_character,
        )

    def _emit(
        self,
        unique_id,
        stage,
        status,
        images=None,
        message="",
        current=None,
        total=None,
        cache_dir=None,
        lora_info=None,
        preview_start=0,
        append_images=False,
        replace_images=False,
        preview_paths=None,
        processing_index=None,
        processing_indices=None,
        preview_aspect=None,
        labels=None,
    ):
        log_stage(stage, status, node_id=str(self._unwrap_scalar(unique_id)) if unique_id is not None else None,
                  current=current, total=total, message=message)
        if server is None or not unique_id:
            return
        payload = {
            "node_id": str(unique_id),
            "stage": stage,
            "status": status,
            "message": message,
        }
        if getattr(self, "_progress_background", None):
            payload["background_id"] = self._progress_background
        if current is not None:
            payload["current"] = int(current)
        if total is not None:
            payload["total"] = int(total)
        if processing_index is not None:
            payload["processing_index"] = int(processing_index)
        if processing_indices is not None:
            payload["processing_indices"] = list(processing_indices)
        if preview_aspect is not None:
            payload["preview_aspect"] = float(preview_aspect)
        if labels is not None:
            payload["labels"] = list(labels)
        if lora_info is not None:
            payload["lora_info"] = lora_info
        if images is not None:
            preview_urls = [_view_url_for_output_path(path) for path in preview_paths[:12]] if preview_paths else None
            payload["images"] = preview_urls if preview_urls and all(preview_urls) else _tensor_to_preview_urls(
                images,
                unique_id,
                stage,
                cache_dir=cache_dir,
                start_index=preview_start,
            )
            payload["append_images"] = bool(append_images)
            payload["preview_start"] = int(preview_start)
            payload["replace_images"] = bool(replace_images)
        scope = getattr(self, "_progress_scope", None)
        revision = record_progress(scope, payload, getattr(self, "_progress_run", None))
        if scope and revision is None:
            return
        if scope and revision is not None:
            payload.update(scope=scope, revision=revision, epoch=PROGRESS_EPOCH, request_id=getattr(self, "_progress_request", None), run_id=getattr(self, "_progress_run", None), character_name=getattr(self, "_progress_character", None))
        try:
            server.PromptServer.instance.send_sync("vnccs.character_generator.stage", payload)
        except Exception as exc:
            log_event('warning', component='Generator', level='warning', message=f"Failed to send stage event '{stage}' for '{unique_id}': {exc}", error=str(exc))

    def _log_stage(self, unique_id, stage, message, status="running", current=None, total=None, cache_dir=None, processing_indices=None):
        self._emit(
            unique_id,
            stage,
            status,
            images=None,
            message=message,
            current=current,
            total=total,
            cache_dir=cache_dir,
            processing_indices=processing_indices,
        )

    def _batch_shape_label(self, images):
        batch = images if torch.is_tensor(images) and images.ndim == 4 else self._list_to_batch(images)
        if torch.is_tensor(batch) and batch.ndim == 4:
            return f"{int(batch.shape[0])} image(s), {int(batch.shape[2])}x{int(batch.shape[1])}, {int(batch.shape[3])}ch"
        return "unknown shape"

    def _image_aspect(self, images):
        items = self._image_list(images)
        if not items:
            return None
        image = items[0]
        height, width = int(image.shape[-3]), int(image.shape[-2])
        return width / height if width > 0 and height > 0 else None

    def _regenerate_from(self, widget_payload):
        stage = (widget_payload or {}).get("regenerate_from")
        return str(stage or "").strip()

    def _regenerate_index(self, widget_payload):
        if not isinstance(widget_payload, dict) or "regenerate_index" not in widget_payload:
            return None
        raw = widget_payload.get("regenerate_index")
        if raw is None:
            return None
        try:
            value = int(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Selected image index must be a non-negative integer") from exc
        if isinstance(raw, bool) or value < 0 or (isinstance(raw, float) and raw != value):
            raise ValueError("Selected image index must be a non-negative integer")
        return value

    def _slice_batch_item(self, values, index):
        if index is None:
            return values
        images = self._image_list(values)
        if 0 <= index < len(images):
            return images[index]
        raise ValueError("Selected image is unavailable. Run the generator normally before regenerating one image.")

    def _pose_prompts(self, prompt, count):
        values = prompt if isinstance(prompt, list) else [prompt]
        values = values or [""]
        return [str(values[min(index, len(values) - 1)] or "") for index in range(count)]

    def _slice_pose_prompt(self, prompt, index):
        if index is None or not isinstance(prompt, list):
            return prompt
        return self._pose_prompts(prompt, index + 1)[index]

    def _replace_batch_item(self, cached, index, item):
        item = self._list_to_batch(item)
        if index is None:
            return item
        cached = self._safe_image_batch(cached, stage="cache replace")
        if not torch.is_tensor(cached) or not torch.is_tensor(item) or cached.ndim != 4 or item.ndim != 4:
            raise ValueError("Stage cache is unavailable. Run the generator normally before regenerating one image.")
        if index < 0 or index >= cached.shape[0] or item.shape[0] < 1 or cached.shape[1:] != item.shape[1:]:
            raise ValueError("Selected image is absent from the stage cache. Run the generator normally before regenerating one image.")
        updated = cached.detach().clone()
        updated[index:index + 1] = item[:1].to(updated.device, dtype=updated.dtype)
        return updated

    def _stage_index(self, order, stage):
        try:
            return list(order).index(stage)
        except ValueError:
            return -1

    def _should_regenerate_stage(self, order, regenerate_from, stage):
        start = self._stage_index(order, regenerate_from)
        current = self._stage_index(order, stage)
        if regenerate_from and start < 0:
            raise ValueError("Selected regeneration stage is unavailable. Run the generator normally before regenerating.")
        return start < 0 or current >= start

    def _load_cached_stage(self, cache_dir, stage, unique_id=None, message="Loaded cached stage", expected_count=None):
        cached = (_load_upscaled_images(cache_dir, stage, expected_count) if stage in UPSCALER_STAGES
                  else _load_cached_images(cache_dir, stage))
        if cached is not None:
            total = cached.shape[0] if torch.is_tensor(cached) and cached.ndim == 4 else 0
            paths = (_upscaled_image_paths(cache_dir, stage, total)
                     if stage in UPSCALER_STAGES else None)
            self._emit(unique_id, stage, "done", cached, message, total, total, cache_dir=cache_dir, preview_paths=paths)
        return cached

    def _save_upscaled_stage(self, cache_dir, stage, images, unique_id=None):
        batch = self._list_to_batch(images)
        paths = []
        output_dir = _safe_cache_dir(cache_dir)
        if cache_dir and not output_dir:
            raise OSError("No writable generator image path")
        if output_dir:
            output_dir = safe_join_under(output_dir, stage)
            with staged_image_batch(output_dir, version_existing=False) as pending:
                for index, item in enumerate(batch, start=1):
                    filename = f"{stage}_{index:02d}.png"
                    self._tensor_item_to_pil(item).save(safe_join_under(pending, filename), format="PNG")
                    paths.append(safe_join_under(output_dir, filename))
        total = batch.shape[0]
        self._emit(unique_id, stage, "done", batch, f"Upscale output ready for {total} image(s)", total, total,
                   cache_dir=cache_dir, preview_paths=paths)

    def _save_stage(self, cache_dir, stage, images, normalized=False):
        _save_cached_images(cache_dir, stage, images if normalized else self._list_to_batch(images))

    def _extract_pipe(self, pipe):
        out = VNCCS_Pipe().process_pipe(pipe=pipe)
        model_entry = getattr(pipe, "model_entry", None)
        model_kind = _entry_kind(model_entry) or str(getattr(pipe, "model_kind", "") or "").strip().lower()
        if model_kind == "qie2511":
            raise RuntimeError("QIE2511 is no longer supported. Select a QI2 model in VNCCS Control Center.")
        return {
            "model": out[0],
            "clip": out[1],
            "vae": out[2],
            "audio_vae": getattr(pipe, "audio_vae", None),
            "seed": int(out[5] or 0),
            "steps": int(out[6] or 1),
            "cfg": float(out[7] if out[7] is not None else 1.0),
            "denoise": max(0.0, min(1.0, float(out[8] if out[8] is not None else 0.0))),
            "sampler": out[10] or "euler",
            "scheduler": out[11] or "simple",
            "model_entry": model_entry,
            "model_kind": model_kind,
            "qi2_cache": getattr(pipe, "qi2_cache", {"device": "gpu", "dtype": "int8"}),
        }

    def _expected_conditioning_width(self, pipe_values):
        model_entry = pipe_values.get("model_entry") or {}
        identity = " ".join([
            str(model_entry.get("name", "")),
            str(model_entry.get("local_path", "")),
            str(_entry_kind(model_entry)),
        ]).lower()
        if "anima" in identity:
            return 2048
        return None

    def _is_klein_pipe(self, pipe_values):
        model_entry = pipe_values.get("model_entry") or {}
        identity = " ".join([
            str(model_entry.get("name", "")),
            str(model_entry.get("local_path", "")),
            str(_entry_kind(model_entry)),
        ]).lower()
        return pipe_values.get("model_kind") == "klein9b" or "klein" in identity

    def _is_qi2_pipe(self, pipe_values):
        return pipe_values.get("model_kind") == "qi2"

    def _ideogram_edit(self, pipe_values, model, prompt, images, target_size, sampler, *, snapback=True):
        from .ideogram import generate

        width, height = self._resolution_scale_dimensions(images[0], target_size)
        log_event("generation_settings", context="Ideogram edit", megapixels=_resolution_scale_megapixels(target_size),
                  references=len(images), snapback=snapback, magic_prompt=False)
        return generate(
            model, pipe_values["clip"], pipe_values["vae"], prompt, width, height,
            seed=sampler["seed"], steps=sampler["steps"], sampler_name=sampler["sampler_name"],
            images=images, snapback=snapback,
        ).detach().cpu()

    def _qi2_cache_model(self, model, pipe_values):
        cache = pipe_values.get("qi2_cache") or {}
        cached = _call_comfy_node(
            "QwenImage21Cache",
            model=model,
            device=cache.get("device", "gpu"),
            dtype=cache.get("dtype", "int8"),
        )[0]
        log_event("generation_settings", context="Qwen Image cache", device=cache.get("device", "gpu"),
                  dtype=cache.get("dtype", "int8"))
        return cached

    def _qi2_turbo_lora(self, pipe):
        entries = getattr(pipe, "lora_entries", []) or []
        states = getattr(pipe, "lora_states", []) or []
        enabled = {item.get("name") for item in states if item.get("auto_apply")}
        for entry in entries:
            if (_entry_kind(entry) != "qi2" or str(entry.get("type", "")).lower() != "turbolora"
                    or entry.get("name") not in enabled):
                continue
            if "viggle" not in str(entry.get("name", "")).lower():
                raise RuntimeError("QI2 Turbo LoRA must use the Viggle six-step adapter.")
            full_path, exists = _find_model_on_disk(entry.get("local_path", ""))
            if not exists:
                raise RuntimeError(f"QI2 Turbo LoRA is not installed: {entry.get('name')}")
            return _rel_within_folder(entry.get("local_path", ""))
        return ""

    def _qi2_prepare_model(self, model, pipe, pipe_values):
        turbo_lora = self._qi2_turbo_lora(pipe)
        if turbo_lora:
            model = apply_viggle_turbo_lora(model, turbo_lora, strength=1.0)
        return self._qi2_cache_model(model, pipe_values), bool(turbo_lora)

    def _qi2_sample(self, model, positive, negative, latent, sampler, turbo=False):
        if not turbo:
            log_stage("sampling", **sampler)
            return _call_comfy_node(
                "KSampler", model=model, positive=positive, negative=negative,
                latent_image=latent, **sampler,
            )[0]
        if int(sampler["steps"]) != 6 or abs(float(sampler["cfg"]) - 1.0) > 1e-6:
            raise ValueError("Viggle Turbo requires 6 steps and CFG 1 in Control Center.")
        if float(sampler.get("denoise", 1.0)) != 1.0:
            raise ValueError("Viggle Turbo requires denoise 1.0.")
        noise = _call_comfy_node("RandomNoise", noise_seed=sampler["seed"])[0]
        guider = _call_comfy_node("BasicGuider", model=model, conditioning=positive)[0]
        sampler_node = _call_comfy_node("KSamplerSelect", sampler_name="euler")[0]
        sigmas = viggle_turbo_sigmas(latent)
        log_stage("sampling", seed=sampler["seed"], steps=6, cfg=1.0, denoise=1.0,
                  sampler_name="euler", scheduler="Viggle Turbo")
        return _call_comfy_node(
            "SamplerCustomAdvanced", noise=noise, guider=guider, sampler=sampler_node,
            sigmas=sigmas, latent_image=latent,
        )[0]

    def _qi2_encode(self, pipe_values, prompt, images, target_size=1024, negative_prompt="", resolution=None):
        megapixels, linked_resolution = _qi2_scale(target_size)
        if resolution is None:
            resolution = linked_resolution
        if not isinstance(resolution, int) or resolution % 32 or not 0 <= resolution <= 4096:
            raise ValueError("QI2 encoder resolution must be a multiple of 32 from 0 to 4096.")
        references = {
            f"image_{index}": _qi2_reference_image(image)
            for index, image in enumerate(images, start=1) if image is not None
        }
        if "image_1" not in references:
            raise ValueError("QI2 reference generation requires image_1.")
        image1 = references["image_1"]
        width, height = _image_dimensions(_call_comfy_node(
            "ImageScaleToTotalPixels", image=image1.unsqueeze(0) if image1.ndim == 3 else image1,
            upscale_method="nearest-exact", megapixels=megapixels, resolution_steps=1,
        )[0])
        log_event("encoder_resolution", encoder="TextEncodeQwenImage21", resolution=resolution,
                  megapixels=megapixels, generation_width=width, generation_height=height)
        positive, negative, _ = _call_comfy_node(
            "TextEncodeQwenImage21",
            clip=pipe_values["clip"], vae=pipe_values["vae"],
            prompt=str(prompt or ""), negative_prompt=str(negative_prompt or ""),
            resolution=resolution, images=references,
        )
        latent = _call_comfy_node("EmptyLatentImage", width=width, height=height, batch_size=1)[0]
        return positive, negative, latent

    def _qi2_decode(self, samples, vae):
        return _call_comfy_node("VAEDecode", samples=samples, vae=vae)[0]

    def _is_h3_pipe(self, pipe_values):
        model_entry = pipe_values.get("model_entry") or {}
        identity = " ".join([
            str(model_entry.get("name", "")),
            str(model_entry.get("local_path", "")),
            str(_entry_kind(model_entry)),
            str(pipe_values.get("model_kind", "")),
        ]).lower()
        return "minimaxh3" in identity or "minimax h3" in identity or "minimax_h3" in identity

    def _encoder_call(self, pipe_values, prompt, image1=None, image2=None, image3=None, qwen_settings=None):
        if self._is_qi2_pipe(pipe_values):
            return self._qi2_encode(
                pipe_values, prompt, (image1, image2, image3),
                target_size=(qwen_settings or {}).get("target_size", 1024),
            )
        if self._is_klein_pipe(pipe_values):
            return _call_comfy_node(
                "VNCCS_Flux_Klein_Encoder",
                clip=pipe_values["clip"],
                vae=pipe_values["vae"],
                prompt=prompt,
                image1=image1,
                image2=image2,
                image3=image3,
                upscale_method="lanczos",
                megapixels=_resolution_scale_megapixels((qwen_settings or {}).get("target_size", 1024)),
                resolution_steps=1,
            )
        raise RuntimeError(f"Unsupported generator model family: {pipe_values.get('model_kind') or 'unknown'}")

    def _blur_detail_mask(self, mask, feather):
        if mask is None:
            return None
        if int(feather) <= 0:
            return mask.float().clamp(0.0, 1.0)
        try:
            import impact.utils as impact_utils
            return impact_utils.tensor_gaussian_blur_mask(mask, int(feather)).float().clamp(0.0, 1.0)
        except Exception:
            m = mask.float()
            if m.ndim == 2:
                m = m.unsqueeze(0)
            return m.clamp(0.0, 1.0)

    def _tensor_resize_like_impact(self, image, width, height):
        if not torch.is_tensor(image):
            return image
        width = max(1, int(width))
        height = max(1, int(height))
        if image.shape[1] == height and image.shape[2] == width:
            return image
        try:
            import impact.utils as impact_utils
            return impact_utils.tensor_resize(image, width, height).clamp(0.0, 1.0)
        except Exception:
            return F.interpolate(
                image.permute(0, 3, 1, 2).float(),
                size=(height, width),
                mode="bicubic",
                align_corners=False,
            ).permute(0, 2, 3, 1).clamp(0.0, 1.0)

    def _paste_crop_direct(self, image, crop, crop_region, paste_mask=None, feather=0):
        if crop_region is None:
            return crop
        x1, y1, x2, y2 = [int(v) for v in crop_region]
        if not torch.is_tensor(image) or not torch.is_tensor(crop) or x2 <= x1 or y2 <= y1:
            return image
        result = image[:1].clone()
        target_h = y2 - y1
        target_w = x2 - x1
        patch = crop[:1]
        if patch.shape[1] != target_h or patch.shape[2] != target_w:
            patch = self._tensor_resize_like_impact(patch, target_w, target_h)
        patch = patch[:, :, :, :result.shape[-1]]
        if paste_mask is not None:
            mask = self._blur_detail_mask(paste_mask, feather)
            if mask.ndim == 2:
                mask = mask.unsqueeze(0)
            if mask.ndim == 3:
                mask = mask.unsqueeze(-1)
            if mask.shape[1] != target_h or mask.shape[2] != target_w:
                mask = F.interpolate(
                    mask.permute(0, 3, 1, 2).float(),
                    size=(target_h, target_w),
                    mode="bilinear",
                    align_corners=False,
                ).permute(0, 2, 3, 1)
            mask = mask[:1].to(device=result.device, dtype=result.dtype).clamp(0.0, 1.0)
            region = result[:, y1:y2, x1:x2, :patch.shape[-1]]
            result[:, y1:y2, x1:x2, :patch.shape[-1]] = (1.0 - mask) * region + mask * patch
        else:
            result[:, y1:y2, x1:x2, :patch.shape[-1]] = patch
        return result

    def _crop_feather_mask(self, height, width, feather=5, reference=None):
        height = max(1, int(height))
        width = max(1, int(width))
        feather = max(0, int(feather))
        device = reference.device if torch.is_tensor(reference) else None
        dtype = reference.dtype if torch.is_tensor(reference) else torch.float32
        if feather <= 0:
            return torch.ones((1, height, width), device=device, dtype=dtype)

        y = torch.arange(height, device=device, dtype=dtype)
        x = torch.arange(width, device=device, dtype=dtype)
        y_distance = torch.minimum(y, (height - 1) - y).view(height, 1)
        x_distance = torch.minimum(x, (width - 1) - x).view(1, width)
        edge_distance = torch.minimum(y_distance, x_distance)
        return (edge_distance / float(feather)).clamp(0.0, 1.0).unsqueeze(0)

    def _vnccs_bbox_extract_face(self, image, bbox_detector, threshold=0.5, dilation=10, drop_size=10):
        if not torch.is_tensor(image) or image.ndim != 4:
            raise ValueError("QI2 BBox extraction requires a B,H,W,C IMAGE tensor.")
        if int(image.shape[0]) != 1:
            raise ValueError("QI2 BBox extraction supports one image at a time.")

        try:
            segs = bbox_detector.detect(
                image,
                float(threshold),
                int(dilation),
                1.0,
                int(drop_size),
            )
        except Exception as exc:
            raise RuntimeError(f"QI2 face BBox detection failed: {exc}") from exc
        if not isinstance(segs, tuple) or len(segs) != 2 or not isinstance(segs[1], (list, tuple)):
            return None, None

        image_h, image_w = [int(value) for value in segs[0]]
        regions = []
        for seg in segs[1]:
            x1, y1, x2, y2 = [int(value) for value in seg.crop_region]
            x1 = max(0, x1 - int(dilation))
            y1 = max(0, y1 - int(dilation))
            x2 = min(image_w, x2 + int(dilation))
            y2 = min(image_h, y2 + int(dilation))
            if x2 - x1 >= 10 and y2 - y1 >= 10:
                regions.append((x1, y1, x2, y2))
        if not regions:
            return None, None

        x1, y1, x2, y2 = regions[0]
        # Slice the original BHWC tensor directly. This intentionally preserves
        # every channel, including QI2's alpha channel, without an RGB canvas or
        # a round trip through another registered custom node.
        crop = image[:1, y1:y2, x1:x2, :].contiguous()
        return crop, (x1, y1, x2, y2)

    def _pad_image_to_square_multiple(self, image, multiple=32):
        if not torch.is_tensor(image) or image.ndim != 4:
            raise ValueError("QI2 crop alignment requires a B,H,W,C IMAGE tensor.")
        height, width = int(image.shape[1]), int(image.shape[2])
        target_side = max(int(multiple), math.ceil(max(width, height) / int(multiple)) * int(multiple))
        pad_w = target_side - width
        pad_h = target_side - height
        left = pad_w // 2
        right = pad_w - left
        top = pad_h // 2
        bottom = pad_h - top
        if pad_w == 0 and pad_h == 0:
            return image, (left, top, right, bottom)
        aligned = F.pad(
            image.permute(0, 3, 1, 2),
            (left, right, top, bottom),
            mode="replicate",
        ).permute(0, 2, 3, 1).contiguous()
        return aligned, (left, top, right, bottom)

    def _apply_snapback(self, image, reference, settings, background="White"):
        # Compare on the decoded canvas, before resizing or compositing the edit.
        reference = reference.to(image)
        if reference.shape[-1] == 4 and image.shape[-1] == 3:
            # An RGB edit can extend beyond the old silhouette. Match the
            # encoder's background instead of clipping it to the source alpha.
            reference = VNCCS_MaskExtractor().fill_alpha_with_color(reference, background)[0]
        if reference.shape[1:3] != image.shape[1:3]:
            rgba = reference.shape[-1] == 4
            reference = _resize_image_batch(_premultiply(reference) if rgba else reference, image.shape[1:3])
            if rgba:
                reference = _unpremultiply(reference)
        options = {key: settings.get(key, default) for key, default in DEFAULT_WIDGET_DATA["snapback"].items()}
        options["shade_match"] = _as_bool(options["shade_match"])
        # Kornia's reflection padding needs a radius smaller than both axes.
        options["blur"] = min(options["blur"], (min(image.shape[1:3]) - 1) / 4)
        return VNCCSSnapback().snapback(image, reference, **options)[0]

    def _run_qi2_emotion_crop_generation(
        self,
        image,
        pipe,
        pipe_values,
        prompt,
        negative_prompt,
        seed,
        sampler,
        bbox_detector,
        configured,
        snapback_settings=None,
    ):
        try:
            bbox_threshold = max(0.0, min(1.0, float(configured.get("bbox_threshold", 0.5))))
        except (TypeError, ValueError):
            bbox_threshold = 0.5
        try:
            drop_size = max(1, min(4096, int(configured.get("drop_size", 10))))
        except (TypeError, ValueError):
            drop_size = 10
        try:
            bbox_dilation = max(0, min(1024, int(configured.get("bbox_dilation", 50))))
        except (TypeError, ValueError):
            bbox_dilation = 50
        try:
            feather = max(0, min(1024, int(configured.get("feather", 50))))
        except (TypeError, ValueError):
            feather = 50
        crop, crop_region = self._vnccs_bbox_extract_face(
            image,
            bbox_detector,
            threshold=bbox_threshold,
            dilation=bbox_dilation,
            drop_size=drop_size,
        )
        if crop is None or crop_region is None:
            log_event("face_skipped", level="warning", message="No face detected. Keeping the original image.")
            empty_mask = torch.zeros(
                (int(image.shape[0]), int(image.shape[1]), int(image.shape[2])),
                device=image.device,
                dtype=image.dtype,
            )
            return image, image, empty_mask

        aligned_crop, crop_padding = self._pad_image_to_square_multiple(crop, multiple=32)
        log_event("generation_settings", context="Face crop", bbox_threshold=bbox_threshold,
                  bbox_dilation=bbox_dilation, drop_size=drop_size, feather=feather)

        target_size = _resolution_scale_value(configured.get("target_size", 2048))
        if pipe_values.get("model_kind") == "ideogram4.6":
            generated_crop = self._ideogram_edit(
                pipe_values, pipe_values["model"], prompt, (aligned_crop,), target_size, sampler,
                snapback=False,
            )
        else:
            scaled_crop = _call_comfy_node(
                "ImageScaleToTotalPixels",
                image=aligned_crop,
                upscale_method="lanczos",
                megapixels=float(target_size) / 1024.0,
                resolution_steps=32,
            )[0]
            scaled_tensor = _first_tensor(scaled_crop)
            if not torch.is_tensor(scaled_tensor) or scaled_tensor.ndim != 4:
                raise RuntimeError("QI2 emotion crop scaling did not return an IMAGE tensor.")

            _, resolution = _qi2_scale(target_size)
            log_event("encoder_resolution", encoder="TextEncodeQwenImage21", resolution=resolution,
                      megapixels=target_size / 1024.0, generation_width=int(scaled_tensor.shape[2]),
                      generation_height=int(scaled_tensor.shape[1]))
            positive, negative, _encoder_latent = _call_comfy_node(
                "TextEncodeQwenImage21",
                clip=pipe_values["clip"],
                vae=pipe_values["vae"],
                prompt=prompt,
                negative_prompt=str(negative_prompt or ""),
                resolution=resolution,
                images={"image_1": aligned_crop},
            )
            latent = _call_comfy_node(
                "EmptyLatentImage",
                width=int(scaled_tensor.shape[2]),
                height=int(scaled_tensor.shape[1]),
                batch_size=1,
            )[0]
            model, turbo = self._qi2_prepare_model(pipe_values["model"], pipe, pipe_values)
            samples = self._qi2_sample(model, positive, negative, latent, sampler, turbo=turbo)
            generated_crop = self._qi2_decode(samples, pipe_values["vae"])
        generated_crop = self._list_to_batch(generated_crop)
        generated_crop = self._apply_snapback(generated_crop, aligned_crop, snapback_settings or {})
        aligned_h, aligned_w = int(aligned_crop.shape[1]), int(aligned_crop.shape[2])
        paste_crop = self._tensor_resize_like_impact(generated_crop, aligned_w, aligned_h)
        left, top, right, bottom = crop_padding
        paste_crop = paste_crop[
            :,
            top:aligned_h - bottom if bottom else aligned_h,
            left:aligned_w - right if right else aligned_w,
            :,
        ].contiguous()
        crop_height = int(crop_region[3]) - int(crop_region[1])
        crop_width = int(crop_region[2]) - int(crop_region[0])
        paste_mask = self._crop_feather_mask(
            crop_height,
            crop_width,
            feather=feather,
            reference=image,
        )
        full_image = self._paste_crop_direct(
            image,
            paste_crop,
            crop_region,
            paste_mask=paste_mask,
        )

        x1, y1, x2, y2 = crop_region
        detailer_mask = torch.zeros(
            (int(full_image.shape[0]), int(full_image.shape[1]), int(full_image.shape[2])),
            device=full_image.device,
            dtype=full_image.dtype,
        )
        detailer_mask[:, y1:y2, x1:x2] = 1.0
        return full_image, generated_crop, detailer_mask

    def _qi2_emotion_prompt(self, emotion_prompt, configured):
        selected_prompt = str(emotion_prompt or "").strip()
        configured = configured if isinstance(configured, dict) else {}
        template = str(configured.get("qi2_prompt_template", QI2_EMOTION_PROMPT_TEMPLATE) or "").strip()
        if not template:
            return selected_prompt
        if "{emotion}" in template:
            return template.replace("{emotion}", selected_prompt).strip()
        return f"{template}\n{selected_prompt}".strip()

    def _conditioning_width(self, conditioning):
        try:
            if not conditioning:
                return None
            first = conditioning[0]
            tensor = first[0] if isinstance(first, (list, tuple)) else first
            return tensor.shape[-1]
        except Exception:
            return None

    def _validate_conditioning_for_model(self, pipe_values, positive, negative, stage_label):
        expected = self._expected_conditioning_width(pipe_values)
        if expected is None:
            return
        widths = [
            width for width in (
                self._conditioning_width(positive),
                self._conditioning_width(negative),
            )
            if width is not None
        ]
        bad = [width for width in widths if width != expected]
        if not bad:
            return
        model_entry = pipe_values.get("model_entry") or {}
        raise RuntimeError(
            f"{stage_label} has incompatible text conditioning width {bad[0]} for "
            f"'{model_entry.get('name', 'selected model')}'. Expected {expected}. "
            "Select the matching Control Center text encoder for this model family."
        )

    def _find_lora(self, pipe, lora_name):
        entries = getattr(pipe, "lora_entries", []) or []
        states = getattr(pipe, "lora_states", []) or []
        entry = None
        target = str(lora_name or "").strip().lower()
        normalized_target = "".join(char for char in target if char.isalnum())
        model_kind = _entry_kind(getattr(pipe, "model_entry", None)) or str(getattr(pipe, "model_kind", "") or "").strip().lower()
        for candidate in entries:
            candidate_name = str(candidate.get("name", "")).strip().lower()
            normalized_candidate_name = "".join(char for char in candidate_name if char.isalnum())
            filename = basename_agnostic(candidate.get("local_path", ""))
            normalized_filename = "".join(char for char in filename.lower() if char.isalnum())
            candidate_kind = _entry_kind(candidate)
            if candidate_kind and model_kind and candidate_kind != model_kind:
                continue
            if (
                candidate_name == target
                or target in candidate_name
                or (normalized_target and normalized_target in normalized_candidate_name)
                or (normalized_target and normalized_target in normalized_filename)
            ):
                entry = candidate
                break

        if not entry:
            return {
                "name": lora_name,
                "file": "",
                "status": "missing",
                "message": f"{lora_name}: not found in Control Center",
            }

        state = next(
            (
                item for item in states
                if str(item.get("name", "")).strip().lower() == str(entry.get("name", "")).strip().lower()
            ),
            {},
        )
        strength = float(state.get("strength", 1.0) if state else 1.0)
        if model_kind == "minimaxh3" and lora_name == H3_LUCID_DREAMS:
            full_path, exists = _model_file_for_load(entry, "loras")
        else:
            full_path, exists = _find_model_on_disk(entry.get("local_path", ""))
        filename = basename_agnostic(full_path or entry.get("local_path", ""))
        rel_path = _rel_within_folder(entry.get("local_path", ""))
        return {
            "name": entry.get("name", lora_name),
            "file": filename,
            "path": full_path,
            "rel_path": rel_path,
            "strength": strength,
            "custom": bool(entry.get("custom")),
            "enabled": not entry.get("custom") or bool(state.get("auto_apply", False)),
            "exists": bool(exists),
            "status": "ready" if exists else "missing",
            "message": f"{entry.get('name', lora_name)}: {filename or 'not found'}",
        }

    def _find_pose_lora(self, pipe):
        model_kind = _entry_kind(getattr(pipe, "model_entry", None)) or str(getattr(pipe, "model_kind", "") or "").strip().lower()
        if model_kind == "qi2":
            name = QI2_POSE_GENERATION_LORA_NAME
        elif model_kind == "ideogram4.6":
            name = IDEOGRAM_POSE_GENERATION_LORA_NAME
        elif model_kind == "minimaxh3":
            image_mode = (getattr(pipe, "model_entry", None) or {}).get("h3_image")
            name = H3_LUCID_DREAMS if image_mode or any(
                entry.get("name") == H3_LUCID_DREAMS for entry in getattr(pipe, "lora_entries", []) or []
            ) else H3_POSE_GENERATION_LORA_NAME
        elif model_kind == "klein9b":
            name = KLEIN_POSE_GENERATION_LORA_NAME
        else:
            raise RuntimeError(f"Unsupported pose generation model family: {model_kind or 'unknown'}")
        info = self._find_lora(pipe, name)
        if model_kind == "minimaxh3" and info.get("custom") and not info.get("enabled"):
            info.update(
                status="disabled",
                message=f"{info.get('name', name)}: enable this custom LoRA in VNCCS Control Center",
            )
        return info

    def _find_clothes_lora(self, pipe):
        entry = getattr(pipe, "model_entry", None) or {}
        kind = _entry_kind(entry) or str(getattr(pipe, "model_kind", "")).lower()
        if kind == "ideogram4.6" or (kind == "minimaxh3" and entry.get("h3_image")):
            return None
        info = self._find_lora(pipe, "ClothesCore")
        if info.get("custom") and not info.get("enabled"):
            info.update(
                status="disabled",
                message=f"{info.get('name')}: enable this custom LoRA in VNCCS Control Center",
            )
        return info

    def _is_native_bg_remove(self, settings):
        return str((settings or {}).get("preset", "") or "").strip().lower() == "native"

    def _prompt_with_solid_background(self, prompt, background, bg_remove_settings=None):
        text = str(prompt or "").strip()
        transparent_background = str(background or "").strip().lower() in {"alpha", "transparent"}
        if self._is_native_bg_remove(bg_remove_settings) or transparent_background:
            if NATIVE_BACKGROUND_PROMPT.lower() in text.lower():
                return text
            return f"{text}, {NATIVE_BACKGROUND_PROMPT}" if text else NATIVE_BACKGROUND_PROMPT
        bg = str(background or "").strip()
        if not bg:
            return text

        instruction = f"Change background to solid {bg} color"
        if instruction.lower() in text.lower():
            return text
        if text:
            return f"{text}, {instruction}"
        return instruction

    def _apply_lora_to_model(self, model, clip, pipe, lora_info, stage_label):
        if lora_info and lora_info.get("status") == "disabled":
            raise RuntimeError(f"{stage_label} requires LoRA from VNCCS Control Center: {lora_info.get('message')}")
        if not lora_info or not lora_info.get("exists") or not lora_info.get("path"):
            message = lora_info.get("message") if lora_info else stage_label
            raise RuntimeError(f"{stage_label} requires LoRA from VNCCS Control Center: {message}")
        strength = float(lora_info.get("strength", 1.0))
        loader_type = getattr(pipe, "loader_type", "standard") or "standard"
        if loader_type == "nunchaku":
            # TECH DEBT: legacy Nunchaku path disabled. Delete this guard after
            # old workflow JSON no longer carries loader_type="nunchaku".
            loader_type = "standard"
        rel_path = lora_info.get("rel_path") or lora_info.get("file")
        try:
            model_lora = _call_comfy_node(
                "LoraLoaderModelOnly",
                model=model,
                lora_name=rel_path,
                strength_model=strength,
            )[0]
        except Exception as exc:
            log_event('fallback', component='Generator', level='warning', message=f"LoraLoaderModelOnly failed for '{rel_path}', using direct loader: {exc}", error=str(exc))
            model_lora, _ = _apply_lora_standard(model, None, lora_info["path"], strength)
        else:
            log_event("lora_applied", stage=stage_label, model=rel_path, strength=strength, clip_strength=0.0)
        return model_lora

    def _apply_pose_lora_to_model(self, model, clip, pipe, lora_info):
        return self._apply_lora_to_model(model, clip, pipe, lora_info, "Pose Generation")

    def _list_to_batch(self, values):
        normalized = normalize_image_batch(values, stage="generator list_to_batch")
        return normalized if normalized is not None else values

    def _safe_image_batch(self, values, target_hw=None, stage="generator batch"):
        normalized = normalize_image_batch(values, target_hw=target_hw, stage=stage)
        return normalized if normalized is not None else values

    def _split_batch(self, images):
        images = self._list_to_batch(images)
        if images is None or not torch.is_tensor(images):
            return []
        if images.ndim == 3:
            images = images.unsqueeze(0)
        return [images[i:i + 1] for i in range(images.shape[0])]

    def _image_list(self, images):
        if isinstance(images, tuple):
            images = images[0]
        if isinstance(images, list):
            result = []
            for image in images:
                result.extend(self._image_list(image))
            return result
        if torch.is_tensor(images):
            if images.ndim == 3:
                return [images.unsqueeze(0)]
            if images.ndim == 4:
                return [images[i:i + 1] for i in range(images.shape[0])]
        return []

    def _stage_progress_callback(
        self, unique_id, stage, message, lora_info=None,
        progress_start=0, progress_total=None,
    ):
        def report(current, total, processing_index=None):
            if progress_total is not None:
                current = min(int(progress_total), int(progress_start) + int(current))
                total = int(progress_total)
                processing_index = min(max(0, total - 1), int(progress_start) + int(processing_index or 0)) if total else None
            self._emit(
                unique_id, stage, "running", message=message,
                current=current, total=total, lora_info=lora_info,
                processing_index=processing_index,
            )

        return report

    def _run_list_mapped(self, class_name, list_kwargs, progress_callback=None, consume_inputs=False, **kwargs):
        count = max((len(v) for v in list_kwargs.values()), default=0)
        outputs = None
        if progress_callback is not None:
            progress_callback(0, count)
        try:
            for index in range(count):
                call_kwargs = dict(kwargs)
                for key, values in list_kwargs.items():
                    call_kwargs[key] = values[index]
                result = _call_comfy_node(class_name, **call_kwargs)
                if consume_inputs:
                    for values in list_kwargs.values():
                        values[index] = None
                call_kwargs.clear()
                if outputs is None:
                    outputs = [[] for _ in result]
                for out_index, value in enumerate(result):
                    outputs[out_index].append(value)
                if progress_callback is not None:
                    progress_callback(index + 1, count)
        finally:
            if consume_inputs:
                for values in list_kwargs.values():
                    values.clear()
        return tuple(outputs or [])

    def _resolution_scale_dimensions(self, image, target_size, multiple=32, round_down=False, *, h3_image_mode=False):
        image = _first_tensor(image)
        if not torch.is_tensor(image) or image.ndim not in {3, 4}:
            raise ValueError("Resolution scaling requires an IMAGE tensor with B,H,W,C shape.")
        height = int(image.shape[-3])
        width = int(image.shape[-2])
        if width <= 0 or height <= 0:
            raise ValueError(f"Resolution scaling received invalid dimensions: {width}x{height}.")
        target_size = _resolution_scale_value(target_size, h3_image_mode=h3_image_mode)
        scale = math.sqrt(float(target_size * 1024) / float(width * height))
        if round_down:
            target_width = round(width * scale) // multiple * multiple
            target_height = round(height * scale) // multiple * multiple
            if target_width == 0 or target_height == 0:
                raise ValueError(f"Scaled reference image must be at least {multiple} pixels on each side.")
            return target_width, target_height
        target_width = max(int(multiple), round(width * scale / multiple) * multiple)
        target_height = max(int(multiple), round(height * scale / multiple) * multiple)
        return int(target_width), int(target_height)

    def _h3_first_frame_to_cpu(self, decoded):
        decoded_items = self._image_list(decoded)
        if not decoded_items:
            raise RuntimeError("MiniMax H3 VAE decode returned no video frames.")
        # A slice is a view and would keep the complete decoded video storage alive.
        # Clone on CPU so only the required first frame survives this list item.
        return decoded_items[0].detach().to(device="cpu").clone()

    def _h3_decode(self, samples, vae):
        decoded = _call_comfy_node("VAEDecode", samples=h3_still_samples(samples), vae=vae)[0]
        return self._h3_first_frame_to_cpu(decoded)

    def _run_h3_pose_generation(
        self,
        pose_parts,
        character_rgb,
        pipe,
        pipe_values,
        prompt,
        settings,
        lora_info,
        sampler,
        vae_decode,
        unique_id=None,
        stage="pose_generation",
        progress_start=0,
        progress_total=None,
        align_image1=False,
    ):
        audio_vae = pipe_values.get("audio_vae")
        if not pose_parts:
            raise RuntimeError("MiniMax H3 generation requires at least one pose image.")

        sampler_model = self._apply_pose_lora_to_model(
            pipe_values["model"], pipe_values["clip"], pipe, lora_info
        )
        if audio_vae is not None:
            require_h3_still_support()
            sampler_object = _call_comfy_node("KSamplerSelect", sampler_name=sampler["sampler_name"])[0]
            sigmas = _call_comfy_node(
                "BasicScheduler", model=sampler_model, scheduler=sampler["scheduler"],
                steps=sampler["steps"], denoise=sampler["denoise"],
            )[0]
        target_size = _resolution_scale_value(settings.get("target_size"), h3_image_mode=audio_vae is None)
        character_parts = self._image_list(character_rgb)
        if not character_parts:
            raise RuntimeError("MiniMax H3 generation requires a character reference image.")
        character_reference = character_parts[0]

        # Preserve ComfyUI LIST semantics without building an IMAGE batch. Run
        # every B=1 item through the same stage before moving to the next stage,
        # so H3 does not switch DiT -> VAE -> DiT between adjacent poses.
        encoded_items = []
        sampled_items = []
        decoded_images = []
        total = len(pose_parts)
        encoding_progress = self._stage_progress_callback(
            unique_id, stage, "Encoding poses", lora_info, progress_start, progress_total,
        )
        sampling_progress = self._stage_progress_callback(
            unique_id, stage, "Sampling poses", lora_info, progress_start, progress_total,
        )
        decoding_progress = self._stage_progress_callback(
            unique_id, stage, "Decoding poses", lora_info, progress_start, progress_total,
        )
        overall_total = int(progress_total) if progress_total is not None else total
        try:
            encoding_progress(0, total)
            prompts = self._pose_prompts(prompt, total)
            for pose_index, pose in enumerate(pose_parts):
                pose_reference = self._image_list(pose)[0]
                width, height = self._resolution_scale_dimensions(
                    pose_reference, target_size, multiple=32, round_down=align_image1, h3_image_mode=audio_vae is None,
                )
                if audio_vae is None:
                    positive, latent = h3_image.encode(
                        pipe_values["clip"], pipe_values["vae"], prompts[pose_index], width, height,
                        (pose_reference, character_reference),
                    )
                else:
                    positive, latent = _call_comfy_node(
                        "MiniMaxH3ReferenceToVideo", clip=pipe_values["clip"], vae=pipe_values["vae"],
                        audio_vae=audio_vae, prompt=prompts[pose_index], width=width, height=height,
                        length=H3_FRAME_COUNT, ref_image_size="max",
                        ref_images={"ref_image_1": pose_reference, "ref_image_2": character_reference},
                    )
                encoded_items.append((positive, latent))
                del positive, latent
                encoding_progress(len(encoded_items), total)

            sampling_progress(0, total)
            for index, (positive, latent) in enumerate(encoded_items):
                width, height = self._resolution_scale_dimensions(
                    pose_parts[index], target_size, multiple=32, round_down=align_image1, h3_image_mode=audio_vae is None,
                )
                self._log_stage(
                    unique_id, stage,
                    f"H3 pose {progress_start + index + 1}/{overall_total}: {width}x{height}, {sampler['steps']} steps"
                    + _h3_memory_label(sampler_model),
                    current=progress_start + index, total=overall_total,
                    processing_indices=[progress_start + index],
                )
                started_at = time.perf_counter()
                if audio_vae is None:
                    sampled = h3_image.sample(sampler_model, positive, latent, sampler)
                else:
                    guider = _call_comfy_node("BasicGuider", model=sampler_model, conditioning=positive)[0]
                    noise = _call_comfy_node("RandomNoise", noise_seed=sampler["seed"])[0]
                    log_stage("sampling", width=width, height=height, megapixels=target_size / 1024.0,
                              **{**sampler, "cfg": None})
                    sampled = _call_comfy_node(
                        "SamplerCustomAdvanced", noise=noise, guider=guider, sampler=sampler_object,
                        sigmas=sigmas, latent_image=latent,
                    )[0]
                    del guider, noise
                sampled_items.append(sampled)
                encoded_items[index] = None
                del positive, latent, sampled
                self._log_stage(
                    unique_id, stage,
                    f"H3 pose {progress_start + index + 1}/{overall_total} sampled in {time.perf_counter() - started_at:.2f}s"
                    + _h3_memory_label(sampler_model),
                    current=progress_start + index + 1, total=overall_total,
                    processing_indices=[progress_start + index],
                )
                sampling_progress(index + 1, total)

            decoding_progress(0, total)
            for index, sampled in enumerate(sampled_items):
                if audio_vae is None:
                    decoded_images.append(h3_image.decode(pipe_values["vae"], sampled))
                else:
                    decoded_images.append(self._h3_decode(sampled, pipe_values["vae"]))
                sampled_items[index] = None
                del sampled
                decoding_progress(index + 1, total)
        finally:
            encoded_items.clear()
            sampled_items.clear()

        return self._safe_image_batch(decoded_images, stage="MiniMax H3 decode")

    def _run_pose_generation(
        self,
        poses,
        character,
        pipe,
        prompt,
        settings,
        lora_info=None,
        background="Green",
        sampler_settings=None,
        vae_decode_settings=None,
        bg_remove_settings=None,
        unique_id=None,
        stage="pose_generation",
        publish_each=False,
        preview_cache_dir=None,
        progress_start=0,
        progress_total=None,
        align_image1=False,
        snapback_settings=None,
    ):
        pipe_values = self._extract_pipe(pipe)
        pose_parts = self._image_list(poses)
        if publish_each and pose_parts:
            total = len(pose_parts)
            prompts = self._pose_prompts(prompt, total)
            generated = []
            for index, pose in enumerate(pose_parts):
                self._emit(
                    unique_id, stage, "running",
                    message=f"Generating pose {index + 1}/{total}",
                    current=index, total=total, cache_dir=preview_cache_dir,
                    lora_info=lora_info, processing_index=index,
                    preview_aspect=self._image_aspect(pose),
                )
                image = self._run_pose_generation(
                    pose, character, pipe, prompts[index], settings,
                    lora_info=lora_info, background=background,
                    sampler_settings=sampler_settings,
                    vae_decode_settings=vae_decode_settings,
                    bg_remove_settings=bg_remove_settings,
                    unique_id=unique_id, stage=stage,
                    progress_start=index, progress_total=total,
                    align_image1=align_image1,
                )
                if snapback_settings is not None:
                    image = self._apply_snapback(image, pose, snapback_settings,
                                                 "White" if self._is_qi2_pipe(pipe_values) else background)
                generated.append(image)
                self._emit(
                    unique_id, stage, "running", image,
                    f"Generated pose {index + 1}/{total}",
                    index + 1, total, cache_dir=preview_cache_dir,
                    lora_info=lora_info, preview_start=index,
                    replace_images=True,
                    processing_index=index + 1 if index + 1 < total else None,
                    preview_aspect=self._image_aspect(pose),
                )
            return (torch.cat(generated, dim=0) if self._is_qi2_pipe(pipe_values)
                    else self._safe_image_batch(generated, stage="incremental pose generation"))
        qwen_settings = self._qwen_settings(settings, background)
        log_pipe_assets(pipe)
        sampler = self._sampler_settings(pipe_values, sampler_settings)
        vae_decode = self._vae_decode_settings(vae_decode_settings)
        is_ideogram = pipe_values.get("model_kind") == "ideogram4.6"
        if not (self._is_qi2_pipe(pipe_values) or is_ideogram):
            character = VNCCS_MaskExtractor().fill_alpha_with_color(character, background_color=background)[0]
        if self._is_h3_pipe(pipe_values):
            return self._run_h3_pose_generation(
                pose_parts,
                character,
                pipe,
                pipe_values,
                prompt,
                settings,
                lora_info,
                sampler,
                vae_decode,
                unique_id=unique_id,
                stage=stage,
                progress_start=progress_start,
                progress_total=progress_total,
                align_image1=align_image1,
            )
        prompts = [
            self._prompt_with_solid_background(value, background, bg_remove_settings)
            for value in self._pose_prompts(prompt, len(pose_parts))
        ]

        if is_ideogram:
            sampler_model = self._apply_pose_lora_to_model(
                pipe_values["model"], pipe_values["clip"], pipe, lora_info,
            )
            # The pose map defines the canvas, not pixels to restore on the sprite.
            decoded = [
                self._ideogram_edit(
                    pipe_values, sampler_model, text, (pose, character),
                    qwen_settings["target_size"], sampler, snapback=False,
                )
                for pose, text in zip(pose_parts, prompts)
            ]
            return self._safe_image_batch(decoded, stage="Ideogram pose generation")

        if self._is_qi2_pipe(pipe_values):
            resolution = None
            if settings and settings.get("override_resolution") is True:
                resolution = settings.get("resolution", 1024)
            encode_progress = self._stage_progress_callback(
                unique_id, stage, "Encoding poses", lora_info, progress_start, progress_total,
            )
            sample_progress = self._stage_progress_callback(
                unique_id, stage, "Sampling poses", lora_info, progress_start, progress_total,
            )
            decode_progress = self._stage_progress_callback(
                unique_id, stage, "Decoding poses", lora_info, progress_start, progress_total,
            )
            total = len(pose_parts)
            decoded = []
            encode_progress(0, total)
            sampler_model = self._apply_pose_lora_to_model(
                pipe_values["model"], pipe_values["clip"], pipe, lora_info,
            )
            sampler_model, turbo = self._qi2_prepare_model(sampler_model, pipe, pipe_values)
            sample_progress(0, total)
            decode_progress(0, total)
            for index, pose in enumerate(pose_parts, start=1):
                positive = negative = latent = samples = None
                try:
                    positive, negative, latent = self._qi2_encode(
                        pipe_values, prompts[index - 1],
                        (pose, character), target_size=qwen_settings["target_size"],
                        resolution=resolution,
                    )
                    encode_progress(index, total, index - 1)
                    samples = self._qi2_sample(
                        sampler_model, positive, negative, latent, sampler, turbo=turbo,
                    )
                    sample_progress(index, total, index - 1)
                    decoded.append(self._qi2_decode(samples, pipe_values["vae"]).detach().cpu())
                    decode_progress(index, total)
                finally:
                    del positive, negative, latent, samples
            return torch.cat(decoded, dim=0)

        if not self._is_klein_pipe(pipe_values):
            raise RuntimeError(f"Unsupported pose generation model family: {pipe_values.get('model_kind') or 'unknown'}")
        encoder_class = "VNCCS_Flux_Klein_Encoder"
        encoder_kwargs = {
            "clip": pipe_values["clip"],
            "vae": pipe_values["vae"],
            "image2": character,
        }
        if self._is_klein_pipe(pipe_values):
            encoder_kwargs.update(
                upscale_method="lanczos",
                megapixels=_resolution_scale_megapixels(qwen_settings["target_size"]),
                resolution_steps=1,
                align_image1=align_image1,
            )
        else:
            encoder_kwargs.update(qwen_settings)
        positive_list, negative_list, latent_list = self._run_list_mapped(
            encoder_class,
            {"image1": pose_parts, "prompt": prompts},
            progress_callback=self._stage_progress_callback(
                unique_id, stage, "Encoding poses", lora_info, progress_start, progress_total,
            ),
            _vnccs_node_id=unique_id,
            **encoder_kwargs,
        )

        sampler_model = self._apply_pose_lora_to_model(pipe_values["model"], pipe_values["clip"], pipe, lora_info)
        for index, (positive, negative) in enumerate(zip(positive_list, negative_list), start=1):
            self._validate_conditioning_for_model(pipe_values, positive, negative, f"Pose Generation item {index}")
        if positive_list:
            del positive, negative
        log_stage("sampling", **sampler)
        sampled_list = self._run_list_mapped(
            "KSampler",
            {"positive": positive_list, "negative": negative_list, "latent_image": latent_list},
            progress_callback=self._stage_progress_callback(
                unique_id, stage, "Sampling poses", lora_info, progress_start, progress_total,
            ),
            consume_inputs=True,
            _vnccs_node_id=unique_id,
            model=sampler_model,
            **sampler,
        )[0]

        decoded_list = self._run_list_mapped(
            "VAEDecodeTiled",
            {"samples": sampled_list},
            progress_callback=self._stage_progress_callback(
                unique_id, stage, "Decoding poses", lora_info, progress_start, progress_total,
            ),
            consume_inputs=True,
            _vnccs_node_id=unique_id,
            vae=pipe_values["vae"],
            **vae_decode,
        )[0]

        return self._safe_image_batch(decoded_list, stage="pose generation decode")

    def _run_remove_clothes(
        self,
        character,
        pipe,
        settings,
        lora_info=None,
        sampler_settings=None,
        vae_decode_settings=None,
        unique_id=None,
    ):
        pipe_values = self._extract_pipe(pipe)
        log_pipe_assets(pipe)
        qwen_settings = self._qwen_settings(
            settings,
            settings.get("background_color", "White"),
        )
        sampler = self._sampler_settings(pipe_values, sampler_settings)
        if pipe_values.get("model_kind") == "ideogram4.6":
            log_event("lora_skipped", model="Clothes Core", reason="No Ideogram adapter")
            return self._ideogram_edit(
                pipe_values, pipe_values["model"], settings.get("prompt", DEFAULT_WIDGET_DATA["remove_clothes"]["prompt"]),
                (character,), qwen_settings["target_size"], sampler, snapback=False,
            )
        vae_decode = self._vae_decode_settings(vae_decode_settings)
        character_rgb = character if self._is_qi2_pipe(pipe_values) else VNCCS_MaskExtractor().fill_alpha_with_color(
            character, background_color="Green",
        )[0]

        encoding_progress = self._stage_progress_callback(unique_id, "remove_clothes", "Encoding source character", lora_info)
        sampling_progress = self._stage_progress_callback(unique_id, "remove_clothes", "Sampling source character", lora_info)
        decoding_progress = self._stage_progress_callback(unique_id, "remove_clothes", "Decoding source character", lora_info)
        encoding_progress(0, 1)
        prompt = settings.get("prompt", DEFAULT_WIDGET_DATA["remove_clothes"]["prompt"])
        is_h3 = self._is_h3_pipe(pipe_values)
        image_mode = is_h3 and pipe_values.get("audio_vae") is None
        if image_mode:
            width, height = self._resolution_scale_dimensions(character_rgb, settings.get("target_size"), h3_image_mode=True)
            positive, latent = h3_image.encode(
                pipe_values["clip"], pipe_values["vae"], prompt, width, height, (character_rgb,),
            )
            negative = positive
        elif is_h3:
            require_h3_still_support()
            width, height = self._resolution_scale_dimensions(character_rgb, qwen_settings["target_size"])
            positive, latent = _call_comfy_node(
                "MiniMaxH3ReferenceToVideo",
                clip=pipe_values["clip"], vae=pipe_values["vae"], audio_vae=pipe_values["audio_vae"],
                prompt=prompt, width=width, height=height, length=H3_FRAME_COUNT,
                ref_image_size="max", ref_images={"ref_image_1": character_rgb},
            )
            negative = None
        else:
            positive, negative, latent = self._encoder_call(
                pipe_values, prompt, image1=character_rgb, qwen_settings=qwen_settings,
            )
        encoding_progress(1, 1)

        sampler_model = pipe_values["model"]
        if not image_mode:
            sampler_model = self._apply_lora_to_model(
                sampler_model, pipe_values["clip"], pipe, lora_info, "Remove Clothes",
            )
        try:
            turbo = False
            if self._is_qi2_pipe(pipe_values):
                sampler_model, turbo = self._qi2_prepare_model(sampler_model, pipe, pipe_values)
            self._validate_conditioning_for_model(pipe_values, positive, negative, "Remove Clothes")
            sampling_progress(0, 1)
            if image_mode:
                sampled = h3_image.sample(sampler_model, positive, latent, sampler)
            elif is_h3:
                sampler_node = _call_comfy_node("KSamplerSelect", sampler_name=sampler["sampler_name"])[0]
                sigmas = _call_comfy_node(
                    "BasicScheduler", model=sampler_model, scheduler=sampler["scheduler"],
                    steps=sampler["steps"], denoise=sampler["denoise"],
                )[0]
                guider = _call_comfy_node("BasicGuider", model=sampler_model, conditioning=positive)[0]
                noise = _call_comfy_node("RandomNoise", noise_seed=sampler["seed"])[0]
                log_stage("sampling", width=width, height=height,
                          megapixels=_resolution_scale_megapixels(qwen_settings["target_size"]),
                          **{**sampler, "cfg": None})
                sampled = _call_comfy_node(
                    "SamplerCustomAdvanced", noise=noise, guider=guider, sampler=sampler_node,
                    sigmas=sigmas, latent_image=latent,
                )[0]
            elif self._is_qi2_pipe(pipe_values):
                sampled = self._qi2_sample(
                    sampler_model, positive, negative, latent, sampler, turbo=turbo,
                )
            else:
                log_stage("sampling", **sampler)
                sampled = _call_comfy_node(
                    "KSampler", model=sampler_model, positive=positive,
                    negative=negative, latent_image=latent, **sampler,
                )[0]
            sampling_progress(1, 1)

            decoding_progress(0, 1)
            if image_mode:
                decoded = h3_image.decode(pipe_values["vae"], sampled)
            elif is_h3:
                decoded = self._h3_decode(sampled, pipe_values["vae"])
            elif self._is_qi2_pipe(pipe_values):
                decoded = self._qi2_decode(sampled, pipe_values["vae"])
            else:
                decoded = _call_comfy_node(
                    "VAEDecodeTiled",
                    samples=sampled,
                    vae=pipe_values["vae"],
                    **vae_decode,
                )[0]
            decoding_progress(1, 1)
            return decoded
        finally:
            if sampler_model is not pipe_values["model"]:
                sampler_model.detach()
                sampler_model.cleanup()

    def _run_upscaler_models(self, settings, node_id=None):
        defaults = DEFAULT_WIDGET_DATA["upscaler"]
        mappings = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", {}) if comfy_nodes else {}
        missing = [
            name for name in ("SeedVR2Preprocess", "SeedVR2Conditioning", "SeedVR2PostProcessing")
            if name not in mappings
        ]
        if missing:
            raise RuntimeError(
                "Native SeedVR2 requires a newer ComfyUI release. Update ComfyUI and restart it. "
                f"Missing nodes: {', '.join(missing)}"
            )
        self._clean_vram_for_seedvr()
        dit = _call_comfy_node(
            "UNETLoader",
            unet_name=settings["model"],
            weight_dtype="default",
            _vnccs_node_id=node_id,
        )[0]
        log_event("model_loaded", role="SeedVR2", model=settings["model"], loader="UNETLoader")
        vae_name = settings.get("vae", defaults["vae"])
        if vae_name in SEEDVR_VAE_FILES:
            _ensure_seedvr_vae_model(vae_name)
        vae = _call_comfy_node(
            "VAELoader",
            vae_name=vae_name,
            _vnccs_node_id=node_id,
        )[0]
        log_event("model_loaded", role="SeedVR2 VAE", model=vae_name, loader="VAELoader")
        return dit, vae

    def _resolve_seedvr_attention_mode(self, settings):
        defaults = DEFAULT_WIDGET_DATA["upscaler"]
        requested = str(settings.get("attention_mode", "") or "").strip()
        manual = _as_bool(settings.get("attention_mode_manual", False), False)
        if not manual and requested in {"", "sdpa"}:
            return _detect_seedvr_attention_mode()
        if requested in SEEDVR_ATTENTION_MODES:
            return requested
        return defaults.get("attention_mode", "sdpa")

    def _clean_vram_for_seedvr(self):
        gc.collect()
        if model_management is not None:
            model_management.unload_all_models()
            model_management.soft_empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()


    def _run_seedvr_upscale_batch(
        self,
        images,
        dit,
        vae,
        settings,
        seed,
        stage="upscaler",
        node_id=None,
        cache_dir=None,
    ):
        batch = self._safe_image_batch(images, stage=f"{stage} SeedVR input")
        if not torch.is_tensor(batch) or batch.ndim != 4 or batch.shape[0] == 0:
            return []
        results = []
        total = int(batch.shape[0])
        for index in range(total):
            # Native SeedVR2 interprets a 4-D IMAGE tensor as video frames, not
            # an image batch. Run every generator image independently.
            upscaled = self._run_seedvr_upscale_one(
                batch[index:index + 1], dit, vae, settings, seed, node_id=node_id,
            )
            results.extend(self._split_batch(upscaled))
            self._emit(
                node_id,
                stage,
                "running",
                images=None,
                message=f"SeedVR upscaled image {index + 1} of {total}",
                current=index + 1,
                total=total,
                cache_dir=cache_dir,
            )
        return results

    def _seedvr_target_dimensions(self, image, settings):
        if not torch.is_tensor(image) or image.ndim != 4:
            raise ValueError(f"SeedVR input must be a 4-D IMAGE tensor, got {type(image).__name__}")
        height, width = int(image.shape[1]), int(image.shape[2])
        if height < 2 or width < 2:
            raise ValueError(f"SeedVR input dimensions must be at least 2x2, got {width}x{height}")

        defaults = DEFAULT_WIDGET_DATA["upscaler"]
        resolution = max(2, int(settings.get("resolution", defaults["resolution"])))
        max_resolution = max(0, int(settings.get("max_resolution", defaults["max_resolution"])))

        if width <= height:
            target_width = resolution
            target_height = int(resolution * height / width)
        else:
            target_height = resolution
            target_width = int(resolution * width / height)

        longest_edge = max(target_width, target_height)
        if max_resolution > 0 and longest_edge > max_resolution:
            scale = max_resolution / longest_edge
            target_width = round(target_width * scale)
            target_height = round(target_height * scale)

        return max(2, target_width), max(2, target_height)

    def _run_seedvr_upscale_one(self, image, dit, vae, settings, seed, node_id=None):
        defaults = DEFAULT_WIDGET_DATA["upscaler"]
        target_width, target_height = self._seedvr_target_dimensions(image, settings)
        resized = _call_comfy_node(
            "ImageScale",
            image=image,
            upscale_method="bicubic",
            width=target_width,
            height=target_height,
            crop="disabled",
            _vnccs_node_id=node_id,
        )[0]
        preprocessed = _call_comfy_node(
            "SeedVR2Preprocess", resized_images=resized, _vnccs_node_id=node_id,
        )[0]
        latent = _call_comfy_node(
            "VAEEncodeTiled", pixels=preprocessed, vae=vae,
            tile_size=int(settings.get("encode_tile_size", defaults["encode_tile_size"])),
            overlap=int(settings.get("encode_tile_overlap", defaults["encode_tile_overlap"])),
            temporal_size=64,
            temporal_overlap=8,
            _vnccs_node_id=node_id,
        )[0]
        positive, negative = _call_comfy_node(
            "SeedVR2Conditioning", model=dit, vae_conditioning=latent,
            _vnccs_node_id=node_id,
        )[:2]
        sampler = dict(seed=int(seed), steps=1, cfg=1.0, sampler_name="euler", scheduler="simple", denoise=1.0)
        log_stage("sampling", model="SeedVR2", width=target_width, height=target_height,
                  color_correction=settings.get("color_correction", defaults["color_correction"]), **sampler)
        sampled = _call_comfy_node(
            "KSampler", model=dit, positive=positive, negative=negative,
            latent_image=latent,
            **sampler,
            _vnccs_node_id=node_id,
        )[0]
        decoded = _call_comfy_node(
            "VAEDecodeTiled", samples=sampled, vae=vae,
            tile_size=int(settings.get("decode_tile_size", defaults["decode_tile_size"])),
            overlap=int(settings.get("decode_tile_overlap", defaults["decode_tile_overlap"])),
            temporal_size=64,
            temporal_overlap=8,
            _vnccs_node_id=node_id,
        )[0]
        return _call_comfy_node(
            "SeedVR2PostProcessing", images=decoded, original_resized_images=resized,
            color_correction_method=settings.get("color_correction", defaults["color_correction"]),
            _vnccs_node_id=node_id,
        )[0]

    def _upscaler_seed(self, settings, pipe_seed):
        if _as_bool(settings.get("inherit_pipe_seed", True), True):
            return int(pipe_seed)
        return int(settings.get("seed", DEFAULT_WIDGET_DATA["upscaler"]["seed"]))

    def _restore_native_alpha(self, source, result):
        source = self._list_to_batch(source)
        result = self._list_to_batch(result)
        if (
            not torch.is_tensor(source) or source.ndim != 4 or source.shape[-1] < 4
            or not torch.is_tensor(result) or result.ndim != 4 or result.shape[-1] < 3
        ):
            return result
        alpha = source[..., 3:4].movedim(-1, 1)
        alpha = torch.nn.functional.interpolate(
            alpha,
            size=(int(result.shape[1]), int(result.shape[2])),
            mode="bilinear",
            align_corners=False,
        ).movedim(1, -1)
        if alpha.shape[0] != result.shape[0]:
            if alpha.shape[0] == 1:
                alpha = alpha.expand(result.shape[0], -1, -1, -1)
            else:
                alpha = alpha[:result.shape[0]]
        return torch.cat([result[..., :3], alpha.to(device=result.device, dtype=result.dtype)], dim=-1)

    def _run_upscaler(self, image, background, settings, seed, unique_id=None, cache_dir=None, stage="upscaler", bg_remove_settings=None):
        native_bg_remove = self._is_native_bg_remove(bg_remove_settings)
        source_image = self._list_to_batch(image)
        model_image = source_image[..., :3] if native_bg_remove and torch.is_tensor(source_image) and source_image.ndim == 4 and source_image.shape[-1] >= 4 else image
        images = self._split_batch(model_image)
        total = len(images)
        seed = self._upscaler_seed(settings, seed)
        mode = _upscaler_mode(settings)
        if mode == "off":
            log_event("upscaler_skipped", stage=stage, reason="Disabled")
            result = self._list_to_batch(image)
            return result

        self._log_stage(unique_id, stage, f"Loading SeedVR models for {total} image(s)", current=0, total=total, cache_dir=cache_dir)
        dit, vae = self._run_upscaler_models(settings, node_id=unique_id)
        self._log_stage(unique_id, stage, f"Running SeedVR batch: {self._batch_shape_label(images)}", current=0, total=total, cache_dir=cache_dir)
        started_at = time.time()
        results = self._run_seedvr_upscale_batch(
            images,
            dit,
            vae,
            settings,
            seed,
            stage=stage,
            node_id=unique_id,
            cache_dir=cache_dir,
        )
        elapsed = time.time() - started_at
        self._log_stage(unique_id, stage, f"SeedVR finished in {elapsed:.1f}s; normalizing output batch", current=total, total=total, cache_dir=cache_dir)
        result_batch = self._safe_image_batch(results, stage=stage) if results else self._list_to_batch(image)
        if native_bg_remove:
            result_batch = self._restore_native_alpha(source_image, result_batch)
        return result_batch

    def _run_source_upscaler(self, image, settings, seed, unique_id=None, cache_dir=None, stage="source_upscaler"):
        images = self._split_batch(image)
        total = len(images)
        seed = self._upscaler_seed(settings, seed)
        mode = _upscaler_mode(settings)
        if mode == "off":
            log_event("upscaler_skipped", stage=stage, reason="Disabled")
            result = self._list_to_batch(image)
            return result

        self._log_stage(unique_id, stage, f"Loading SeedVR models for {total} source image(s)", current=0, total=total, cache_dir=cache_dir)
        dit, vae = self._run_upscaler_models(settings, node_id=unique_id)
        self._log_stage(unique_id, stage, f"Running SeedVR source batch: {self._batch_shape_label(images)}", current=0, total=total, cache_dir=cache_dir)
        started_at = time.time()
        results = self._run_seedvr_upscale_batch(
            images,
            dit,
            vae,
            settings,
            seed,
            stage=stage,
            node_id=unique_id,
            cache_dir=cache_dir,
        )
        elapsed = time.time() - started_at
        self._log_stage(unique_id, stage, f"SeedVR source batch finished in {elapsed:.1f}s; normalizing output batch", current=total, total=total, cache_dir=cache_dir)
        result_batch = self._safe_image_batch(results, stage=stage) if results else self._list_to_batch(image)
        return result_batch

    def _screen_mode_from_background(self, background):
        normalized = str(background or "").strip().lower()
        if normalized in {"green", "blue", "red"}:
            return normalized
        return "auto"

    def _chroma_preset(self, settings):
        preset_name = str(settings.get("preset", "balanced") or "balanced").strip().lower()
        preset = dict(CHROMA_KEY_PRESETS.get(preset_name, CHROMA_KEY_PRESETS["balanced"]))
        if _as_bool(settings.get("use_preset_values", True), True):
            return preset
        for key, default in tuple(preset.items()):
            value = settings.get(key, default)
            if isinstance(default, bool):
                preset[key] = _as_bool(value, default)
            elif isinstance(default, int):
                preset[key] = int(value)
            elif isinstance(default, float):
                preset[key] = float(value)
            else:
                preset[key] = str(value)
        return preset

    def _bg_remove_disabled(self, settings):
        return str(settings.get("preset", "") or "").strip().lower() in {"disabled", "native"}

    def _run_bg_remove(self, images, settings, background="Green", unique_id=None, cache_dir=None, stage="bg_remove", normalized=False, preview_indices=None):
        if self._bg_remove_disabled(settings):
            batch = images if normalized else self._list_to_batch(images)
            total = int(batch.shape[0]) if torch.is_tensor(batch) and batch.ndim == 4 else 0
            self._log_stage(unique_id, stage, f"Chroma key disabled; preparing sprite output for {self._batch_shape_label(batch)}", current=total, total=total, cache_dir=cache_dir)
            return batch
        preset = self._chroma_preset(settings)
        batch = self._list_to_batch(images)
        total = int(batch.shape[0]) if torch.is_tensor(batch) and batch.ndim == 4 else 0
        requested_screen_mode = str(settings.get("screen_mode", "from_background") or "from_background").strip().lower()
        screen_mode = (
            self._screen_mode_from_background(background)
            if requested_screen_mode == "from_background"
            else requested_screen_mode
        )
        self._log_stage(unique_id, stage, f"Running chroma key preset '{str(settings.get('preset', 'balanced') or 'balanced')}' with screen mode '{screen_mode}' on {self._batch_shape_label(batch)}", current=0, total=total, cache_dir=cache_dir, processing_indices=preview_indices if preview_indices is not None else list(range(total)))
        started_at = time.time()
        result = VNCCSChromaKey().chroma_key(
            batch,
            float(preset["tolerance"]),
            float(preset["softness"]),
            float(preset["despill_strength"]),
            int(preset["edge_width"]),
            float(preset["matte_cleanup"]),
            float(preset["foreground_recover"]),
            float(preset["edge_decontaminate"]),
            float(preset["edge_choke"]),
            str(preset["matte_method"]),
            screen_mode,
            str(preset["output_mode"]),
        )[0]
        elapsed = time.time() - started_at
        self._log_stage(unique_id, stage, f"Chroma key finished in {elapsed:.1f}s; preparing final sprites", current=total, total=total, cache_dir=cache_dir, processing_indices=[])
        return result

    def _tensor_item_to_pil(self, image):
        array = (image.detach().cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)
        mode = "RGBA" if array.shape[-1] == 4 else "RGB"
        return Image.fromarray(array, mode=mode)

    def _version_dir(self, target_dir):
        version = 1
        while True:
            candidate = os.path.join(target_dir, f"V{version}")
            if not os.path.exists(candidate):
                return candidate
            version += 1

    def _prepare_sprite_inputs(self, pipe, cache_dir, widget_payload, regenerate_from,
                               poses, character, prompt, background, sheets_path):
        native_references = self._extract_pipe(pipe).get("model_kind") in {"qi2", "ideogram4.6"}
        if regenerate_from:
            # The HTTP handler has already decoded and validated this snapshot.
            cached_inputs = self.__dict__.pop("_regeneration_inputs", None) or _load_run_inputs(cache_dir)
            poses = cached_inputs.get("poses", poses)
            character = cached_inputs.get("character", character)
            prompt = cached_inputs.get("prompt", prompt)
            background = cached_inputs.get("background", background)
            sheets_path = cached_inputs.get("sheets_path", sheets_path)
        else:
            _rotate_preview_cache(cache_dir)
            _save_run_inputs(
                cache_dir,
                poses=self._image_list(poses) if native_references else self._list_to_batch(poses),
                character=character if native_references else self._list_to_batch(character),
                prompt=prompt if isinstance(prompt, list) else str(prompt or ""),
                background=str(background or ""),
                sheets_path=str(sheets_path or ""),
                widget_payload=widget_payload,
            )
        return poses, character, prompt, background, sheets_path, native_references

    def _save_final_sprites(self, images, sheets_path, character_name="", sprite_set="Naked", version_existing=True, normalized=False, publication=None):
        character_root = _character_root_from_sheets_path(sheets_path, character_name)
        if not character_root:
            return []

        images = images if normalized else self._list_to_batch(images)
        if images is None or not torch.is_tensor(images):
            return []
        if images.ndim == 3:
            images = images.unsqueeze(0)
        if not images.shape[0]:
            raise ValueError("No sprite images to publish")

        sprite_set = _safe_sprite_set(sprite_set, "Naked")
        target_dir = safe_join_under(character_root, "Sprites", sprite_set, "Neutral")
        saved = []
        with staged_image_batch(target_dir, version_existing=version_existing, lock_root=character_root, publication=publication) as stage:
            for index, image in enumerate(images, start=1):
                filename = f"sprite_pose_{index:04d}.png"
                path = os.path.join(stage, filename)
                self._tensor_item_to_pil(image).save(path, format="PNG")
                with Image.open(path) as verification:
                    verification.verify()
                saved.append(os.path.join(target_dir, filename))
        return saved

    @logged_operation("CharacterGenerator", "generate")
    @serialized_generator
    def process(self, poses, character, pipe, prompt, background="Green", widget_data="{}", sheets_path="", unique_id=None):
        settings = self._settings(widget_data, pipe)
        widget_payload = self._widget_data(widget_data)
        unique_id = self._unwrap_scalar(unique_id)
        self._begin_progress(widget_payload, unique_id)
        try:
            regenerate_from = self._regenerate_from(widget_payload)
            regenerate_index = self._regenerate_index(widget_payload)
            character_name = widget_payload.get("character_name", "")
            character = self._unwrap_scalar(character)
            pipe = self._unwrap_scalar(pipe)
            background = self._unwrap_scalar(background)
            sheets_path = self._unwrap_scalar(sheets_path)
            cache_dir = _character_cache_dir_from_sheets_path(sheets_path, widget_payload.get("character_name", ""), unique_id, self._progress_scope)
            _remember_generator_context(unique_id, self._generator_type, cache_dir, pipe, self._progress_scope)
            poses, character, prompt, background, sheets_path, native_references = self._prepare_sprite_inputs(
                pipe, cache_dir, widget_payload, regenerate_from, poses, character, prompt, background, sheets_path)
            pose_lora_info = self._find_pose_lora(pipe)
            order = ("pose_generation", "upscaler", "bg_remove")
            if not self._should_regenerate_stage(order, regenerate_from, "pose_generation"):
                pose_images = self._load_cached_stage(cache_dir, "pose_generation", unique_id, "Using cached pose generation")
            else:
                pose_images = None
            if pose_images is None:
                pose_input = self._slice_batch_item(poses, regenerate_index) if regenerate_index is not None else poses
                self._emit(
                    unique_id,
                    "pose_generation",
                    "running",
                    message="Preparing pose generation",
                    current=0,
                    total=len(self._image_list(pose_input)),
                    cache_dir=cache_dir,
                    lora_info=pose_lora_info,
                    preview_aspect=self._image_aspect(pose_input),
                )
                pose_images = self._run_pose_generation(
                    pose_input,
                    character,
                    pipe,
                    self._slice_pose_prompt(prompt, regenerate_index),
                    settings["pose_generation"],
                    lora_info=pose_lora_info,
                    background=background,
                    sampler_settings=settings["pose_sampler"],
                    vae_decode_settings=settings["vae_decode"],
                    bg_remove_settings=settings["bg_remove"],
                    unique_id=unique_id,
                    publish_each=regenerate_index is None,
                    preview_cache_dir=cache_dir,
                )
                if regenerate_index is not None:
                    pose_images = self._replace_batch_item(_load_cached_images(cache_dir, "pose_generation"), regenerate_index, pose_images)
                self._save_stage(cache_dir, "pose_generation", pose_images)
            pose_total = pose_images.shape[0] if torch.is_tensor(pose_images) and pose_images.ndim == 4 else 0
            self._emit(unique_id, "pose_generation", "done", pose_images, f"Generated {pose_total} pose images", pose_total, pose_total, cache_dir=cache_dir, lora_info=pose_lora_info)

            up_total = pose_total
            if not self._should_regenerate_stage(order, regenerate_from, "upscaler"):
                upscaled = self._load_cached_stage(cache_dir, "upscaler", unique_id, "Using saved upscaler images", expected_count=pose_total)
            else:
                upscaled = None
            if upscaled is None:
                upscaler_input = self._slice_batch_item(pose_images, regenerate_index) if regenerate_index is not None else pose_images
                self._emit(unique_id, "upscaler", "running", None, f"Preparing upscaler for {1 if regenerate_index is not None else up_total} images", 0, 1 if regenerate_index is not None else up_total, cache_dir=cache_dir)
                upscaled = self._run_upscaler(
                    upscaler_input,
                    background,
                    settings["upscaler"],
                    self._extract_pipe(pipe)["seed"],
                    unique_id=unique_id,
                    cache_dir=cache_dir,
                    bg_remove_settings=settings["bg_remove"],
                )
                if regenerate_index is not None:
                    upscaled = self._replace_batch_item(_load_upscaled_images(cache_dir, "upscaler", pose_total), regenerate_index, upscaled)
                self._save_upscaled_stage(cache_dir, "upscaler", upscaled, unique_id)

            bg_total = upscaled.shape[0] if torch.is_tensor(upscaled) and upscaled.ndim == 4 else 0
            bg_input = self._slice_batch_item(upscaled, regenerate_index) if regenerate_index is not None else upscaled
            bg_run_total = 1 if regenerate_index is not None else bg_total
            bg_disabled = self._bg_remove_disabled(settings["bg_remove"])
            bg_action = "Chroma key skipped; saving output for" if bg_disabled else "Removing background for"
            self._emit(unique_id, "bg_remove", "running", None if bg_disabled else bg_input, f"{bg_action} {bg_run_total} images", 0, bg_run_total, cache_dir=cache_dir)
            final_images = self._run_bg_remove(
                bg_input,
                settings["bg_remove"],
                background=background,
                unique_id=unique_id,
                cache_dir=cache_dir,
                stage="bg_remove",
                normalized=bg_disabled,
            )
            if regenerate_index is not None:
                final_images = self._replace_batch_item(_load_cached_images(cache_dir, "bg_remove"), regenerate_index, final_images)
            self._save_stage(cache_dir, "bg_remove", final_images, normalized=bg_disabled)
            character_root = _character_root_from_sheets_path(sheets_path, character_name)
            with image_publication(character_root) as publication:
                saved_paths = self._save_final_sprites(final_images, sheets_path, character_name,
                    version_existing=not regenerate_from, normalized=bg_disabled, publication=publication)
                if saved_paths and character_root and self._archive_original_sprites:
                    original_root = safe_join_under(character_root, "Sprites", "Original")
                    for source_dir in (original_root, safe_join_under(original_root, "Neutral"),
                                       safe_join_under(original_root, "neutral")):
                        archive_current_image_batch(source_dir, lock_root=character_root, publication=publication)
            saved_suffix = f"; saved {len(saved_paths)} sprites" if saved_paths else ""
            bg_done = "Chroma key skipped for" if bg_disabled else "Background removed from"
            self._emit(unique_id, "bg_remove", "done", final_images, f"{bg_done} {bg_total} images{saved_suffix}", bg_total, bg_total, cache_dir=cache_dir, preview_paths=saved_paths if bg_disabled else None)
            return final_images, final_images, pose_images, upscaled
        except Exception as exc:
            _forget_generator_context(unique_id, getattr(self, "_progress_scope", None))
            self._emit(unique_id, "error", "error", message=str(exc))
            raise


class VNCCS_AdditionalPosesGenerator(VNCCS_CharacterGenerator):
    DESCRIPTION = "Generate and append poses to the character, costume and emotion selected in VNCCS Additional Poses."
    _generator_type = "VNCCS_AdditionalPosesGenerator"
    _archive_original_sprites = False

    @classmethod
    def INPUT_TYPES(cls):
        inputs = super().INPUT_TYPES()
        inputs["required"].update(inputs.pop("optional"))
        inputs["required"]["background"] = ("STRING", {"forceInput": True})
        return inputs

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")

    def process(self, poses, character, pipe, prompt, background="Green", widget_data="{}", sheets_path="", unique_id=None):
        sheets_path = self._unwrap_scalar(sheets_path)
        selection = additional_poses_destination(sheets_path)
        with character_storage_lock(character_dir(selection[0])):
            if load_config(selection[0], strict=True) is None:
                raise FileNotFoundError(f"Character '{selection[0]}' has no saved configuration.")
            additional_pose_sprite_paths(*selection)
        data = self._widget_data(widget_data)
        if self._regenerate_from(data) or self._regenerate_index(data) is not None:
            raise ValueError("Queue Additional Poses Generator to add new poses.")
        data["character_name"] = selection[0]
        data.setdefault("pose_generation", {})["background_color"] = "from_generator"
        bg_remove = data.setdefault("bg_remove", {})
        bg_remove["screen_mode"] = "from_background"
        background = str(self._unwrap_scalar(background) or "Green").strip()
        if background.casefold() in {"alpha", "transparent"}:
            if self._extract_pipe(self._unwrap_scalar(pipe)).get("model_kind") in {"qi2", "ideogram4.6"}:
                bg_remove["preset"] = "Native"
            else:
                background = "Green"
                bg_remove["preset"] = "balanced"
        elif "preset" not in bg_remove or self._is_native_bg_remove(bg_remove):
            bg_remove["preset"] = "balanced"
        return super().process(poses, character, pipe, prompt, background, json.dumps(data), sheets_path, unique_id)

    def _save_final_sprites(self, images, sheets_path, character_name="", sprite_set="Naked", version_existing=True, normalized=False, publication=None):
        character, costume, emotion = additional_poses_destination(sheets_path)
        root = character_dir(character)
        batch = self._image_list(images)
        if not batch:
            raise ValueError("No additional poses to publish.")
        with character_storage_lock(root):
            if load_config(character, strict=True) is None:
                raise FileNotFoundError(f"Character '{character}' has no saved configuration.")
            directory = additional_pose_sprite_paths(character, costume, emotion)[0].parent
            # Use pose filenames even for emotions, whose per-neutral variants reserve sprite_<emotion>_<index>.
            numbers = (re.search(r"_(\d+)$", entry.stem) for entry in directory.iterdir())
            start = 1 + max((int(match[1]) for match in numbers if match), default=0)
            saved = []
            with staged_image_batch(directory, version_existing=False, lock_root=root, publication=publication) as stage:
                for index, image in enumerate(batch, start):
                    filename = f"sprite_pose_{index:04d}.png"
                    path = os.path.join(stage, filename)
                    self._tensor_item_to_pil(image[0]).save(path, format="PNG")
                    with Image.open(path) as verification:
                        verification.verify()
                    saved.append(str(directory / filename))
            return saved


class VNCCS_BackgroundGenerator(VNCCS_CharacterGenerator):
    INPUT_IS_LIST = True
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("backgrounds", "source_upscaled", "variations")
    OUTPUT_IS_LIST = (True, False, True)
    DESCRIPTION = "Upscale the source background, generate every Prompt list variant with the Control Center model, then optionally upscale the variants. Save complete sets beside the background JSON."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "pipe": ("VNCCS_PIPE",), "background": ("IMAGE",),
            "prompt": ("STRING", {"forceInput": True}),
            "widget_data": ("STRING", {"default": json.dumps(DEFAULT_WIDGET_DATA), "multiline": True, "dynamicPrompts": False}),
        }, "hidden": {"unique_id": "UNIQUE_ID"}}

    def _background_tasks(self, prompt, payload=None):
        from .background_creator import MAX_JSON_BYTES, _id, normalize_variants, variant_prompt
        values = prompt if isinstance(prompt, list) else [prompt]
        if len(values) > 64 or any(not isinstance(value, str) for value in values):
            raise ValueError("Connect the Background Creator Prompt LIST with one entry per variant")
        if not values:
            payload = payload or {}
            return (_id(payload.get("background_id")), payload.get("background_source_image_id")), []
        if sum(len(value.encode("utf-8")) for value in values) > MAX_JSON_BYTES:
            raise ValueError("Background variant prompts are too large")
        entries = [json.loads(value) for value in values]
        if any(not isinstance(entry, dict) for entry in entries):
            raise ValueError("Background Prompt entries must contain variant parameters")
        cards = normalize_variants(entries)
        identity = (_id(entries[0].get("background_id")), _id(entries[0].get("source_image_id")))
        if any((entry.get("background_id"), entry.get("source_image_id")) != identity for entry in entries):
            raise ValueError("Every variant must belong to the same background and source image")
        return identity, [{**card, "prompt": variant_prompt(card)} for card in cards]

    def _background_variant(self, source, pipe, values, prompt, settings, unique_id):
        sampler = self._sampler_settings(values, settings["pose_sampler"])
        target = settings["pose_generation"]["target_size"]
        model = values["model"]
        if values.get("model_kind") == "ideogram4.6":
            return self._ideogram_edit(values, model, prompt, (source,), target, sampler)
        if self._is_h3_pipe(values):
            width, height = self._resolution_scale_dimensions(
                source, target, multiple=32, h3_image_mode=values.get("audio_vae") is None,
            )
            if values.get("audio_vae") is None:
                positive, latent = h3_image.encode(values["clip"], values["vae"], prompt, width, height, (source,))
                return h3_image.decode(values["vae"], h3_image.sample(model, positive, latent, sampler))
            require_h3_still_support()
            positive, latent = _call_comfy_node(
                "MiniMaxH3ReferenceToVideo", clip=values["clip"], vae=values["vae"], audio_vae=values["audio_vae"],
                prompt=prompt, width=width, height=height, length=H3_FRAME_COUNT,
                ref_image_size="max", ref_images={"ref_image_1": source}, _vnccs_node_id=unique_id,
            )
            noise = _call_comfy_node("RandomNoise", noise_seed=sampler["seed"])[0]
            guider = _call_comfy_node("BasicGuider", model=model, conditioning=positive)[0]
            algorithm = _call_comfy_node("KSamplerSelect", sampler_name=sampler["sampler_name"])[0]
            sigmas = _call_comfy_node("BasicScheduler", model=model, scheduler=sampler["scheduler"],
                                      steps=sampler["steps"], denoise=sampler["denoise"])[0]
            log_stage("sampling", width=width, height=height, megapixels=_resolution_scale_megapixels(target),
                      **{**sampler, "cfg": None})
            samples = _call_comfy_node("SamplerCustomAdvanced", noise=noise, guider=guider,
                                       sampler=algorithm, sigmas=sigmas, latent_image=latent)[0]
            return self._h3_decode(samples, values["vae"]).detach().cpu()
        positive, negative, latent = self._encoder_call(values, prompt, image1=source, qwen_settings={"target_size": target})
        self._validate_conditioning_for_model(values, positive, negative, "Background generation")
        if self._is_qi2_pipe(values):
            model, turbo = self._qi2_prepare_model(model, pipe, values)
            samples = self._qi2_sample(model, positive, negative, latent, sampler, turbo=turbo)
            return self._qi2_decode(samples, values["vae"]).detach().cpu()
        log_stage("sampling", **sampler)
        samples = _call_comfy_node("KSampler", model=model, positive=positive, negative=negative,
                                   latent_image=latent, _vnccs_node_id=unique_id, **sampler)[0]
        return _call_comfy_node("VAEDecodeTiled", samples=samples, vae=values["vae"],
                                _vnccs_node_id=unique_id, **self._vae_decode_settings(settings["vae_decode"]))[0].detach().cpu()

    @logged_operation("BackgroundGenerator", "generate")
    @serialized_generator
    def process(self, pipe, background, prompt, widget_data="{}", unique_id=None):
        from . import background_creator as backgrounds
        payload, settings = self._widget_data(widget_data), self._settings(widget_data)
        unique_id = self._unwrap_scalar(unique_id)
        self._progress_background = None
        self._begin_progress(payload, unique_id)
        workspace_job = None
        try:
            pipe, background = self._unwrap_scalar(pipe), self._unwrap_scalar(background)
            if not torch.is_tensor(background) or background.ndim != 4 or background.shape[0] != 1:
                raise ValueError("Background Generator requires one source IMAGE, not an image batch")
            (background_id, image_id), cards = self._background_tasks(prompt, payload)
            self._progress_background = background_id
            with backgrounds._JOBS_LOCK:
                backgrounds.ensure_idle(background_id)
                workspace_job = backgrounds._new_job("background_generator")
                workspace_job.update(background_id=background_id, action="background", status="running", node_id=str(unique_id))
                backgrounds._JOBS[workspace_job["job_id"]] = workspace_job
            document = backgrounds.load_background(background_id)
            if document.get("_recovery") or document.get("archived"):
                raise ValueError("The selected background is read-only; its data is retained")
            if not self._regenerate_from(payload):
                # Creator may have replaced the source after workflow serialization.
                image_id = document["selected_image_id"]
            payload = {**payload, "background_source_image_id": image_id}
            source_signature = backgrounds.background_storage.fingerprint(backgrounds.image_path(background_id, image_id))
            if getattr(background, "_vnccs_source_signature", source_signature) != source_signature:
                raise ValueError("The source changed after Background Creator ran. Run the workflow again.")
            values = self._extract_pipe(pipe)
            if not (values.get("model_kind") in {"qi2", "ideogram4.6"} or self._is_klein_pipe(values) or self._is_h3_pipe(values)):
                raise ValueError("Select a QI2, Ideogram 4.6, Klein9b or MiniMax H3 editing model in Control Center")
            if values.get("model_kind") == "ideogram4.6" and "target_size" not in payload.get("pose_generation", {}):
                settings["pose_generation"]["target_size"] = 3072
            if self._is_h3_pipe(values) and values.get("audio_vae") is None and "target_size" not in payload.get("pose_generation", {}):
                settings["pose_generation"]["target_size"] = h3_image.DEFAULT_TARGET_SIZE
            cache_dir = scoped_cache_dir(str(backgrounds._path(document["name"], "cache", "generator", _safe_cache_part(unique_id))), self._progress_scope)
            _remember_generator_context(unique_id, "VNCCS_BackgroundGenerator", cache_dir, pipe, self._progress_scope)
            order = ("source_upscaler", "background_generation", "upscaler")
            start, selected = self._regenerate_from(payload), self._regenerate_index(payload)
            snapshot = self.__dict__.pop("_regeneration_inputs", None)
            if start and (snapshot or _load_run_inputs(cache_dir, keys={"widget_payload"})).get("widget_payload", {}).get("background_source_signature") != source_signature:
                raise ValueError("The background source changed; run Background Generator normally before regenerating")
            payload["background_source_signature"] = source_signature
            self._should_regenerate_stage(order, start, order[0])
            if start or not cards:
                fields = ("id", "name", "time", "weather", "additional_details")
                current = backgrounds.normalize_editor(document["editor"])["variants"]
                if [[card[key] for key in fields] for card in current] != [[card[key] for key in fields] for card in cards]:
                    raise ValueError("Background variants changed. Run Background Generator normally before regenerating")
            if selected is not None and (selected > len(cards) or (start == "source_upscaler" and selected != 0)):
                raise ValueError("Selected background variant is unavailable")
            if start and selected == 0:
                start, selected = "source_upscaler", None
            if not start:
                _rotate_preview_cache(cache_dir)
                _save_run_inputs(cache_dir, background=background, prompt=prompt, widget_payload=payload)
            labels = ["Original", *(card["name"] for card in cards)]
            source = None if self._should_regenerate_stage(order, start, order[0]) else _load_cached_images(cache_dir, order[0])
            if source is None:
                if start and start != order[0]:
                    raise ValueError("Source cache is unavailable. Run Background Generator normally first")
                self._emit(unique_id, order[0], "running", message="Upscaling original background", current=0, total=1, labels=["Original"])
                source = self._run_source_upscaler(background, {**settings["upscaler"], "mode": "seedvr"}, values["seed"],
                                                   unique_id, cache_dir, stage=order[0])
                self._save_stage(cache_dir, order[0], source)
            else:
                log_event("stage_cache", message="Reusing the upscaled background.")
            self._emit(unique_id, order[0], "done", source, "Original background ready", 1, 1,
                       cache_dir=cache_dir, labels=["Original"], preview_aspect=self._image_aspect(source))
            results = {order[1]: [source], order[2]: [source]}
            for stage in order[1:]:
                self._emit(unique_id, stage, "running", source, "Preparing background variants", 1, len(labels),
                           cache_dir=cache_dir, replace_images=True, labels=labels, preview_aspect=self._image_aspect(source))
                regenerate = self._should_regenerate_stage(order, start, stage)
                for index, card in enumerate(cards, start=1):
                    cache_key = f"{stage}_{index:04d}"
                    rerun = regenerate and (selected is None or index == selected)
                    image = None if rerun else _load_cached_images(cache_dir, cache_key)
                    if image is None and not rerun:
                        raise ValueError("Variant cache is unavailable. Run Background Generator normally first")
                    if image is None:
                        self._emit(unique_id, stage, "running", message=f"Processing {card['name']}", current=index,
                                   total=len(labels), processing_index=index, labels=labels)
                        if stage == order[1]:
                            log_pipe_assets(pipe)
                            log_event("prompts", component="BackgroundGenerator", node_id=unique_id,
                                      context=f"Variant {index}/{len(cards)}: {card['name']}", model=values.get("model_kind"),
                                      variant_id=card["id"], positive=card["prompt"], negative="", truncate=False,
                                      display_text=f"Positive prompt:\n{card['prompt']}\n\nNegative prompt:\n")
                            image = self._background_variant(source, pipe, values, card["prompt"], settings, unique_id)
                        elif _upscaler_mode(settings["upscaler"]) == "off":
                            image = results[order[1]][index]
                        elif values.get("model_kind") == "ideogram4.6":
                            image = self._run_upscaler(
                                results[order[1]][index], "", settings["upscaler"], values["seed"],
                                stage=stage, bg_remove_settings={"preset": "Native"},
                            )
                        else:
                            image = self._run_source_upscaler(results[order[1]][index], settings["upscaler"], values["seed"],
                                                              stage=stage)
                        _save_cached_images(cache_dir, cache_key, image)
                    else:
                        log_event("stage_cache", message=f"Reusing cached {stage.replace('_', ' ')} for {card['name']}.")
                    results[stage].append(image)
                    self._emit(unique_id, stage, "running", image, f"{card['name']} ready", index + 1, len(labels),
                               cache_dir=cache_dir, preview_start=index, replace_images=True, labels=labels)
                self._emit(unique_id, stage, "done", message="Background variants ready", current=len(labels), total=len(labels), labels=labels)
            final = results[order[2]]
            paths = backgrounds.publish_background_set(background_id, image_id, cards, final,
                {"upscaler": settings["upscaler"], "generation": settings["pose_generation"],
                 "sampler": self._sampler_settings(values, settings["pose_sampler"]),
                 "model": values.get("model_entry") or {"kind": values["model_kind"]}}, None,
                regenerate_indices=None if not start else ([selected] if selected is not None else list(range(0 if start == order[0] else 1, len(final)))),
                expected_source_signature=source_signature,
                image_from_item=lambda image: self._tensor_item_to_pil(image[0]))
            for index, (image, path) in enumerate(zip(final, paths)):
                self._emit(unique_id, order[2], "done", image, "Background set saved", len(labels), len(labels),
                           cache_dir=cache_dir, preview_start=index, replace_images=True, labels=labels, preview_paths=[str(path)])
            return (final, source, results[order[1]])
        except Exception as exc:
            _forget_generator_context(unique_id, self._progress_scope)
            self._emit(unique_id, "error", "error", message=str(exc))
            raise
        finally:
            if workspace_job is not None:
                with backgrounds._JOBS_LOCK:
                    backgrounds._JOBS.pop(workspace_job["job_id"], None)


class VNCCS_CharacterCloneGenerator(VNCCS_CharacterGenerator):
    OUTPUT_NODE = True
    INPUT_IS_LIST = True

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = (
        "original_sprites",
        "faces",
        "naked_sprites",
        "original_pose_generation",
        "original_upscaled",
        "remove_clothes",
        "naked_pose_generation",
    )
    FUNCTION = "process"
    CATEGORY = "VNCCS"
    DESCRIPTION = "Clone generator that creates original-clothes and cleaned-clothes sprite sets."

    def _clone_settings(self, widget_data, pipe=None):
        settings = self._settings(widget_data, pipe)
        common_size = settings.get("common", {}).get("target_size") or settings["pose_generation"].get("target_size", 1024)
        settings["pose_generation"]["target_size"] = common_size
        settings["remove_clothes"]["target_size"] = common_size
        return settings

    def _run_sprite_branch(self, poses, character, pipe, prompt, background, settings, unique_id, cache_dir, stage_prefix, pose_lora_info, regenerate_from="", regenerate_index=None):
        pose_stage = f"{stage_prefix}_pose_generation"
        up_stage = f"{stage_prefix}_upscaler"
        bg_stage = f"{stage_prefix}_bg_remove"
        order = (
            "original_pose_generation",
            "original_upscaler",
            "original_bg_remove",
            "remove_clothes",
            "naked_pose_generation",
            "naked_upscaler",
            "naked_bg_remove",
        )

        published_each = False
        if not self._should_regenerate_stage(order, regenerate_from, pose_stage):
            pose_images = self._load_cached_stage(cache_dir, pose_stage, unique_id, f"Using cached {pose_stage}")
        else:
            pose_images = None
        if pose_images is None:
            pose_input = self._slice_batch_item(poses, regenerate_index) if regenerate_index is not None else poses
            self._emit(
                unique_id,
                pose_stage,
                "running",
                message="Preparing pose generation",
                current=0,
                total=len(self._image_list(pose_input)),
                cache_dir=cache_dir,
                lora_info=pose_lora_info,
                preview_aspect=self._image_aspect(pose_input),
            )
            pose_images = self._run_pose_generation(
                pose_input,
                character,
                pipe,
                self._slice_pose_prompt(prompt, regenerate_index),
                settings["pose_generation"],
                lora_info=pose_lora_info,
                background=background,
                sampler_settings=settings["pose_sampler"],
                vae_decode_settings=settings["vae_decode"],
                bg_remove_settings=settings["bg_remove"],
                unique_id=unique_id,
                stage=pose_stage,
                publish_each=regenerate_index is None,
                preview_cache_dir=cache_dir,
            )
            published_each = regenerate_index is None
            if regenerate_index is not None:
                pose_images = self._replace_batch_item(_load_cached_images(cache_dir, pose_stage), regenerate_index, pose_images)
            self._save_stage(cache_dir, pose_stage, pose_images)
        pose_total = pose_images.shape[0] if torch.is_tensor(pose_images) and pose_images.ndim == 4 else 0
        # Incremental pose events already published the complete batch. Re-emitting the
        # same files here changes their cache-busting URLs and cancels the in-flight
        # scan reveal on the last card, replacing it with the generic image fade.
        self._emit(
            unique_id,
            pose_stage,
            "done",
            None if published_each else pose_images,
            f"Generated {pose_total} pose images",
            pose_total,
            pose_total,
            cache_dir=cache_dir,
            lora_info=pose_lora_info,
        )

        if not self._should_regenerate_stage(order, regenerate_from, up_stage):
            upscaled = self._load_cached_stage(cache_dir, up_stage, unique_id, f"Using saved {up_stage} images", expected_count=pose_total)
        else:
            upscaled = None
        if upscaled is None:
            upscaler_input = self._slice_batch_item(pose_images, regenerate_index) if regenerate_index is not None else pose_images
            up_total = 1 if regenerate_index is not None else pose_total
            self._emit(unique_id, up_stage, "running", None, f"Preparing upscaler for {up_total} images", 0, up_total, cache_dir=cache_dir)
            upscaled = self._run_upscaler(
                upscaler_input,
                background,
                settings["upscaler"],
                self._extract_pipe(pipe)["seed"],
                unique_id=unique_id,
                cache_dir=cache_dir,
                stage=up_stage,
                bg_remove_settings=settings["bg_remove"],
            )
            if regenerate_index is not None:
                upscaled = self._replace_batch_item(_load_upscaled_images(cache_dir, up_stage, pose_total), regenerate_index, upscaled)
            self._save_upscaled_stage(cache_dir, up_stage, upscaled, unique_id)

        bg_total = upscaled.shape[0] if torch.is_tensor(upscaled) and upscaled.ndim == 4 else 0
        bg_disabled = self._bg_remove_disabled(settings["bg_remove"])
        if not self._should_regenerate_stage(order, regenerate_from, bg_stage):
            final_images = (
                _load_cached_images(cache_dir, bg_stage) if bg_disabled
                else self._load_cached_stage(cache_dir, bg_stage, unique_id, f"Using cached {bg_stage}")
            )
        else:
            final_images = None
        if final_images is None:
            bg_input = self._slice_batch_item(upscaled, regenerate_index) if regenerate_index is not None else upscaled
            bg_run_total = 1 if regenerate_index is not None else bg_total
            bg_action = "Chroma key skipped; saving output for" if bg_disabled else "Removing background for"
            self._emit(unique_id, bg_stage, "running", None if bg_disabled else bg_input, f"{bg_action} {bg_run_total} images", 0, bg_run_total, cache_dir=cache_dir)
            final_images = self._run_bg_remove(
                bg_input,
                settings["bg_remove"],
                background=background,
                unique_id=unique_id,
                cache_dir=cache_dir,
                stage=bg_stage,
                normalized=bg_disabled,
            )
            if regenerate_index is not None:
                final_images = self._replace_batch_item(_load_cached_images(cache_dir, bg_stage), regenerate_index, final_images)
            self._save_stage(cache_dir, bg_stage, final_images, normalized=bg_disabled)
            bg_done = "Chroma key skipped for" if bg_disabled else "Background removed from"
            if not bg_disabled:
                self._emit(unique_id, bg_stage, "done", final_images, f"{bg_done} {bg_total} images", bg_total, bg_total, cache_dir=cache_dir)
        return final_images, pose_images, upscaled

    @logged_operation("CloneGenerator", "generate")
    @serialized_generator
    def process(self, poses, character, pipe, prompt, background="Green", widget_data="{}", sheets_path="", unique_id=None):
        settings = self._clone_settings(widget_data, pipe)
        widget_payload = self._widget_data(widget_data)
        unique_id = self._unwrap_scalar(unique_id)
        self._begin_progress(widget_payload, unique_id)
        try:
            regenerate_from = self._regenerate_from(widget_payload)
            regenerate_index = self._regenerate_index(widget_payload)
            character_name = widget_payload.get("character_name", "")
            nsfw_value = widget_payload.get("nsfw_enabled", True)
            if isinstance(nsfw_value, str):
                nsfw_enabled = nsfw_value.strip().lower() in ("true", "1", "yes", "on")
            else:
                nsfw_enabled = bool(nsfw_value)
            character = self._unwrap_scalar(character)
            pipe = self._unwrap_scalar(pipe)
            background = self._unwrap_scalar(background)
            sheets_path = self._unwrap_scalar(sheets_path)
            cache_dir = _character_cache_dir_from_sheets_path(sheets_path, widget_payload.get("character_name", ""), unique_id, self._progress_scope)
            _remember_generator_context(unique_id, "VNCCS_CharacterCloneGenerator", cache_dir, pipe, self._progress_scope)
            poses, character, prompt, background, sheets_path, native_references = self._prepare_sprite_inputs(
                pipe, cache_dir, widget_payload, regenerate_from, poses, character, prompt, background, sheets_path)
            pose_lora_info = self._find_pose_lora(pipe)

            bg_disabled = self._bg_remove_disabled(settings["bg_remove"])
            original_final, original_pose, original_upscaled = self._run_sprite_branch(
                poses,
                character,
                pipe,
                prompt,
                background,
                settings,
                unique_id,
                cache_dir,
                "original",
                pose_lora_info,
                regenerate_from=regenerate_from,
                regenerate_index=regenerate_index,
            )
            if not nsfw_enabled:
                original_saved = self._save_final_sprites(original_final, sheets_path, character_name, "Original", version_existing=not regenerate_from, normalized=bg_disabled)
                if original_saved or bg_disabled:
                    self._emit(unique_id, "original_bg_remove", "done", original_final, f"Saved {len(original_saved)} original sprites", cache_dir=cache_dir, preview_paths=original_saved if bg_disabled else None)
                return original_final, original_final, original_final, original_pose, original_upscaled, character, original_pose

            clothes_lora_info = self._find_clothes_lora(pipe)
            remove_total = 1
            order = (
                "original_pose_generation",
                "original_upscaler",
                "original_bg_remove",
                "remove_clothes",
                "naked_pose_generation",
                "naked_upscaler",
                "naked_bg_remove",
            )
            if not self._should_regenerate_stage(order, regenerate_from, "remove_clothes"):
                naked_character = self._load_cached_stage(cache_dir, "remove_clothes", unique_id, "Using cached cleaned source character")
            else:
                naked_character = None
            if naked_character is None:
                self._emit(
                    unique_id,
                    "remove_clothes",
                    "running",
                    character,
                    "Removing clothes from source character",
                    0,
                    remove_total,
                    cache_dir=cache_dir,
                    lora_info=clothes_lora_info,
                )
                naked_character = self._run_remove_clothes(
                    character,
                    pipe,
                    settings["remove_clothes"],
                    lora_info=clothes_lora_info,
                    sampler_settings=settings["remove_clothes_sampler"],
                    vae_decode_settings=settings["vae_decode"],
                    unique_id=unique_id,
                )
                naked_character = self._apply_snapback(
                    naked_character, character, settings["snapback"], "White" if native_references else "Green",
                )
                self._save_stage(cache_dir, "remove_clothes", naked_character)
                self._emit(
                    unique_id,
                    "remove_clothes",
                    "done",
                    naked_character,
                    "Source character cleaned",
                    remove_total,
                    remove_total,
                    cache_dir=cache_dir,
                    lora_info=clothes_lora_info,
                )

            naked_final, naked_pose, _naked_upscaled = self._run_sprite_branch(
                poses,
                naked_character,
                pipe,
                prompt,
                background,
                settings,
                unique_id,
                cache_dir,
                "naked",
                pose_lora_info,
                regenerate_from=regenerate_from,
                regenerate_index=regenerate_index,
            )
            with image_publication(_character_root_from_sheets_path(sheets_path, character_name)) as publication:
                original_saved = self._save_final_sprites(original_final, sheets_path, character_name, "Original", version_existing=not regenerate_from, normalized=bg_disabled, publication=publication)
                naked_saved = self._save_final_sprites(naked_final, sheets_path, character_name, "Naked", version_existing=not regenerate_from, normalized=bg_disabled, publication=publication)
            if original_saved or bg_disabled:
                self._emit(unique_id, "original_bg_remove", "done", original_final, f"Saved {len(original_saved)} original sprites", cache_dir=cache_dir, preview_paths=original_saved if bg_disabled else None)
            if naked_saved or bg_disabled:
                self._emit(unique_id, "naked_bg_remove", "done", naked_final, f"Saved {len(naked_saved)} naked sprites", cache_dir=cache_dir, preview_paths=naked_saved if bg_disabled else None)

            return original_final, original_final, naked_final, original_pose, original_upscaled, naked_character, naked_pose
        except Exception as exc:
            _forget_generator_context(unique_id, getattr(self, "_progress_scope", None))
            self._emit(unique_id, "error", "error", message=str(exc))
            raise


class VNCCS_ClothesGenerator(VNCCS_CharacterGenerator):
    OUTPUT_NODE = True
    INPUT_IS_LIST = True

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("sprites", "faces", "source_upscaled", "pose_generation", "upscaled")
    FUNCTION = "process"
    CATEGORY = "VNCCS"
    DESCRIPTION = "Clothes sprite generator with source upscale followed by pose generation, upscale, and BG remove."

    @logged_operation("ClothesGenerator", "generate")
    @serialized_generator
    def process(self, poses, character, pipe, prompt, background="Green", widget_data="{}", sheets_path="", unique_id=None):
        settings = self._settings(widget_data, pipe)
        widget_payload = self._widget_data(widget_data)
        unique_id = self._unwrap_scalar(unique_id)
        self._begin_progress(widget_payload, unique_id)
        try:
            regenerate_from = self._regenerate_from(widget_payload)
            regenerate_index = self._regenerate_index(widget_payload)
            character_name = widget_payload.get("character_name", "")
            character = self._unwrap_scalar(character)
            pipe = self._unwrap_scalar(pipe)
            background = self._unwrap_scalar(background)
            sheets_path = self._unwrap_scalar(sheets_path)
            costume_name = _costume_name_from_sheets_path(
                sheets_path,
                widget_payload.get("costume") or widget_payload.get("costume_name") or "Naked",
            )
            if costume_name.casefold() in {"naked", "original"}:
                raise ValueError("Clothes Generator requires an editable costume. Select a costume in Clothes Designer before generating.")
            character_root = _character_root_from_sheets_path(sheets_path, character_name)
            require_existing_costume(os.path.basename(character_root or ""), costume_name)
            cache_dir = _character_cache_dir_from_sheets_path(sheets_path, widget_payload.get("character_name", ""), unique_id, self._progress_scope)
            _remember_generator_context(unique_id, "VNCCS_ClothesGenerator", cache_dir, pipe, self._progress_scope)
            poses, character, prompt, background, sheets_path, native_references = self._prepare_sprite_inputs(
                pipe, cache_dir, widget_payload, regenerate_from, poses, character, prompt, background, sheets_path)
            pose_lora_info = self._find_pose_lora(pipe)
            order = ("source_upscaler", "pose_generation", "upscaler", "bg_remove")

            source_total = len(self._image_list(character)) or 1
            pose_input = self._slice_batch_item(poses, regenerate_index) if regenerate_index is not None else poses
            pose_total = len(self._image_list(pose_input))
            if not self._should_regenerate_stage(order, regenerate_from, "source_upscaler"):
                source_upscaled = self._load_cached_stage(cache_dir, "source_upscaler", unique_id, "Using saved source upscaler image", expected_count=source_total)
            else:
                source_upscaled = None
            if source_upscaled is None:
                self._emit(
                    unique_id,
                    "source_upscaler",
                    "running",
                    None,
                    f"Preparing source upscaler for {source_total} image",
                    0,
                    source_total,
                    cache_dir=cache_dir,
                )
            if regenerate_index is None:
                self._emit(
                    unique_id,
                    "pose_generation",
                    "waiting",
                    message="Waiting for clothes generation",
                    current=0,
                    total=pose_total,
                    cache_dir=cache_dir,
                    preview_aspect=self._image_aspect(pose_input),
                )
            if source_upscaled is None:
                values = self._extract_pipe(pipe)
                rgba = values.get("model_kind") == "ideogram4.6" and character.shape[-1] == 4
                source_upscaled = self._run_source_upscaler(
                    character[..., :3] if rgba else character,
                    settings["upscaler"],
                    values["seed"],
                    unique_id=unique_id,
                    cache_dir=cache_dir,
                    stage="source_upscaler",
                )
                if rgba:
                    source_upscaled = self._restore_native_alpha(character, source_upscaled)
                self._save_upscaled_stage(cache_dir, "source_upscaler", source_upscaled, unique_id)

            if not self._should_regenerate_stage(order, regenerate_from, "pose_generation"):
                pose_images = self._load_cached_stage(cache_dir, "pose_generation", unique_id, "Using cached pose generation")
            else:
                pose_images = None
            if pose_images is None:
                self._emit(
                    unique_id,
                    "pose_generation",
                    "running",
                    message="Preparing pose generation",
                    current=0,
                    total=pose_total,
                    cache_dir=cache_dir,
                    lora_info=pose_lora_info,
                    preview_aspect=self._image_aspect(pose_input),
                )
                pose_images = self._run_pose_generation(
                    pose_input,
                    character if native_references else source_upscaled,
                    pipe,
                    self._slice_pose_prompt(prompt, regenerate_index),
                    settings["pose_generation"],
                    lora_info=pose_lora_info,
                    background=background,
                    sampler_settings=settings["pose_sampler"],
                    vae_decode_settings=settings["vae_decode"],
                    bg_remove_settings=settings["bg_remove"],
                    unique_id=unique_id,
                    publish_each=regenerate_index is None,
                    preview_cache_dir=cache_dir,
                    align_image1=True,
                    snapback_settings=settings["snapback"],
                )
                if regenerate_index is not None:
                    pose_images = self._apply_snapback(
                        pose_images, pose_input, settings["snapback"], "White" if native_references else background,
                    )
                    pose_images = self._replace_batch_item(_load_cached_images(cache_dir, "pose_generation"), regenerate_index, pose_images)
                self._save_stage(cache_dir, "pose_generation", pose_images)
            pose_total = pose_images.shape[0] if torch.is_tensor(pose_images) and pose_images.ndim == 4 else 0
            self._emit(unique_id, "pose_generation", "done", pose_images, f"Generated {pose_total} clothed pose images", pose_total, pose_total, cache_dir=cache_dir, lora_info=pose_lora_info)

            if not self._should_regenerate_stage(order, regenerate_from, "upscaler"):
                upscaled = self._load_cached_stage(cache_dir, "upscaler", unique_id, "Using saved upscaler images", expected_count=pose_total)
            else:
                upscaled = None
            if upscaled is None:
                upscaler_input = self._slice_batch_item(pose_images, regenerate_index) if regenerate_index is not None else pose_images
                up_total = 1 if regenerate_index is not None else pose_total
                self._emit(unique_id, "upscaler", "running", None, f"Preparing upscaler for {up_total} images", 0, up_total, cache_dir=cache_dir)
                upscaled = self._run_upscaler(
                    upscaler_input,
                    background,
                    settings["upscaler"],
                    self._extract_pipe(pipe)["seed"],
                    unique_id=unique_id,
                    cache_dir=cache_dir,
                    bg_remove_settings=settings["bg_remove"],
                )
                if regenerate_index is not None:
                    upscaled = self._replace_batch_item(_load_upscaled_images(cache_dir, "upscaler", pose_total), regenerate_index, upscaled)
                self._save_upscaled_stage(cache_dir, "upscaler", upscaled, unique_id)

            bg_total = upscaled.shape[0] if torch.is_tensor(upscaled) and upscaled.ndim == 4 else 0
            bg_input = self._slice_batch_item(upscaled, regenerate_index) if regenerate_index is not None else upscaled
            bg_run_total = 1 if regenerate_index is not None else bg_total
            bg_disabled = self._bg_remove_disabled(settings["bg_remove"])
            bg_action = "Chroma key skipped; saving output for" if bg_disabled else "Removing background for"
            self._emit(unique_id, "bg_remove", "running", None if bg_disabled else bg_input, f"{bg_action} {bg_run_total} images", 0, bg_run_total, cache_dir=cache_dir)
            final_images = self._run_bg_remove(
                bg_input,
                settings["bg_remove"],
                background=background,
                unique_id=unique_id,
                cache_dir=cache_dir,
                stage="bg_remove",
                normalized=bg_disabled,
            )
            if regenerate_index is not None:
                final_images = self._replace_batch_item(_load_cached_images(cache_dir, "bg_remove"), regenerate_index, final_images)
            self._save_stage(cache_dir, "bg_remove", final_images, normalized=bg_disabled)
            saved_paths = self._save_final_sprites(final_images, sheets_path, character_name, costume_name, version_existing=not regenerate_from, normalized=bg_disabled)
            saved_suffix = f"; saved {len(saved_paths)} sprites to {costume_name}" if saved_paths else ""
            bg_done = "Chroma key skipped for" if bg_disabled else "Background removed from"
            self._emit(unique_id, "bg_remove", "done", final_images, f"{bg_done} {bg_total} images{saved_suffix}", bg_total, bg_total, cache_dir=cache_dir, preview_paths=saved_paths if bg_disabled else None)
            return final_images, final_images, source_upscaled, pose_images, upscaled
        except Exception as exc:
            _forget_generator_context(unique_id, getattr(self, "_progress_scope", None))
            self._emit(unique_id, "error", "error", message=str(exc))
            raise


def _face_detector_name(name):
    if name.replace("\\", "/") != _DEFAULT_FACE_DETECTOR:
        return name
    return ensure_runtime_model(
        "ultralytics", _DEFAULT_FACE_DETECTOR, repo_id="Bingsu/adetailer", filename="face_yolov8m.pt",
        revision="53cc19de382014514d9d4038601d261a7faa9b7b",
        sha256="717923c19b3f4bbf5250b728f1fa6b2cb72a33aed1d236ea9caf0e21ad943e5f",
    )


class VNCCS_EmotionsGenerator(VNCCS_CharacterGenerator):
    OUTPUT_NODE = True
    INPUT_IS_LIST = True
    DETAILER_MATTE_EXPAND_RADIUS = 8
    DETAILER_MATTE_FEATHER_RADIUS = 4
    DETAILER_CHROMA_CONTEXT = 16

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "pipe": ("VNCCS_PIPE",),
                "emotion_data": ("STRING", {"default": "", "forceInput": True}),
                "widget_data": ("STRING", {"default": json.dumps(DEFAULT_WIDGET_DATA), "multiline": True}),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("sprites", "faces")
    OUTPUT_IS_LIST = (True, True)
    FUNCTION = "process"
    CATEGORY = "VNCCS"
    DESCRIPTION = "Emotion sprite generator that replaces the Step 3 emotion workflow."

    def _as_list(self, value):
        if isinstance(value, tuple):
            value = value[0]
        if isinstance(value, list):
            return value
        return [value]

    def _emotion_output_connections(self, prompt, extra_pnginfo, unique_id):
        """Return connected state for sprites/faces without retaining unused outputs."""
        node_id = str(unique_id or "").strip()
        connected = [False, False]
        known = False

        workflow = extra_pnginfo.get("workflow") if isinstance(extra_pnginfo, dict) else None
        if isinstance(workflow, dict):
            for node in workflow.get("nodes") or []:
                if not isinstance(node, dict) or str(node.get("id")) != node_id:
                    continue
                known = True
                outputs = node.get("outputs") or []
                for output_index in range(min(2, len(outputs))):
                    output = outputs[output_index]
                    if isinstance(output, dict) and output.get("links"):
                        connected[output_index] = True
                break

        if isinstance(prompt, dict):
            known = True

            def inspect_link(value):
                if isinstance(value, dict):
                    for nested in value.values():
                        inspect_link(nested)
                    return
                if not isinstance(value, (list, tuple)):
                    return
                if len(value) == 2 and str(value[0]) == node_id:
                    try:
                        output_index = int(value[1])
                    except (TypeError, ValueError):
                        output_index = -1
                    if output_index in (0, 1):
                        connected[output_index] = True
                        return
                for nested in value:
                    inspect_link(nested)

            for node in prompt.values():
                if isinstance(node, dict):
                    inspect_link(node.get("inputs") or {})

        return connected, known

    def _load_source_sprite_from_path(self, path, character_name=""):
        path = _safe_existing_character_image_path(path, character_name)
        if not path or not os.path.exists(path):
            return None, None
        try:
            from .emotion_generator_v2 import _load_sprite_tensor
            return _load_sprite_tensor(path)
        except Exception as exc:
            log_event('warning', component='Generator', level='warning', message=f"Failed to load source sprite '{path}': {exc}", error=str(exc))
            return None, None

    def _source_sprite_hw(self, path, character_name=""):
        path = _safe_existing_character_image_path(path, character_name)
        if not path or not os.path.exists(path):
            return None
        try:
            with Image.open(path) as opened:
                image = ImageOps.exif_transpose(opened)
                width, height = image.size
            return int(height), int(width)
        except Exception as exc:
            log_event('warning', component='Generator', level='warning', message=f"Failed to inspect source sprite '{path}': {exc}", error=str(exc))
            return None

    def _prepare_emotion_source(self, image, mask, target_hw):
        image = self._safe_image_batch(image, stage="emotion source")
        if not torch.is_tensor(image) or image.ndim != 4:
            return None, None
        current_hw = (int(image.shape[1]), int(image.shape[2]))
        if target_hw and current_hw != tuple(target_hw):
            if mask is None:
                raise RuntimeError(
                    "Emotion source sprites have different canvas sizes and a source has no alpha mask. "
                    "Regenerate the source sprites with a uniform transparent canvas."
                )
            image = self._pad_tensor_image(image, target_hw)
            mask = self._pad_tensor_mask(mask, target_hw)
            if image is None or mask is None:
                raise RuntimeError("Failed to pad an emotion source sprite to the shared canvas.")
        else:
            mask = resize_mask_batch(mask, current_hw)
        return image, mask

    def _emotion_batch_plan(self, task_count, target_hw, emotion_settings):
        gib = 1024 ** 3
        pixels = max(1, int((target_hw or (1024, 1024))[0]) * int((target_hw or (1024, 1024))[1]))
        requested = 0
        try:
            requested = max(0, int(emotion_settings.get("task_batch_size", 0) or 0))
        except Exception:
            requested = 0

        gpu_limit = 1
        free_vram = total_vram = 0
        if torch.cuda.is_available():
            try:
                free_vram, total_vram = torch.cuda.mem_get_info()
                reserve = max(3 * gib, int(total_vram * 0.25))
                per_task = max(4 * gib, pixels * 4 * 24)
                capacity_limit = max(1, int(max(0, free_vram - reserve) // per_task))
                vram_gib = max(1, int(round(total_vram / gib)))
                tier_limit = max(1, vram_gib // 8)
                gpu_limit = max(1, min(capacity_limit, tier_limit, 4))
            except Exception:
                gpu_limit = 1

        ram_limit = 4
        available_ram = 0
        try:
            import psutil
            available_ram = int(psutil.virtual_memory().available)
            reserve_ram = min(8 * gib, max(4 * gib, int(available_ram * 0.30)))
            per_task_ram = max(1 * gib, pixels * 4 * 16)
            ram_limit = max(1, int(max(0, available_ram - reserve_ram) // per_task_ram))
        except Exception:
            ram_limit = 1

        safe_limit = max(1, min(gpu_limit, ram_limit, 4, max(1, int(task_count))))
        batch_size = min(requested, safe_limit) if requested > 0 else safe_limit
        return {
            "batch_size": max(1, batch_size),
            "requested": requested,
            "gpu_limit": gpu_limit,
            "ram_limit": ram_limit,
            "free_vram_gib": free_vram / gib if free_vram else 0.0,
            "total_vram_gib": total_vram / gib if total_vram else 0.0,
            "available_ram_gib": available_ram / gib if available_ram else 0.0,
        }

    def _emotion_preview_tensor(self, image):
        batch = self._list_to_batch(image)
        if not torch.is_tensor(batch) or batch.ndim != 4:
            return None
        return batch.detach().cpu()

    def _emotion_cache_item_key(self, stage, item_index):
        return f"{stage}__item_{int(item_index) + 1:04d}"

    def _load_emotion_cache_item(self, cache_dir, stage, item_index, target_hw=None, mask=False):
        cached = _load_cached_images(cache_dir, self._emotion_cache_item_key(stage, item_index))
        if cached is None:
            return None
        cached = cached.float()
        return resize_mask_batch(cached, target_hw) if mask else self._safe_image_batch(
            cached,
            target_hw=target_hw,
            stage=f"{stage} cached item",
        )

    def _save_emotion_cache_item(self, cache_dir, stage, item_index, image, mask=False):
        if torch.is_tensor(image):
            _save_cached_images(
                cache_dir,
                self._emotion_cache_item_key(stage, item_index),
                image.unsqueeze(-1) if mask and image.ndim == 3 else image,
            )

    def _prune_emotion_cache(self, cache_dir, group_sizes):
        cache_dir = _safe_cache_dir(cache_dir)
        if not cache_dir:
            return
        try:
            directory = safe_join_under(cache_dir, "_stage_cache")
            with os.scandir(directory) as entries:
                for entry in entries:
                    match = re.fullmatch(r"(emotion_[0-9]{4,})(?:_detailer_mask)?__item_([0-9]{4,})\.images", entry.name)
                    if (match and entry.is_dir(follow_symlinks=False)
                            and int(match[2]) > group_sizes.get(match[1], 0)):
                        shutil.rmtree(entry.path)
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as error:
            log_event("cleanup_warning", component="GeneratorCache", level="warning",
                      message="Emotion outputs saved; could not prune obsolete task cache", error=str(error))

    def _load_saved_emotion_output(self, meta, save_index, root_name="Sprites"):
        if not isinstance(meta, dict):
            return None
        prefix = meta.get("sprite_output_path", "")
        if root_name == "Faces":
            prefix = self._face_prefix_from_sprite_prefix(prefix, meta.get("character", ""))
        prefix = _safe_emotion_output_prefix(
            prefix,
            meta.get("character", ""),
            root_name=root_name,
        )
        if not prefix:
            return None
        path = os.path.join(
            os.path.dirname(prefix),
            f"{os.path.basename(prefix)}{int(save_index):04d}.png",
        )
        image, mask = self._load_source_sprite_from_path(path, meta.get("character", ""))
        if image is None:
            return None
        if mask is None:
            return image
        alpha = (1.0 - mask).unsqueeze(-1).to(device=image.device, dtype=image.dtype)
        return torch.cat([image[..., :3], alpha], dim=-1)

    def _release_emotion_batch(self):
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def _source_rgb_alpha(self, image, mask=None, target_hw=None):
        batch = self._safe_image_batch(image, target_hw=target_hw, stage="emotion RGBA source")
        if not torch.is_tensor(batch) or batch.ndim != 4:
            return batch, None

        rgb = batch[..., :3]
        alpha = None
        if mask is not None:
            inverse_alpha = resize_mask_batch(mask, (int(batch.shape[1]), int(batch.shape[2])))
            if torch.is_tensor(inverse_alpha) and inverse_alpha.ndim == 3:
                inverse_alpha = inverse_alpha.to(device=batch.device, dtype=batch.dtype)
                alpha = 1.0 - inverse_alpha
        elif batch.shape[-1] >= 4:
            alpha = batch[..., 3]
        return rgb.clamp(0.0, 1.0), alpha.clamp(0.0, 1.0) if alpha is not None else None

    def _emotion_chroma_background(self, background):
        normalized = str(background or "").strip().lower()
        if normalized in {"green", "blue", "red"}:
            return normalized
        # Transparent and neutral source sprites can use a synthetic screen.
        # A saturated screen is substantially more reliable than white/black.
        return "green"

    def _background_rgb(self, reference, background):
        colors = {
            "green": (0.0, 1.0, 0.0),
            "blue": (0.0, 0.0, 1.0),
            "red": (1.0, 0.0, 0.0),
        }
        color = colors[self._emotion_chroma_background(background)]
        return torch.tensor(color, device=reference.device, dtype=reference.dtype).view(1, 1, 1, 3)

    def _prepare_emotion_detailer_input(
        self,
        image,
        mask,
        background,
        preserve_transparency=False,
    ):
        rgb, alpha = self._source_rgb_alpha(image, mask)
        if alpha is None:
            return rgb
        if preserve_transparency:
            return torch.cat([rgb, alpha.unsqueeze(-1)], dim=-1).clamp(0.0, 1.0)
        screen = self._background_rgb(rgb, background)
        return (rgb * alpha.unsqueeze(-1) + screen * (1.0 - alpha.unsqueeze(-1))).clamp(0.0, 1.0)

    def _detailer_mask_from_result(self, detailed, source, result):
        target_hw = (int(result.shape[1]), int(result.shape[2]))
        detailer_mask = detailed[3] if isinstance(detailed, (tuple, list)) and len(detailed) > 3 else None
        detailer_mask = resize_mask_batch(detailer_mask, target_hw)
        if torch.is_tensor(detailer_mask) and detailer_mask.ndim == 3:
            return detailer_mask.to(device=result.device, dtype=result.dtype).clamp(0.0, 1.0)

        source_rgb = self._safe_image_batch(source, target_hw=target_hw, stage="emotion detailer source")
        if torch.is_tensor(source_rgb) and source_rgb.ndim == 4:
            delta = (result[..., :3] - source_rgb[..., :3].to(result)).abs().amax(dim=-1)
            return (delta > 1e-5).to(dtype=result.dtype)
        return torch.ones(
            (int(result.shape[0]), int(result.shape[1]), int(result.shape[2])),
            device=result.device,
            dtype=result.dtype,
        )

    def _expanded_detailer_region(self, detailer_mask, target_hw, expand_radius=None, feather_radius=None):
        mask = resize_mask_batch(detailer_mask, target_hw)
        if not torch.is_tensor(mask) or mask.ndim != 3:
            return None
        mask = mask.float().clamp(0.0, 1.0)

        expand = max(
            0,
            int(self.DETAILER_MATTE_EXPAND_RADIUS if expand_radius is None else expand_radius),
        )
        if expand:
            kernel = expand * 2 + 1
            mask = F.max_pool2d(mask.unsqueeze(1), kernel_size=kernel, stride=1, padding=expand)[:, 0]

        feather = max(
            0,
            int(self.DETAILER_MATTE_FEATHER_RADIUS if feather_radius is None else feather_radius),
        )
        if feather:
            kernel = feather * 2 + 1
            softened = F.avg_pool2d(mask.unsqueeze(1), kernel_size=kernel, stride=1, padding=feather)[:, 0]
            mask = torch.maximum(mask, softened)
        return mask.clamp(0.0, 1.0)

    def _merge_emotion_rgba(self, original_rgba, keyed_rgba, region):
        original = self._safe_image_batch(original_rgba, stage="emotion original RGBA")
        keyed = self._safe_image_batch(
            keyed_rgba,
            target_hw=(int(original.shape[1]), int(original.shape[2])),
            stage="emotion keyed region",
        )
        if original.shape[-1] < 4:
            original = torch.cat(
                [
                    original[..., :3],
                    torch.ones((*original.shape[:-1], 1), device=original.device, dtype=original.dtype),
                ],
                dim=-1,
            )
        if keyed.shape[-1] < 4:
            keyed = torch.cat(
                [
                    keyed[..., :3],
                    torch.ones((*keyed.shape[:-1], 1), device=keyed.device, dtype=keyed.dtype),
                ],
                dim=-1,
            )
        keyed = keyed.to(device=original.device, dtype=original.dtype)
        weight = resize_mask_batch(region, (int(original.shape[1]), int(original.shape[2])))
        weight = weight.to(device=original.device, dtype=original.dtype).clamp(0.0, 1.0).unsqueeze(-1)

        old_alpha = original[..., 3:4].clamp(0.0, 1.0)
        new_alpha = keyed[..., 3:4].clamp(0.0, 1.0)
        alpha = torch.lerp(old_alpha, new_alpha, weight).clamp(0.0, 1.0)
        premultiplied = torch.lerp(
            original[..., :3] * old_alpha,
            keyed[..., :3] * new_alpha,
            weight,
        )
        straight_rgb = torch.where(
            alpha > 1e-6,
            premultiplied / alpha.clamp_min(1e-6),
            torch.lerp(original[..., :3], keyed[..., :3], weight),
        ).clamp(0.0, 1.0)
        merged = torch.cat([straight_rgb, alpha], dim=-1)
        return torch.where(weight <= 1e-6, original, merged).clamp(0.0, 1.0)

    def _run_emotion_bg_remove(
        self,
        images,
        source_items,
        detailer_masks,
        settings,
        background="Green",
        unique_id=None,
        cache_dir=None,
        stage="bg_remove",
        emotion_settings=None,
        normalized=False,
        preview_indices=None,
    ):
        emotion_settings = emotion_settings if isinstance(emotion_settings, dict) else {}
        raw = images if normalized else self._safe_image_batch(images, stage=f"{stage} emotion raw")
        if self._bg_remove_disabled(settings):
            return raw

        target_hw = (int(raw.shape[1]), int(raw.shape[2]))
        regions = self._expanded_detailer_region(
            detailer_masks,
            target_hw,
            expand_radius=emotion_settings.get("matte_expand_radius", self.DETAILER_MATTE_EXPAND_RADIUS),
            feather_radius=emotion_settings.get("matte_feather_radius", self.DETAILER_MATTE_FEATHER_RADIUS),
        )
        if regions is None:
            return self._run_bg_remove(
                raw,
                settings,
                background=background,
                unique_id=unique_id,
                cache_dir=cache_dir,
                stage=stage,
                preview_indices=preview_indices,
            )

        base_results = []
        patch_entries = []
        interior_only = 0
        context = max(
            0,
            int(emotion_settings.get("chroma_context", self.DETAILER_CHROMA_CONTEXT)),
        )
        for index, frame in enumerate(raw):
            source_image, source_mask = source_items[index]
            source_rgb, source_alpha = self._source_rgb_alpha(
                source_image,
                source_mask,
                target_hw=target_hw,
            )
            source_rgb = source_rgb[:1].to(device=frame.device, dtype=frame.dtype)
            if source_alpha is None:
                source_alpha = torch.ones(
                    (1, target_hw[0], target_hw[1]),
                    device=frame.device,
                    dtype=frame.dtype,
                )
                region = torch.ones_like(source_alpha)
            else:
                source_alpha = source_alpha[:1].to(device=frame.device, dtype=frame.dtype)
                region = regions[index:index + 1].to(device=frame.device, dtype=frame.dtype)

            base_rgba = torch.cat([source_rgb, source_alpha.unsqueeze(-1)], dim=-1)
            base_results.append(base_rgba)
            points = torch.nonzero(region[0] > 1e-4, as_tuple=False)
            if points.numel() == 0:
                continue

            touches_alpha_edge = bool(
                torch.any((region > 1e-4) & (source_alpha < 0.999)).item()
            )
            if not touches_alpha_edge:
                replacement = torch.cat([frame[..., :3].unsqueeze(0), source_alpha.unsqueeze(-1)], dim=-1)
                base_results[index] = self._merge_emotion_rgba(base_rgba, replacement, region)
                interior_only += 1
                continue

            y0 = max(0, int(points[:, 0].min().item()) - context)
            y1 = min(target_hw[0], int(points[:, 0].max().item()) + 1 + context)
            x0 = max(0, int(points[:, 1].min().item()) - context)
            x1 = min(target_hw[1], int(points[:, 1].max().item()) + 1 + context)
            patch_entries.append({
                "index": index,
                "bounds": (y0, y1, x0, x1),
                "image": frame[y0:y1, x0:x1, :3].unsqueeze(0),
                "region": region[:, y0:y1, x0:x1],
            })

        if not patch_entries:
            if interior_only:
                self._log_stage(
                    unique_id,
                    stage,
                    f"Reused source alpha for {interior_only} interior-only detailer region(s); "
                    "chroma key was not needed",
                    current=interior_only,
                    total=interior_only,
                    cache_dir=cache_dir,
                )
            return torch.cat(base_results, dim=0)

        border = max(4, context)
        max_h = max(int(entry["image"].shape[1]) for entry in patch_entries)
        max_w = max(int(entry["image"].shape[2]) for entry in patch_entries)
        screen = self._background_rgb(raw, background)
        chroma_batch = []
        for entry in patch_entries:
            canvas = screen.expand(1, max_h + border * 2, max_w + border * 2, 3).clone()
            patch = entry["image"]
            patch_h, patch_w = int(patch.shape[1]), int(patch.shape[2])
            canvas[:, border:border + patch_h, border:border + patch_w, :] = patch
            chroma_batch.append(canvas)

        self._log_stage(
            unique_id,
            stage,
            f"Reusing source alpha outside FaceDetailer; chroma-keying "
            f"{len(patch_entries)} cropped boundary region(s)"
            + (f"; skipped chroma for {interior_only} interior-only region(s)" if interior_only else ""),
            current=0,
            total=len(patch_entries),
            cache_dir=cache_dir,
        )
        keyed_batch = self._run_bg_remove(
            torch.cat(chroma_batch, dim=0),
            settings,
            background=self._emotion_chroma_background(background),
            unique_id=unique_id,
            cache_dir=cache_dir,
            stage=stage,
            preview_indices=[preview_indices[entry["index"]] if preview_indices is not None else entry["index"] for entry in patch_entries],
        )
        keyed_batch = self._safe_image_batch(keyed_batch, stage=f"{stage} keyed detailer regions")

        for patch_index, entry in enumerate(patch_entries):
            index = entry["index"]
            y0, y1, x0, x1 = entry["bounds"]
            patch_h, patch_w = y1 - y0, x1 - x0
            keyed_patch = keyed_batch[
                patch_index:patch_index + 1,
                border:border + patch_h,
                border:border + patch_w,
                :,
            ]
            original_patch = base_results[index][:, y0:y1, x0:x1, :]
            merged_patch = self._merge_emotion_rgba(
                original_patch,
                keyed_patch,
                entry["region"],
            )
            updated = base_results[index].clone()
            updated[:, y0:y1, x0:x1, :] = merged_patch
            base_results[index] = updated

        return torch.cat(base_results, dim=0)

    def _parse_emotion_data(self, emotion_data):
        items = []
        for raw in self._as_list(emotion_data):
            if isinstance(raw, dict):
                items.append(raw)
                continue
            text = str(raw or "").strip()
            if not text:
                items.append({})
                continue
            try:
                parsed = json.loads(text)
                items.append(parsed if isinstance(parsed, dict) else {"emotion_prompt": text})
            except Exception:
                items.append({"emotion_prompt": text})
        return items

    def _emotion_background_color(self, widget_payload, data_items):
        for item in data_items or []:
            if not isinstance(item, dict):
                continue
            value = item.get("background_color")
            if value:
                return str(value)
            info = item.get("character_info")
            if isinstance(info, dict) and info.get("background_color"):
                return str(info.get("background_color"))

        if isinstance(widget_payload, dict):
            info = widget_payload.get("character_info")
            if isinstance(info, dict) and info.get("background_color"):
                return str(info.get("background_color"))
            character = str(widget_payload.get("character_name", "") or "").strip()
            if character:
                try:
                    info = load_character_info(character)
                    if isinstance(info, dict) and info.get("background_color"):
                        return str(info.get("background_color"))
                except Exception as exc:
                    log_event('warning', component='Generator', level='warning', message=f"Failed to load background_color for '{character}': {exc}", error=str(exc))

        return "Green"

    def _emotion_face_details(self, meta):
        if not isinstance(meta, dict):
            return ""
        face_details = str(meta.get("face_details", "") or "").strip()
        parts = [face_details] if face_details else []
        face = str(meta.get("costume_face", "") or "").strip()
        head = str(meta.get("costume_head", "") or "").strip()
        if face:
            parts.append(f"wear {face} on face")
        if head:
            parts.append(f"wear {head} on head")
        seen = set()
        unique = []
        for part in parts:
            key = part.lower()
            if key not in seen:
                seen.add(key)
                unique.append(part)
        return ", ".join(unique)

    def _detailer_positive_prompt(self, emotion_prompt, face_details):
        emotion = str(emotion_prompt or "").strip()
        details = str(face_details or "").strip()
        if not details:
            return emotion
        details_text = f"Character face details: {details}"
        if not emotion:
            return details_text
        if details.lower() in emotion.lower():
            return emotion
        return f"{emotion}\n\n{details_text}"

    def _face_prefix_from_sprite_prefix(self, sprite_prefix, character_name=""):
        prefix = _safe_emotion_output_prefix(sprite_prefix, character_name)
        if not prefix:
            return ""
        root = _safe_character_root(character_name)
        parts = os.path.relpath(prefix, os.path.join(root, "Sprites")).split(os.sep)
        basename = parts[-1]
        if basename.startswith("sprite_"):
            parts[-1] = "face_" + basename[len("sprite_"):]
        return safe_join_under(root, "Faces", *parts)

    def _pad_tensor_image(self, image, target_hw):
        image = self._list_to_batch(image)
        if not torch.is_tensor(image) or image.ndim != 4 or target_hw is None:
            return image
        target_h, target_w = int(target_hw[0]), int(target_hw[1])
        h, w = int(image.shape[1]), int(image.shape[2])
        if (h, w) == (target_h, target_w):
            return image
        if h > target_h or w > target_w:
            return None
        padded = torch.zeros((image.shape[0], target_h, target_w, image.shape[3]), dtype=image.dtype, device=image.device)
        y = target_h - h
        x = (target_w - w) // 2
        padded[:, y:y + h, x:x + w, :] = image
        return padded

    def _pad_tensor_mask(self, mask, target_hw):
        if mask is None or target_hw is None:
            return mask
        if not torch.is_tensor(mask):
            return mask
        item = mask
        if item.ndim == 2:
            item = item.unsqueeze(0)
        if item.ndim == 4 and item.shape[-1] == 1:
            item = item[..., 0]
        if item.ndim != 3:
            return mask
        target_h, target_w = int(target_hw[0]), int(target_hw[1])
        h, w = int(item.shape[-2]), int(item.shape[-1])
        if (h, w) == (target_h, target_w):
            return item
        if h > target_h or w > target_w:
            return None
        padded = torch.ones((item.shape[0], target_h, target_w), dtype=item.dtype, device=item.device)
        y = target_h - h
        x = (target_w - w) // 2
        padded[:, y:y + h, x:x + w] = item
        return padded

    def _emotion_pairs(self, widget_payload, emotions, total):
        pairs = widget_payload.get("emotion_pairs")
        if isinstance(pairs, list) and pairs:
            labels = []
            for index, pair in enumerate(pairs[:total], start=1):
                if isinstance(pair, dict):
                    costume = pair.get("costume") or "Costume"
                    emotion = pair.get("emotion") or f"Emotion {index}"
                    labels.append((f"emotion_{index:04d}", f"{costume} / {emotion}"))
            if labels:
                while len(labels) < total:
                    index = len(labels) + 1
                    labels.append((f"emotion_{index:04d}", f"Emotion {index}"))
                return labels
        labels = []
        for index, prompt in enumerate(emotions[:total], start=1):
            label = str(prompt or "").splitlines()[0].replace("Change emotion:", "").strip() or f"Emotion {index}"
            labels.append((f"emotion_{index:04d}", label[:64]))
        return labels

    def _publish_emotion(self, record, image, sprite_prefix, character_name, version_dirs):
        if not sprite_prefix:
            return  # Preview-only input.
        index = record["save_index"]
        face = record["face_crop"]
        with image_publication(_safe_character_root(character_name)) as publication:
            saved = self._save_rgba_image(image, None, sprite_prefix, index, character_name,
                                          version_dirs=version_dirs, publication=publication if face is not None else None)
            if not saved:
                raise ValueError("Cannot save the emotion sprite outside the selected character's sprite directory.")
            if face is not None:
                face_prefix = self._face_prefix_from_sprite_prefix(sprite_prefix, character_name)
                if not self._save_rgba_image(face, None, face_prefix, index, character_name, root_name="Faces",
                                             version_dirs=version_dirs, publication=publication):
                    raise ValueError("Cannot save the emotion face for the selected character.")

    def _save_rgba_image(self, image, mask, prefix, index, character_name="", root_name="Sprites", *,
                         version_dirs=None, publication=None):
        prefix = _safe_emotion_output_prefix(prefix, character_name, root_name=root_name)
        if not prefix:
            return ""
        directory = os.path.dirname(prefix)
        os.makedirs(directory, exist_ok=True)
        filename = f"{os.path.basename(prefix)}{index:04d}.png"
        path = os.path.join(directory, filename)

        rgb = image.detach().to(device="cpu", dtype=torch.float32, copy=True)
        if rgb.ndim == 4:
            rgb = rgb[0]
        rgb.clamp_(0.0, 1.0).mul_(255.0).round_()
        rgb_arr = rgb.to(dtype=torch.uint8).numpy()

        if mask is None and rgb_arr.shape[-1] >= 4:
            alpha = rgb_arr[..., 3]
        elif mask is None:
            alpha = np.full(rgb_arr.shape[:2], 255, dtype=np.uint8)
        else:
            m = mask.detach().to(device="cpu", dtype=torch.float32, copy=True)
            if m.ndim == 3:
                m = m[0]
            m.clamp_(0.0, 1.0).mul_(-255.0).add_(255.0).round_()
            alpha = m.to(dtype=torch.uint8).numpy()
            if alpha.shape != rgb_arr.shape[:2]:
                alpha = np.array(Image.fromarray(alpha).resize((rgb_arr.shape[1], rgb_arr.shape[0]), Image.Resampling.LANCZOS))

        with character_storage_lock(_safe_character_root(character_name)):
            previous = None
            if publication is not None:
                backup = os.path.join(directory, ".vnccs-rollback-" + uuid.uuid4().hex) if os.path.isfile(path) else None
                if backup:
                    _link_or_copy(path, backup)

                def finish(error_type, error, traceback):
                    if error_type is not None:
                        if backup:
                            os.replace(backup, path)
                        elif os.path.exists(path):
                            os.unlink(path)
                        if previous and os.path.isfile(previous):
                            os.unlink(previous)
                    # Replacing two hard links to the same inode can leave the backup in place.
                    if backup and os.path.exists(backup):
                        try:
                            os.unlink(backup)
                        except OSError as cleanup_error:
                            log_event("cleanup_warning", component="Storage", level="warning",
                                      path=backup, error=str(cleanup_error))

                publication.push(finish)
            with atomic_output_path(path) as temporary:
                Image.fromarray(np.dstack([rgb_arr[..., :3], alpha]), mode="RGBA").save(temporary, format="PNG")
                if version_dirs is not None and os.path.isfile(path):
                    version_dir = version_dirs.get(directory)
                    if version_dir is None:
                        version_dir = self._version_dir(directory)
                        os.makedirs(version_dir, exist_ok=True)
                        version_dirs[directory] = version_dir
                    destination = os.path.join(version_dir, filename)
                    if not os.path.exists(destination):
                        _link_or_copy(path, destination)
                        previous = destination
        return path

    def _run_emotion_generation_one(
        self,
        image,
        mask,
        pipe,
        emotion_prompt,
        face_details,
        negative_prompt,
        seed,
        face_denoise=0.55,
        bbox_crop_factor=3.0,
        bbox_threshold=0.5,
        bbox_dilation=10,
        sam_dilation=0,
        sam_threshold=0.93,
        sam_bbox_expansion=0,
        use_sam=False,
        detailer_settings=None,
        bg_remove_settings=None,
        snapback_settings=None,
    ):
        pipe_values = self._extract_pipe(pipe)
        configured = detailer_settings if isinstance(detailer_settings, dict) else {}
        if isinstance(detailer_settings, dict):
            face_denoise = configured.get("face_denoise", face_denoise)
        face_denoise = max(0.0, min(1.0, float(face_denoise)))
        bbox_crop_factor = max(1.0, float(configured.get("bbox_crop_factor", bbox_crop_factor)))
        bbox_threshold = max(0.0, min(1.0, float(configured.get("bbox_threshold", bbox_threshold))))
        bbox_dilation = max(0, int(configured.get("bbox_dilation", bbox_dilation)))
        sam_dilation = max(0, int(configured.get("sam_dilation", sam_dilation)))
        sam_threshold = max(0.0, min(1.0, float(configured.get("sam_threshold", sam_threshold))))
        sam_bbox_expansion = max(0, int(configured.get("sam_bbox_expansion", sam_bbox_expansion)))
        use_sam = _as_bool(configured.get("use_sam", use_sam), False)
        sampler = {
            "steps": pipe_values["steps"],
            "cfg": pipe_values["cfg"],
            "sampler_name": pipe_values["sampler"],
            "scheduler": pipe_values["scheduler"],
        }
        use_crop = pipe_values.get("model_kind") in {"qi2", "ideogram4.6"}
        if use_crop:
            # Native crop generation always performs a complete edit pass.
            face_denoise = 1.0
        if not _as_bool(configured.get("inherit_pipe_sampler", True), True):
            sampler["sampler_name"] = str(configured.get("sampler_name", pipe_values["sampler"]))
            sampler["scheduler"] = str(configured.get("scheduler", pipe_values["scheduler"]))
        model_for_detailer = pipe_values["model"]

        if use_crop:
            detailer_positive_text = self._qi2_emotion_prompt(emotion_prompt, configured)
            if self._is_native_bg_remove(bg_remove_settings):
                detailer_positive_text += f"\n{NATIVE_BACKGROUND_PROMPT}"
        else:
            detailer_positive_text = self._detailer_positive_prompt(emotion_prompt, face_details)
        log_pipe_assets(pipe)
        if not use_crop:
            log_prompts("Emotion detailer", positive=detailer_positive_text, negative=str(negative_prompt or ""))
            positive = _call_comfy_node(
                "CLIPTextEncode", clip=pipe_values["clip"], text=detailer_positive_text,
            )[0]
            negative = _call_comfy_node(
                "CLIPTextEncode", clip=pipe_values["clip"], text=str(negative_prompt or ""),
            )[0]

        bbox_name = _face_detector_name(str(configured.get("bbox_model", _DEFAULT_FACE_DETECTOR)))
        bbox_detector = _call_comfy_node(
            "UltralyticsDetectorProvider",
            model_name=bbox_name,
        )[0]
        log_event("model_loaded", role="Face detector", model=bbox_name, loader="UltralyticsDetectorProvider")

        if use_crop:
            return self._run_qi2_emotion_crop_generation(
                image,
                pipe,
                pipe_values,
                detailer_positive_text,
                negative_prompt,
                seed,
                {**sampler, "seed": int(pipe_values["seed"] if seed is None else seed), "denoise": 1.0},
                bbox_detector,
                configured,
                snapback_settings,
            )

        sam_model = None
        segm_detector = None
        if _as_bool(use_sam, False):
            sam_name = str(configured.get("sam_model", _DEFAULT_FACE_SAM))
            if sam_name == _DEFAULT_FACE_SAM:
                sam_name = ensure_runtime_model(
                    "sams", sam_name, repo_id="andzhang01/segment_anything", filename=sam_name,
                    revision="c862f42541f40f5a5830d8d2551199e7d9358297",
                    sha256="ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912",
                )
            sam_model = _call_comfy_node(
                "SAMLoader",
                model_name=sam_name,
                device_mode=str(configured.get("sam_device_mode", "AUTO")),
            )[0]
            log_event("model_loaded", role="SAM", model=sam_name, loader="SAMLoader")
            segm_name = _face_detector_name(str(configured.get("segm_model", _DEFAULT_FACE_DETECTOR)))
            segm_detector = _call_comfy_node(
                "UltralyticsDetectorProvider",
                model_name=segm_name,
            )[1]
            log_event("model_loaded", role="Segmentation detector", model=segm_name, loader="UltralyticsDetectorProvider")

        log_stage("sampling", seed=int(pipe_values["seed"] if seed is None else seed), denoise=face_denoise,
                  guide_size=int(configured.get("guide_size", 1536)), max_size=int(configured.get("max_size", 1536)),
                  bbox_threshold=bbox_threshold, bbox_dilation=bbox_dilation, **sampler)
        detailed = _call_comfy_node(
            "FaceDetailer",
            image=image,
            model=model_for_detailer,
            clip=pipe_values["clip"],
            vae=pipe_values["vae"],
            positive=positive,
            negative=negative,
            bbox_detector=bbox_detector,
            sam_model_opt=sam_model,
            segm_detector_opt=segm_detector,
            guide_size=int(configured.get("guide_size", 1536)),
            guide_size_for=_as_bool(configured.get("guide_size_for", True), True),
            max_size=int(configured.get("max_size", 1536)),
            seed=int(pipe_values["seed"] if seed is None else seed),
            **sampler,
            denoise=float(face_denoise),
            feather=int(configured.get("feather", 5)),
            noise_mask=_as_bool(configured.get("noise_mask", True), True),
            force_inpaint=_as_bool(configured.get("force_inpaint", True), True),
            bbox_threshold=float(bbox_threshold),
            bbox_dilation=int(bbox_dilation),
            bbox_crop_factor=float(bbox_crop_factor),
            sam_detection_hint=str(configured.get("sam_detection_hint", "center-1")),
            sam_dilation=int(sam_dilation),
            sam_threshold=float(sam_threshold),
            sam_bbox_expansion=int(sam_bbox_expansion),
            sam_mask_hint_threshold=float(configured.get("sam_mask_hint_threshold", 0.7)),
            sam_mask_hint_use_negative=str(configured.get("sam_mask_hint_use_negative", "False")),
            drop_size=int(configured.get("drop_size", 10)),
            cycle=int(configured.get("cycle", 1)),
            inpaint_model=_as_bool(configured.get("inpaint_model", False), False),
            noise_mask_feather=int(configured.get("noise_mask_feather", 20)),
            tiled_encode=False if use_crop else _as_bool(configured.get("tiled_encode", True), True),
            tiled_decode=False if use_crop else _as_bool(configured.get("tiled_decode", True), True),
            wildcard=detailer_positive_text,
            detailer_hook=None,
            scheduler_func_opt=None,
        )
        full_image = self._list_to_batch(detailed[0])
        full_image = self._apply_snapback(full_image, image, snapback_settings or {})
        face_crop = self._list_to_batch(detailed[1]) if len(detailed) > 1 and detailed[1] is not None else full_image
        detailer_mask = self._detailer_mask_from_result(detailed, image, full_image)
        return full_image, face_crop, detailer_mask

    @logged_operation("EmotionsGenerator", "generate")
    @serialized_generator
    def process(
        self,
        images,
        pipe,
        emotion_data,
        widget_data="{}",
        unique_id=None,
        prompt=None,
        extra_pnginfo=None,
    ):
        widget_payload = self._widget_data(widget_data)
        unique_id = self._unwrap_scalar(unique_id)
        self._begin_progress(widget_payload, unique_id)
        try:
            regenerate_from = self._regenerate_from(widget_payload)
            regenerate_index = self._regenerate_index(widget_payload)
            emotion_settings = widget_payload.get("emotion_generation", {}) if isinstance(widget_payload, dict) else {}
            emotion_defaults = DEFAULT_WIDGET_DATA["emotion_generation"]
            for key in ("bbox_dilation", "feather"):
                emotion_settings.setdefault(key, emotion_defaults[key])

            def _clamp_float(key, min_value, max_value):
                try:
                    value = float(emotion_settings.get(key, emotion_defaults[key]))
                except Exception:
                    value = float(emotion_defaults[key])
                return max(min_value, min(max_value, value))

            def _clamp_int(key, min_value, max_value):
                try:
                    value = int(float(emotion_settings.get(key, emotion_defaults[key])))
                except Exception:
                    value = int(emotion_defaults[key])
                return max(min_value, min(max_value, value))

            use_sam = _as_bool(
                emotion_settings.get(
                    "use_sam",
                    emotion_settings.get("use_sam_model", emotion_defaults.get("use_sam", False)),
                ),
                False,
            )
            bbox_threshold = _clamp_float("bbox_threshold", 0.0, 1.0)
            bbox_dilation = _clamp_int("bbox_dilation", 0, 128)
            sam_dilation = _clamp_int("sam_dilation", 0, 128)
            sam_threshold = _clamp_float("sam_threshold", 0.0, 1.0)
            sam_bbox_expansion = _clamp_int("sam_bbox_expansion", 0, 128)
            bg_settings = widget_payload.get("bg_remove", {}) if isinstance(widget_payload, dict) else {}
            if not isinstance(bg_settings, dict):
                bg_settings = {}
            bg_settings = {
                **DEFAULT_WIDGET_DATA["bg_remove"],
                **bg_settings,
            }
            pipe = self._unwrap_scalar(pipe)
            pipe_model_kind = (
                _entry_kind(getattr(pipe, "model_entry", None))
                or str(getattr(pipe, "model_kind", "") or "").strip().lower()
            )
            preserve_alpha = pipe_model_kind in {"qi2", "ideogram4.6"}
            if pipe_model_kind == "ideogram4.6" and "preset" not in widget_payload.get("bg_remove", {}):
                bg_settings["preset"] = "Native"
            prompt = self._unwrap_scalar(prompt)
            extra_pnginfo = self._unwrap_scalar(extra_pnginfo)
            cache_dir = _character_cache_dir_from_sheets_path("", widget_payload.get("character_name", ""), unique_id, self._progress_scope)
            output_connections, connections_known = self._emotion_output_connections(
                prompt,
                extra_pnginfo,
                unique_id,
            )
            previous_context = _get_generator_context(unique_id, self._progress_scope) or {}
            if not connections_known:
                previous_connections = previous_context.get("emotion_output_connections")
                if isinstance(previous_connections, (list, tuple)) and len(previous_connections) >= 2:
                    output_connections = [bool(previous_connections[0]), bool(previous_connections[1])]
            _remember_generator_context(unique_id, "VNCCS_EmotionsGenerator", cache_dir, pipe, self._progress_scope)
            live_context = _get_generator_context(unique_id, self._progress_scope)
            if isinstance(live_context, dict):
                live_context["emotion_output_connections"] = list(output_connections)
            collect_sprites, collect_faces = output_connections
            if regenerate_from and not emotion_data:
                cached_inputs = _load_run_inputs(cache_dir, keys={"emotion_data"})
                emotion_data = cached_inputs.get("emotion_data", emotion_data)
            image_items = self._image_list(images)
            data_items = self._parse_emotion_data(emotion_data)
            previous_run_inputs = _load_run_inputs(cache_dir, keys={"emotion_data"}) if not regenerate_from else {}
            emotion_inputs_changed = False if regenerate_from else previous_run_inputs.get("emotion_data") != data_items
            if emotion_inputs_changed:
                log_event("stage_cache", cache="invalidated", reason="emotion_inputs_changed")
            background_color = self._emotion_background_color(widget_payload, data_items)
            emotion_items = [str(item.get("emotion_prompt", "")) for item in data_items]
            sprite_paths = [str(item.get("sprite_output_path", "")) for item in data_items]
            total = len(data_items)
            if total <= 0:
                raise RuntimeError("No emotion tasks to generate. Select at least one costume, pose, and emotion.")

            source_shapes = []
            character_name = str(widget_payload.get("character_name", "") or "").strip()
            if not character_name:
                character_name = next(
                    (
                        str(item.get("character", "") or "").strip()
                        for item in data_items
                        if isinstance(item, dict) and str(item.get("character", "") or "").strip()
                    ),
                    "",
                )
            source_dimensions = {}
            for index, meta in enumerate(data_items):
                task_character = meta.get("character", character_name) if isinstance(meta, dict) else character_name
                source_path = meta.get("source_path") if isinstance(meta, dict) else ""
                source_key = (str(task_character or ""), str(source_path or ""))
                if source_key not in source_dimensions:
                    source_dimensions[source_key] = self._source_sprite_hw(source_path, task_character)
                shape = source_dimensions[source_key]
                if shape is None and index < len(image_items):
                    fallback = self._list_to_batch(image_items[index])
                    if torch.is_tensor(fallback) and fallback.ndim == 4:
                        shape = (int(fallback.shape[1]), int(fallback.shape[2]))
                if shape is None:
                    raise RuntimeError(
                        f"No readable source pose image was found for selected emotion task {index + 1}."
                    )
                source_shapes.append(shape)
            emotion_target_hw = (
                max(shape[0] for shape in source_shapes),
                max(shape[1] for shape in source_shapes),
            )

            groups = []
            for index in range(total):
                key = sprite_paths[index] if index < len(sprite_paths) and sprite_paths[index] else emotion_items[index]
                if not groups or groups[-1]["key"] != key:
                    groups.append({"key": key, "indices": []})
                groups[-1]["indices"].append(index)
            stage_labels = self._emotion_pairs(widget_payload, emotion_items, len(groups))
            order = []
            for key, _label in stage_labels:
                order.extend([key, f"{key}_bg_remove"])
            if regenerate_from:
                self._should_regenerate_stage(order, regenerate_from, order[0])
            if regenerate_index is not None and any(regenerate_index >= len(group["indices"]) for group in groups):
                raise ValueError("Selected emotion image is unavailable. Run the generator normally before regenerating one image.")
            if not regenerate_from:
                _rotate_preview_cache(cache_dir)
                _save_run_inputs(cache_dir, emotion_data=data_items, widget_payload=widget_payload)

            unique_poses = {
                (
                    str(item.get("costume", "") or ""),
                    str(item.get("source_path", "") or ""),
                )
                for item in data_items
                if isinstance(item, dict)
            }
            batch_plan = self._emotion_batch_plan(total, emotion_target_hw, emotion_settings)
            batch_size = int(batch_plan["batch_size"])
            plan_message = (
                f"{total} task(s) queued from {len(unique_poses)} selected pose source(s) "
                f"across {len(groups)} selected emotion/costume pair(s); "
                f"task batch {batch_size}, GPU limit {batch_plan['gpu_limit']}, RAM limit {batch_plan['ram_limit']}"
            )
            if batch_plan["total_vram_gib"]:
                plan_message += (
                    f", VRAM {batch_plan['free_vram_gib']:.1f}/{batch_plan['total_vram_gib']:.1f} GiB free"
                )
            if batch_plan["requested"] > batch_size:
                plan_message += f"; requested {batch_plan['requested']} was capped for safety"
            if collect_sprites or collect_faces:
                plan_message += "; connected IMAGE outputs will retain full-resolution tensors"
            log_event("emotion_plan", tasks=total, sources=len(unique_poses), groups=len(groups),
                      batch_size=batch_size, gpu_limit=batch_plan["gpu_limit"], ram_limit=batch_plan["ram_limit"],
                      free_vram_gib=round(batch_plan["free_vram_gib"], 1), retained_outputs=bool(collect_sprites or collect_faces))

            results = []
            faces = []
            output_version_dirs = {} if not regenerate_from else None
            completed_tasks = 0
            for group_index, group in enumerate(groups):
                stage_key, stage_label = stage_labels[group_index]
                bg_stage_key = f"{stage_key}_bg_remove"
                detailer_mask_cache_key = f"{stage_key}_detailer_mask"
                regenerate_raw = emotion_inputs_changed or self._should_regenerate_stage(order, regenerate_from, stage_key)
                regenerate_bg = emotion_inputs_changed or self._should_regenerate_stage(order, regenerate_from, bg_stage_key)
                run_positions = list(range(len(group["indices"])))
                if regenerate_index is not None:
                    run_positions = [regenerate_index]
                group_total = len(run_positions)
                batch_total = max(1, (group_total + batch_size - 1) // batch_size)
                source_preview_paths = [
                    str(data_items[group["indices"][position]].get("source_path", "") or "")
                    for position in run_positions
                ] if regenerate_index is None else []
                self._emit(
                    unique_id,
                    bg_stage_key,
                    "running",
                    images=[] if source_preview_paths else None,
                    message=f"{plan_message}. Starting final {stage_label} generation",
                    current=0,
                    total=group_total,
                    cache_dir=cache_dir,
                    preview_paths=source_preview_paths or None,
                    replace_images=bool(source_preview_paths),
                )

                for batch_number, batch_start in enumerate(range(0, group_total, batch_size), start=1):
                    batch_positions = run_positions[batch_start:batch_start + batch_size]
                    records = []
                    for group_position in batch_positions:
                        index = group["indices"][group_position]
                        meta = data_items[index] if index < len(data_items) else {}
                        task_character = meta.get("character", character_name) if isinstance(meta, dict) else character_name
                        source_image, source_mask = self._load_source_sprite_from_path(
                            meta.get("source_path") if isinstance(meta, dict) else "",
                            task_character,
                        )
                        if source_image is None and index < len(image_items):
                            source_image = self._list_to_batch(image_items[index])
                            if torch.is_tensor(source_image) and source_image.ndim == 4 and source_image.shape[-1] >= 4:
                                source_mask = 1.0 - source_image[..., 3]
                                source_image = source_image[..., :3]
                        source_image, source_mask = self._prepare_emotion_source(
                            source_image,
                            source_mask,
                            emotion_target_hw,
                        )
                        if source_image is None:
                            raise RuntimeError(f"Failed to load selected pose {group_position + 1} for {stage_label}.")

                        raw_result = None
                        face_crop = None
                        detailer_mask = None
                        if not regenerate_raw:
                            raw_result = self._load_emotion_cache_item(
                                cache_dir,
                                stage_key,
                                group_position,
                                target_hw=emotion_target_hw,
                            )
                            detailer_mask = self._load_emotion_cache_item(
                                cache_dir,
                                detailer_mask_cache_key,
                                group_position,
                                target_hw=emotion_target_hw,
                                mask=True,
                            )

                        if raw_result is None or detailer_mask is None:
                            self._emit(
                                unique_id, bg_stage_key, "running",
                                message=f"Generating {stage_label} image {group_position + 1}/{group_total}",
                                current=batch_start + len(records), total=group_total,
                                processing_index=group_position,
                            )
                            seed = int(meta.get("seed", 0) or 0)
                            detailer_input = self._prepare_emotion_detailer_input(
                                source_image,
                                source_mask,
                                background_color,
                                preserve_transparency=preserve_alpha,
                            )
                            raw_result, face_crop, detailer_mask = self._run_emotion_generation_one(
                                detailer_input,
                                source_mask,
                                pipe,
                                meta.get("emotion_prompt", emotion_items[index]),
                                self._emotion_face_details(meta),
                                meta.get("negative_prompt", ""),
                                (seed + index) & MAX_SEED,
                                bbox_threshold=bbox_threshold,
                                bbox_dilation=bbox_dilation,
                                sam_dilation=sam_dilation,
                                sam_threshold=sam_threshold,
                                sam_bbox_expansion=sam_bbox_expansion,
                                use_sam=use_sam,
                                detailer_settings=emotion_settings,
                                bg_remove_settings=bg_settings,
                                snapback_settings=widget_payload.get("snapback"),
                            )
                            self._save_emotion_cache_item(cache_dir, stage_key, group_position, raw_result)
                            self._save_emotion_cache_item(
                                cache_dir,
                                detailer_mask_cache_key,
                                group_position,
                                resize_mask_batch(detailer_mask, emotion_target_hw),
                                mask=True,
                            )
                        else:
                            log_event("stage_cache", message=f"Reusing cached {stage_label} image {group_position + 1}/{group_total}.")

                        raw_preview = self._emotion_preview_tensor(raw_result)
                        if raw_preview is not None:
                            next_position = group_position + 1 if group_position + 1 < group_total else None
                            self._emit(
                                unique_id,
                                bg_stage_key,
                                "running",
                                raw_preview,
                                message=f"Generated {stage_label} image {group_position + 1}/{group_total}; preparing final background",
                                current=group_position + 1,
                                total=group_total,
                                cache_dir=cache_dir,
                                preview_start=group_position,
                                replace_images=True,
                                processing_index=next_position,
                            )

                        try:
                            save_index = int(meta.get("sprite_index", group_position + 1) or group_position + 1)
                        except (TypeError, ValueError):
                            save_index = group_position + 1
                        records.append({
                            "index": index,
                            "group_position": group_position,
                            "meta": meta,
                            "save_index": save_index,
                            "source_image": source_image,
                            "source_mask": source_mask,
                            "raw_result": raw_result,
                            "face_crop": face_crop,
                            "detailer_mask": resize_mask_batch(detailer_mask, emotion_target_hw),
                            "final": None,
                            "generated_final": False,
                        })

                    group_done = min(group_total, batch_start + len(records))
                    self._emit(
                        unique_id,
                        bg_stage_key,
                        "running",
                        message=(
                            f"Batch {batch_number}/{batch_total}: generated {group_done}/{group_total} "
                            f"{stage_label}; preparing final background"
                        ),
                        current=group_done,
                        total=group_total,
                        cache_dir=cache_dir,
                    )
                    bg_records = []
                    if not regenerate_bg:
                        for record in records:
                            record["final"] = self._load_saved_emotion_output(
                                record["meta"],
                                record["save_index"],
                            )
                            if record["final"] is None:
                                bg_records.append(record)
                    else:
                        bg_records = list(records)

                    if bg_records:
                        raw_batch = self._safe_image_batch(
                            [record["raw_result"] for record in bg_records],
                            target_hw=emotion_target_hw,
                            stage=f"{bg_stage_key} raw batch",
                        )
                        detailer_masks = torch.cat(
                            [record["detailer_mask"] for record in bg_records],
                            dim=0,
                        )
                        cleaned = self._run_emotion_bg_remove(
                            raw_batch,
                            [
                                (record["source_image"], record["source_mask"])
                                for record in bg_records
                            ],
                            detailer_masks,
                            bg_settings,
                            background=background_color,
                            unique_id=unique_id,
                            cache_dir=cache_dir,
                            stage=bg_stage_key,
                            emotion_settings=emotion_settings,
                            normalized=self._bg_remove_disabled(bg_settings),
                            preview_indices=[record["group_position"] for record in bg_records],
                        )
                        cleaned_items = self._split_batch(cleaned)
                        for cleaned_index, record in enumerate(bg_records):
                            record["final"] = (
                                cleaned_items[cleaned_index]
                                if cleaned_index < len(cleaned_items)
                                else record["raw_result"]
                            )
                            record["generated_final"] = True

                    final_previews = []
                    for record in records:
                        final_result = record["final"] if record["final"] is not None else record["raw_result"]
                        if record["generated_final"]:
                            self._publish_emotion(record, final_result, sprite_paths[record["index"]],
                                                  character_name, output_version_dirs)
                        preview = self._emotion_preview_tensor(final_result)
                        if preview is not None:
                            final_previews.append(preview)
                        if collect_sprites:
                            results.append(final_result.detach().cpu())
                        if collect_faces:
                            retained_output = record["face_crop"]
                            if retained_output is None:
                                retained_output = self._load_saved_emotion_output(
                                    record["meta"], record["save_index"], root_name="Faces",
                                )
                            if retained_output is not None:
                                faces.append(retained_output.detach().cpu())

                    completed_tasks += len(records)
                    final_preview_batch = self._safe_image_batch(
                        final_previews,
                        stage=f"{bg_stage_key} preview batch",
                    )
                    bg_disabled = self._bg_remove_disabled(bg_settings)
                    bg_action = "Chroma key skipped" if bg_disabled else "Background removed"
                    self._emit(
                        unique_id,
                        bg_stage_key,
                        "running",
                        final_preview_batch,
                        (
                            f"Batch {batch_number}/{batch_total}: {bg_action.lower()} for "
                            f"{group_done}/{group_total} {stage_label}; overall {completed_tasks}/{total} complete"
                        ),
                        group_done,
                        group_total,
                        cache_dir=cache_dir,
                        preview_start=batch_positions[0] if batch_positions else batch_start,
                        replace_images=True,
                    )

                    records.clear()
                    final_previews.clear()
                    bg_records.clear()
                    final_preview_batch = None
                    raw_batch = None
                    detailer_masks = None
                    cleaned = None
                    cleaned_items = None
                    source_image = None
                    source_mask = None
                    raw_result = None
                    face_crop = None
                    detailer_mask = None
                    detailer_input = None
                    final_result = None
                    preview = None
                    retained_output = None
                    record = None
                    self._release_emotion_batch()

                bg_done = "Chroma key skipped" if self._bg_remove_disabled(bg_settings) else "Background removed"
                self._emit(
                    unique_id,
                    bg_stage_key,
                    "done",
                    message=f"{bg_done} for {group_total} {stage_label} image(s)",
                    current=group_total,
                    total=group_total,
                    cache_dir=cache_dir,
                )

            if completed_tasks <= 0:
                raise RuntimeError("No emotion images to generate. Select at least one costume and one emotion.")
            if not regenerate_from:
                self._prune_emotion_cache(cache_dir, {
                    key: len(group["indices"]) for (key, _label), group in zip(stage_labels, groups)
                })
            # Full-resolution sprites are always saved during each task. Only
            # retain IMAGE tensors when a downstream node actually consumes the
            # corresponding output; the stock Step 3 workflow leaves both ports
            # disconnected and therefore stays bounded by the task window.
            return (results, faces)
        except Exception as exc:
            _forget_generator_context(unique_id, getattr(self, "_progress_scope", None))
            self._emit(unique_id, "error", "error", message=str(exc))
            raise


def _seedvr_catalog():
    descriptions = {
        "seedvr2_3b_fp8_e4m3fn.safetensors": "Recommended native SeedVR2 3B model with reduced VRAM usage.",
        "seedvr2_3b_fp16.safetensors": "Native SeedVR2 3B model in full FP16 precision.",
        "seedvr2_7b_fp8_e4m3fn_mixed_block35_fp16.safetensors": "Native SeedVR2 7B mixed FP8/FP16 model.",
        "seedvr2_7b_fp16.safetensors": "Native SeedVR2 7B model in full FP16 precision.",
        "seedvr2_7b_sharp_fp8_e4m3fn_mixed_block35_fp16.safetensors": "Sharper SeedVR2 7B mixed FP8/FP16 model.",
        "seedvr2_7b_sharp_fp16.safetensors": "Sharper SeedVR2 7B model in full FP16 precision.",
        "ema_vae_fp16.safetensors": "Native SeedVR2 VAE used by every SeedVR2 diffusion model.",
    }

    def entries(category, files, folder):
        return [{
            "name": name,
            "local_path": f"models/{folder}/{name}",
            "description": descriptions[name],
            "status": "installed" if _find_model_on_disk(f"models/{folder}/{name}")[1]
                and (category != "models" or _find_model_on_disk(f"models/vae/{SEEDVR_VAE_FILES[0]}")[1]) else "missing",
            "category": category,
        } for name in files]

    return {
        "models": entries("models", SEEDVR_MODEL_FILES, "diffusion_models"),
        "vae": entries("vae", SEEDVR_VAE_FILES, "vae"),
    }


def _download_seedvr_file(category, name):
    folder = "diffusion_models" if category == "models" else "vae"
    final_path = _resolve_model_download_path(f"models/{folder}/{name}")
    with character_storage_lock(final_path):
        existing, installed = _find_model_on_disk(f"models/{folder}/{name}")
        if installed:
            _validate_downloaded_model_file(existing, name)
            return existing
        downloaded = _download_with_progress(
            f"{category}:{name}",
            repo_id=SEEDVR_HF_REPO,
            filename=f"{folder}/{name}",
            revision=SEEDVR_HF_REVISION,
            statuses=_SEEDVR_DOWNLOAD_STATUS,
        )
        descriptor, temporary = _create_download_staging_file(final_path, name)
        os.close(descriptor)
        try:
            shutil.copyfile(downloaded, temporary)
            _validate_downloaded_model_file(temporary, name)
            os.link(temporary, final_path)
        finally:
            os.remove(temporary)
    return final_path


def _ensure_seedvr_vae_model(name="ema_vae_fp16.safetensors"):
    target, installed = _find_model_on_disk(f"models/vae/{name}")
    if installed:
        return target
    key = f"vae:{name}"
    _SEEDVR_DOWNLOAD_STATUS[key] = {"status": "downloading", "message": "Downloading required SeedVR2 VAE…"}
    try:
        target = _download_seedvr_file("vae", name)
        _SEEDVR_DOWNLOAD_STATUS[key] = {"status": "installed", "message": "Installed"}
    except Exception as exc:
        _SEEDVR_DOWNLOAD_STATUS[key] = {"status": "error", "message": str(exc)}
        raise RuntimeError(f"Failed to download required SeedVR2 VAE '{name}': {exc}") from exc
    return target


def _seedvr_download_worker(category, name):
    key = f"{category}:{name}"
    try:
        _SEEDVR_DOWNLOAD_STATUS[key] = {"status": "downloading", "message": "Downloading from Hugging Face…"}
        _download_seedvr_file(category, name)
        if category == "models":
            _ensure_seedvr_vae_model()
        _SEEDVR_DOWNLOAD_STATUS[key] = {"status": "installed", "message": "Installed"}
    except Exception as exc:
        _SEEDVR_DOWNLOAD_STATUS[key] = {"status": "error", "message": str(exc)}


if server is not None:
    @server.PromptServer.instance.routes.get("/vnccs/character_generator/progress")
    async def vnccs_character_generator_progress(request):
        snapshot = progress_snapshot(request.rel_url.query.get("scope", ""))
        return web.json_response({"snapshot": snapshot}, headers={"Cache-Control": "no-store, private"})

    @server.PromptServer.instance.routes.get("/vnccs/character_generator/seedvr_models")
    async def vnccs_character_generator_seedvr_models(request):
        return web.json_response(_seedvr_catalog())

    @server.PromptServer.instance.routes.get("/vnccs/character_generator/seedvr_download_status")
    async def vnccs_character_generator_seedvr_download_status(request):
        return web.json_response(_SEEDVR_DOWNLOAD_STATUS)

    @server.PromptServer.instance.routes.post("/vnccs/character_generator/seedvr_download")
    @privileged_route
    async def vnccs_character_generator_seedvr_download(request):
        if request.headers.get("X-VNCCS-CSRF") != "1":
            return web.json_response({"error": "Missing VNCCS request token"}, status=403)
        try:
            data = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON"}, status=400)
        if not isinstance(data, dict):
            return web.json_response({"error": "Download request must be an object"}, status=400)
        category = str(data.get("category") or "")
        name = str(data.get("name") or "")
        allowed = SEEDVR_MODEL_FILES if category == "models" else SEEDVR_VAE_FILES if category == "vae" else ()
        if name not in allowed:
            return web.json_response({"error": "Unknown SeedVR2 model"}, status=400)
        key = f"{category}:{name}"
        with _SEEDVR_DOWNLOAD_LOCK:
            if _SEEDVR_DOWNLOAD_STATUS.get(key, {}).get("status") in {"queued", "downloading"}:
                return web.json_response({"status": "downloading"})
            _SEEDVR_DOWNLOAD_STATUS[key] = {"status": "queued", "message": "Queued"}
            threading.Thread(target=_seedvr_download_worker, args=(category, name), daemon=True).start()
        return web.json_response({"status": "queued"})

    @server.PromptServer.instance.routes.get("/vnccs/character_generator/seedvr_attention")
    async def vnccs_character_generator_seedvr_attention(request):
        available = _available_seedvr_attention_modes()
        return web.json_response({
            "current": _detect_seedvr_attention_mode(),
            "available": available,
            "options": list(SEEDVR_ATTENTION_MODES),
        })

    @server.PromptServer.instance.routes.get("/vnccs/character_generator/gan_upscale_models")
    async def vnccs_character_generator_gan_upscale_models(request):
        return web.json_response({
            "models": [],
        })

    def _regenerate_response(data):
        payload = data.get("widget_data") if isinstance(data, dict) else None
        ui = payload.get("ui") if isinstance(payload, dict) else None
        scope = ui.get("progress_scope") if isinstance(ui, dict) else None
        unique_id = data.get("unique_id") if isinstance(data, dict) else None
        with generator_execution_lock(unique_id, scope):
            return _regenerate_with_context(data)

    def _regenerate_with_context(data):
        try:
            unique_id = str(data.get("unique_id") or "").strip()
            stage = str(data.get("stage") or "").strip()
            if not unique_id or not stage:
                return web.json_response({"error": "Missing unique_id or stage"}, status=400)
            if "widget_data" in data and not isinstance(data["widget_data"], dict):
                return web.json_response({"error": "Generator settings must be an object"}, status=400)

            widget_payload = data.get("widget_data") if isinstance(data.get("widget_data"), dict) else {}
            ui = widget_payload.get("ui")
            scope = ui.get("progress_scope") if isinstance(ui, dict) else None
            ctx = _get_generator_context(unique_id, scope)
            if not ctx or ctx.get("pipe") is None:
                return web.json_response({
                    "error": "Regenerate needs the live generator context from the last normal run. Run this generator once normally after server restart/reload or cache expiry, then Regenerate will work from the cached stages.",
                }, status=409)

            cache_dir = ctx.get("cache_dir")
            generator_type = ctx.get("generator_type") or data.get("generator_type")
            cached_inputs = _load_run_inputs(
                cache_dir,
                keys={"emotion_data", "widget_payload"} if generator_type == "VNCCS_EmotionsGenerator" else None,
            )
            if not cached_inputs:
                return web.json_response({
                    "error": "Stage input cache is empty. Run this generator once normally before using Regenerate.",
                }, status=409)

            widget_payload = deepcopy(data.get("widget_data")) if isinstance(data.get("widget_data"), dict) else {}
            cached_payload = cached_inputs.get("widget_payload")
            identity_keys = ("character_name", "emotion_pairs") if generator_type == "VNCCS_EmotionsGenerator" else ("character_name",)
            if generator_type == "VNCCS_BackgroundGenerator":
                identity_keys = ("background_id", "background_source_image_id", "background_variants")
            identity_changed = isinstance(cached_payload, dict) and any(
                key in cached_payload and widget_payload.get(key) != cached_payload[key]
                for key in identity_keys
            )
            if generator_type == "VNCCS_ClothesGenerator" and "costume" in widget_payload:
                previous = cached_payload if isinstance(cached_payload, dict) else {}
                cached_costume = _costume_name_from_sheets_path(
                    cached_inputs.get("sheets_path", ""),
                    previous.get("costume") or previous.get("costume_name") or "Naked",
                )
                identity_changed = identity_changed or widget_payload["costume"] != cached_costume
            if identity_changed:
                return web.json_response({
                    "error": "The selected character, costume, or emotion tasks changed. Run the generator normally before using Regenerate.",
                }, status=409)
            widget_payload["regenerate_from"] = stage
            if "image_index" in data:
                widget_payload["regenerate_index"] = data.get("image_index")
            pipe = ctx["pipe"]

            generator_cls = {
                "VNCCS_BackgroundGenerator": VNCCS_BackgroundGenerator,
                "VNCCS_CharacterGenerator": VNCCS_CharacterGenerator,
                "VNCCS_CharacterCloneGenerator": VNCCS_CharacterCloneGenerator,
                "VNCCS_ClothesGenerator": VNCCS_ClothesGenerator,
                "VNCCS_EmotionsGenerator": VNCCS_EmotionsGenerator,
            }.get(generator_type)
            if generator_cls is None:
                return web.json_response({"error": f"Unsupported generator type: {generator_type}"}, status=400)

            seed_shift = random.randint(1, REGENERATE_SEED_SHIFT_MAX)
            for section, inherit_key in (("pose_sampler", "inherit_pipe"),
                                         ("remove_clothes_sampler", "inherit_pipe"),
                                         ("upscaler", "inherit_pipe_seed")):
                local = widget_payload.get(section)
                if isinstance(local, dict) and not _as_bool(local.get(inherit_key, True), True):
                    local["seed"] = _shift_seed_value(int(local.get("seed", DEFAULT_WIDGET_DATA[section]["seed"])), seed_shift)
            widget_data = json.dumps(widget_payload, ensure_ascii=False)
            restore_pipe_seed = _temporarily_shift_pipe_seed(pipe, seed_shift)
            try:
                with torch.inference_mode():
                    generator = generator_cls()
                    generator._regeneration_inputs = cached_inputs
                    if generator_type == "VNCCS_BackgroundGenerator":
                        generator.process(
                            pipe, cached_inputs.get("background"), cached_inputs.get("prompt", []),
                            widget_data=widget_data, unique_id=unique_id,
                        )
                    elif generator_type == "VNCCS_EmotionsGenerator":
                        generator.process(
                            cached_inputs.get("images"),
                            pipe,
                            _shift_emotion_data_seeds(cached_inputs.get("emotion_data", []), seed_shift),
                            widget_data=widget_data,
                            unique_id=unique_id,
                        )
                    else:
                        generator.process(
                            cached_inputs.get("poses"),
                            cached_inputs.get("character"),
                            pipe,
                            cached_inputs.get("prompt", ""),
                            background=cached_inputs.get("background", "Green"),
                            widget_data=widget_data,
                            sheets_path=cached_inputs.get("sheets_path", ""),
                            unique_id=unique_id,
                        )
            finally:
                restore_pipe_seed()
            return web.json_response({"ok": True})
        except Exception as exc:
            log_event('exception', component='Generator', level='error', exc_info=True, message='Operation failed', error=str(exc))
            return web.json_response({"error": str(exc)}, status=500)


    @server.PromptServer.instance.routes.post("/vnccs/character_generator/regenerate")
    @privileged_route
    async def vnccs_character_generator_regenerate(request):
        try:
            data = await request.json()
            if not isinstance(data, dict):
                return web.json_response({"error": "Regenerate request must be an object"}, status=400)
            return await run_preview_job(_regenerate_response, data)
        except Exception as exc:
            log_event('exception', component='Generator', level='error', exc_info=True, message='Operation failed', error=str(exc))
            return web.json_response({"error": str(exc)}, status=500)

NODE_CLASS_MAPPINGS = {
    "VNCCS_BackgroundGenerator": VNCCS_BackgroundGenerator,
    "VNCCS_CharacterGenerator": VNCCS_CharacterGenerator,
    "VNCCS_AdditionalPosesGenerator": VNCCS_AdditionalPosesGenerator,
    "VNCCS_CharacterCloneGenerator": VNCCS_CharacterCloneGenerator,
    "VNCCS_ClothesGenerator": VNCCS_ClothesGenerator,
    "VNCCS_EmotionsGenerator": VNCCS_EmotionsGenerator,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VNCCS_BackgroundGenerator": "VNCCS Background Generator",
    "VNCCS_CharacterGenerator": "VNCCS Character Generator",
    "VNCCS_AdditionalPosesGenerator": "VNCCS Additional Poses Generator",
    "VNCCS_CharacterCloneGenerator": "VNCCS Character Clone Generator",
    "VNCCS_ClothesGenerator": "VNCCS Clothes Generator",
    "VNCCS_EmotionsGenerator": "VNCCS Emotions Generator",
}
