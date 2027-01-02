from ..operation_logger import log_event, log_stage, logged_operation, log_prompts

import os
import json
import torch
import folder_paths
import comfy.sd
import comfy.utils
import server
from aiohttp import web
from PIL import Image, ImageOps
import numpy as np

from ..utils import (
    load_character_info, load_config, config_path, save_config,
    character_dir, sheets_dir, MAIN_DIRS, EMOTIONS,
    safe_join_under, safe_relative_path, privileged_route, file_fingerprint,
    character_storage_lock,
)
from .preview_runtime import run_wizard_job
from .generator_context import serialized_generator

MAX_SOURCE_IMAGES = 1
MAX_GRID_PIXELS = 16 * 1024 * 1024


def _source_image_path(image):
    data = image if isinstance(image, dict) else {"name": image}
    kind = data.get("type", "input")
    if kind not in {"input", "temp", "output"}:
        raise ValueError("Unknown source image type")
    directory = getattr(folder_paths, f"get_{kind}_directory")()
    parts = []
    if data.get("subfolder"):
        parts.append(safe_relative_path(data["subfolder"], "subfolder"))
    parts.append(safe_relative_path(data.get("name"), "image_name"))
    return safe_join_under(directory, *parts)

from .qwen_vl import (
    QWEN_VL_MODEL_FILENAME, _local_wizard_model, _start_qwen_vl_download,
    generate_wizard_text, normalize_character_wizard_traits, parse_wizard_json,
    qwen_vl_download_status,
)


def pil2tensor(image):
    return torch.from_numpy(np.array(image).astype(np.float32) / 255.0).unsqueeze(0)

def _background_rgb(value, default=(255, 255, 255)):
    normalized = str(value or "").strip().lower()
    if normalized == "green":
        return (0, 255, 0)
    if normalized == "blue":
        return (0, 0, 255)
    if normalized.startswith("#") and len(normalized) == 7:
        try:
            return tuple(int(normalized[i:i + 2], 16) for i in (1, 3, 5))
        except ValueError:
            pass
    return default

def _composite_pil_alpha(image, background_color=None):
    if image.mode not in ("RGBA", "LA") and not (image.mode == "P" and "transparency" in image.info):
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    alpha = np.array(rgba.getchannel("A"))
    if not np.any(alpha < 255):
        return rgba.convert("RGB")
    bg = Image.new("RGBA", rgba.size, (*_background_rgb(background_color), 255))
    return Image.alpha_composite(bg, rgba).convert("RGB")

def _emit_cloner_validation_error(unique_id, message):
    if server is None or not unique_id:
        return
    try:
        server.PromptServer.instance.send_sync(
            "vnccs.character_cloner.validation_error",
            {
                "node_id": str(unique_id),
                "code": "SOURCE_IMAGE_REQUIRED",
                "message": message,
            },
        )
    except Exception as exc:
        log_event('warning', component='Cloner', level='warning', message=f'Failed to send validation error event: {exc}', error=str(exc))

def _reference_inputs(widget_data):
    try:
        data = json.loads(widget_data)
    except (TypeError, ValueError) as error:
        raise ValueError("Invalid Character Cloner data. Reload the character.") from error
    if not isinstance(data, dict) or not isinstance(data.get("character_info", {}), dict):
        raise ValueError("Invalid Character Cloner metadata. Reload the character.")
    character_name = data.get("character", "")
    info = data.get("character_info", {})
    info_owner = str(info.get("name", "") or "").strip()
    if info_owner and info_owner != str(character_name):
        raise ValueError(
            f"Character Cloner received metadata for '{info_owner}' while '{character_name}' is selected. "
            "Reload the selected character before generating."
        )
    source_images = data.get("source_images", [])
    if not isinstance(source_images, list) or len(source_images) > MAX_SOURCE_IMAGES:
        raise ValueError("Character Cloner accepts only one reference image. Remove extra images or upload a replacement.")
    source_owner = str(data.get("source_images_character", "") or "").strip()
    if source_images and source_owner and source_owner != str(character_name):
        raise ValueError(f"Character Cloner received a reference image for '{source_owner}' while '{character_name}' is selected. Reload the selected character or upload its reference image.")
    if not source_images:
        raise ValueError("Upload a character image in Character Cloner first.")
    try:
        path = _source_image_path(source_images[0])
    except (ValueError, TypeError, AttributeError) as error:
        raise ValueError("Upload a character image again. The saved reference path is invalid.") from error
    if not path or not os.path.isfile(path):
        raise ValueError("Upload a character image again. The saved reference file is missing.")
    return character_name, info, path


class CharacterCloner:
    @classmethod
    def IS_CHANGED(cls, widget_data="{}", **kwargs):
        character, _, source = _reference_inputs(widget_data)
        return json.dumps([file_fingerprint(config_path(character)), file_fingerprint(source)])

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "hidden": {
                "widget_data": ("STRING", {"default": "{}"}), 
                "unique_id": "UNIQUE_ID",
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING", "*")
    RETURN_NAMES = ("character", "sheets_path", "background")
    FUNCTION = "process"
    CATEGORY = "VNCCS"

    @logged_operation("Cloner", "import_reference")
    @serialized_generator
    def process(self, widget_data="{}", unique_id=None):
        try:
            character_name, info, source = _reference_inputs(widget_data)
            background_color = info.get("background_color", "Green")
            with Image.open(source) as opened:
                if opened.width * opened.height > MAX_GRID_PIXELS:
                    raise ValueError(f"Character references exceed {MAX_GRID_PIXELS:,} source pixels. Use a smaller image.")
                image = _composite_pil_alpha(ImageOps.exif_transpose(opened), background_color)
                width, height = image.size
                final_image = pil2tensor(image)
        except ValueError as error:
            _emit_cloner_validation_error(unique_id, str(error))
            raise
        except (OSError, Image.DecompressionBombError) as error:
            message = "Upload a character image again. The saved reference cannot be decoded."
            _emit_cloner_validation_error(unique_id, message)
            raise ValueError(message) from error

        # 5. Paths
        character_path = character_dir(character_name)
        sheets_path = sheets_dir(character_name)

        # 6. Save Config (if character name is valid)
        if character_name:
            # Just ensure folder exists
            with character_storage_lock(character_path):
                config = load_config(character_name)
                if not isinstance(config, dict):
                    if os.path.exists(config_path(character_name)):
                        raise ValueError(f"Cannot read the existing configuration for '{character_name}'; refusing to overwrite it.")
                    config = {}
                os.makedirs(character_path, exist_ok=True)
                config.setdefault("folder_structure", {"main_directories": MAIN_DIRS, "emotions": EMOTIONS})
                config.setdefault("config_version", "2.0")
                config.update({
                    "character_info": {**config.get("character_info", {}), **info, "name": character_name},
                    "character_path": character_path,
                })
                if not save_config(character_name, config):
                    raise OSError(f"Character Cloner could not save the configuration for '{character_name}'.")

        log_event("reference_loaded", character=character_name, file=os.path.basename(source),
                  width=width, height=height, background=background_color)
        return (final_image, sheets_path, background_color)


if server:
    @server.PromptServer.instance.routes.get("/vnccs/cloner_download_status")
    async def cloner_download_status(request):
        return await qwen_vl_download_status(request)

    @server.PromptServer.instance.routes.post("/vnccs/cloner_download_model")
    @privileged_route
    async def cloner_download_model(request):
        response = _start_qwen_vl_download()
        if response.status == 409:
            return web.Response(status=409, text="Download already in progress")
        if response.status >= 400:
            return response
        return web.json_response({"status": "started"})

    @logged_operation("Cloner", "wizard")
    def _cloner_auto_generate_response(post):
        try:
            image_data = post.get("image_name")
            if not image_data:
                return web.Response(status=400, text="No image provided")
            try:
                image_path = _source_image_path(image_data)
            except ValueError as exc:
                return web.Response(status=400, text=str(exc))
            if not os.path.isfile(image_path):
                return web.Response(status=404, text="Source image not found")

            try:
                model = _local_wizard_model()
            except (FileNotFoundError, ValueError) as exc:
                return web.json_response({
                    "error": "MODEL_MISSING" if isinstance(exc, FileNotFoundError) else "MODEL_INVALID",
                    "message": str(exc),
                    "model_name": QWEN_VL_MODEL_FILENAME,
                }, status=500)

            prompt_instruction = """Analyze the character in the image and strictly output valid JSON.
Extract visible physical character traits using concise comma-separated tags.
Describe colors and physical traits in your own words; do not choose from presets or a closed list.

Keys:
- sex (string: 'male' or 'female')
- age (int: estimated number)
- race (string: e.g. 'human', 'elf', 'cyborg')
- skin_color (string: describe the actual visible skin color, including unusual or multiple colors)
- hair (string: comma-separated tags for color and style, e.g. 'blue hair, long hair, ponytail')
- eyes (string: comma-separated tags for color and shape, e.g. 'green eyes, tsurime')
- face (string: clearly visible facial features, e.g. 'freckles', 'facial scar', 'makeup')
- body (string: tags for build, e.g. 'slim', 'muscular', 'tall')
- additional_details (string: physical character traits not covered by the other fields, e.g. 'monster arm', 'extra limbs', 'tail', 'wings', 'body markings')
- aesthetics (string: visible art style, e.g. 'anime style, illustration, flat color')
- nsfw (boolean)

Rules:
- Describe only features clearly visible in the image. Do not invent traits or copy the examples.
- Use an empty string for absent, hidden, or uncertain traits. Do not fill a field just to avoid an empty value.
- Determine skin_color from exposed skin, not clothing, background, or assumed human skin tones.
- Preserve unusual skin colors as drawn. Red or pink skin across the face or body is skin_color, not blush.
- Use "pale skin" only for unusually pale/very light skin, never as a generic default.
- Add blush only when distinct localized cheek blush is visible against the surrounding skin color.
- Different colors on exposed body parts can be character traits; do not assume they are gloves or tights.
- additional_details contains only physical character features that do not fit race, skin_color, hair, eyes, face, or body.
- Do not include clothing, footwear, wearable accessories, held objects, pose, actions, facial expressions, camera framing, or background in character trait fields.

Return all keys in a raw JSON object. Do not output the word 'tag' as a value."""
            system_prompt = (
                "You extract visible physical character identity, with no outfit or pose descriptions. "
                "Output valid JSON only."
            )
            with Image.open(image_path) as source:
                image = _composite_pil_alpha(ImageOps.exif_transpose(source))
                # Some Pillow versions round the shorter edge down to zero.
                limit = 512
                lanczos = getattr(Image, "Resampling", Image).LANCZOS
                if max(image.size) > limit * min(image.size):
                    size = (limit, 1) if image.width > image.height else (1, limit)
                    image = image.resize(size, lanczos)
                else:
                    image.thumbnail((limit, limit), lanczos)
                reference = pil2tensor(image)
            log_stage("describing_reference", component="Cloner")
            log_prompts("Character reference description", system=system_prompt, user=prompt_instruction)
            content = generate_wizard_text(
                model, system_prompt, prompt_instruction, max_length=1024, temperature=0.2, image=reference,
            )
            log_stage("parsing_description", component="Cloner")
            log_event("wizard_output", component="Cloner", output=content, truncate=False)
            if not content or not content.strip():
                log_event("warning", component="Cloner", level="warning", message='Error: Empty response from LLM')
                return web.json_response({"error": "INVALID_RESPONSE", "message": "The image wizard returned an empty response. Please try again."}, status=502)

            data = parse_wizard_json(content)

            # Only structured character traits may reach the character fields.
            if isinstance(data, dict):
                trait_keys = {"sex", "age", "race", "skin_color", "hair", "eyes", "face", "body", "additional_details", "aesthetics", "nsfw"}
                data = {key: value for key, value in data.items() if key in trait_keys}
                normalized = normalize_character_wizard_traits(data)
                for key in data.keys() & normalized.keys():
                    data[key] = normalized[key]
                if "aesthetics" in data:
                    value = data["aesthetics"]
                    data["aesthetics"] = ", ".join(str(item) for item in value) if isinstance(value, list) else str(value or "")
                if "nsfw" in data:
                    data["nsfw"] = data["nsfw"] is True or str(data["nsfw"]).lower() == "true"
                # Ensure keys exist? Frontend handles missing keys.
                log_event("traits_ready", component="Cloner", fields=len(data))
                return web.json_response(data)
            else:
                log_event("warning", component="Cloner", level="warning", message='Failed to extract character JSON.')
                return web.json_response({"error": "INVALID_RESPONSE", "message": "The image wizard did not return a character JSON object. Please try again."}, status=502)

        except Exception as exc:
            log_event("exception", component="Cloner", level="debug", exc_info=True, message="Operation failed", error=str(exc))
            return web.json_response({
                "error": "INFERENCE_ERROR",
                "message": f"Engine Error: {exc}",
                "model_name": QWEN_VL_MODEL_FILENAME,
            }, status=500)


    @server.PromptServer.instance.routes.post("/vnccs/cloner_auto_generate")
    @privileged_route
    async def cloner_auto_generate(request):
        try:
            post = await request.json()
        except (ValueError, TypeError):
            return web.json_response({"error": "Invalid JSON request"}, status=400)
        if not isinstance(post, dict):
            return web.json_response({"error": "Request must be an object"}, status=400)
        return await run_wizard_job(_cloner_auto_generate_response, post, "cloner")


NODE_CLASS_MAPPINGS = {
    "CharacterCloner": CharacterCloner,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CharacterCloner": "VNCCS Character Cloner",
}
