"""Detect, redraw and blend the eye region of a generated character sprite."""

from math import isfinite

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..operation_logger import log_event
from .runtime_cleanup import inference_stage
from .runtime_model_download import ensure_runtime_model
from .vnccs_utils import (
    SAM3_IMAGE_LOADER_NODES,
    SAM3_IMAGE_SEGMENTATION_NODES,
    VNCCSChromaKey,
    _call_registered_node,
    _find_sam3_model_file,
    _get_comfy_node_class,
    _sam3_recovery_runtime_supported,
)


EYES_DETAILER_PROMPT = "Upscale character's eyes, redraw the iris and the pupil add eyes details"
EYES_DETAILER_DEFAULTS = {
    "settings_version": 2,
    "enabled": True,
    "bbox_threshold": 0.5,
    "bbox_crop_factor": 1.0,
    "drop_size": 10,
    "sam3_threshold": 0.4,
    "min_mask_overlap": 0.65,
    "feather": -1,
}
_EYE_DETECTOR = "bbox/Eyeful_v2-Paired.pt"
_DETECTOR_NODES = ("UltralyticsDetectorProvider",)
_EYE_SAM3_MODEL = "sam3.pt"


def _bounded_setting(settings, key, minimum, maximum):
    default = EYES_DETAILER_DEFAULTS[key]
    try:
        value = float(settings.get(key, default))
    except (TypeError, ValueError, OverflowError):
        return default
    if not isfinite(value):
        return default
    return type(default)(max(minimum, min(maximum, value)))


def _detect_eye_crop(image, detector, threshold, crop_factor, drop_size):
    _, segments = detector.detect(image[..., :3].contiguous(), threshold, 0, crop_factor, drop_size)
    if not segments:
        return None
    segment = max(segments, key=lambda item: float(item.confidence))
    x1, y1, x2, y2 = map(int, segment.crop_region)
    region = (max(0, x1), max(0, y1), min(image.shape[2], x2), min(image.shape[1], y2))
    x1, y1, x2, y2 = region
    if x2 <= x1 or y2 <= y1:
        return None
    return region, image[:, y1:y2, x1:x2]


def _restore_crop(image, target_hw):
    return F.interpolate(image.movedim(-1, 1), size=target_hw, mode="area").movedim(1, -1)


def _restore_eye_colors(draft, draft_mask, target_hw):
    height, width = target_hw
    premultiplied = torch.cat((draft[..., :3].float() * draft_mask, draft_mask), dim=-1)
    frames = premultiplied.detach().cpu().movedim(-1, 1).numpy()
    restored = torch.from_numpy(np.stack([
        np.stack([
            np.asarray(Image.fromarray(channel).resize((width, height), Image.Resampling.LANCZOS))
            for channel in frame
        ], axis=-1)
        for frame in frames
    ]))
    color_alpha = restored[..., 3:]
    rgb = (restored[..., :3] / color_alpha.clamp_min(1e-6)).clamp(0, 1)
    return rgb, color_alpha > 0


def _blend_eye_crop(target, source_mask, draft, draft_mask, *, min_overlap, feather, use_draft_alpha=False):
    height, width = target.shape[1:3]
    draft_mask = draft_mask[..., None].to(device=draft.device, dtype=torch.float32).clamp(0, 1)
    mask = _restore_crop(draft_mask, (height, width)).to(device=target.device)
    source_eyes, draft_eyes = source_mask >= 0.5, mask[..., 0] >= 0.5
    overlap = source_eyes & draft_eyes
    union = source_eyes | draft_eyes
    if not torch.any(overlap) or overlap.sum() < min_overlap * union.sum():
        return False
    if use_draft_alpha:
        outside = ~source_eyes
        if not torch.any(outside) or (mask[..., 0][outside] > 0.1).float().mean() > 0.2:
            return False

    radius = max(1, min(4, min(height, width) // 16)) if feather < 0 else feather
    edge_weight = F.avg_pool2d(overlap[:, None].float(), 2 * radius + 1, stride=1, padding=radius)[:, 0]
    alpha = ((edge_weight * source_eyes)[..., None] * mask).to(target)
    if target.shape[-1] == 4:
        alpha = alpha * (target[..., 3:4] > 0)

    # Filter color and coverage together so the sharper resize cannot pull in background RGB.
    rgb, covered = _restore_eye_colors(draft, draft_mask, (height, width))
    target[..., :3].lerp_(rgb.to(target), alpha * covered.to(device=target.device))
    return True


@inference_stage()
def run_eyes_detailer(images, redraw, report, *, settings=None):
    if not torch.is_tensor(images) or images.ndim != 4 or not len(images):
        return images
    total = len(images)
    if not _sam3_recovery_runtime_supported():
        reason = "Easy SAM3 is unavailable on this platform"
    elif not _get_comfy_node_class(_DETECTOR_NODES):
        reason = "Impact Subpack is unavailable"
    elif not all(_get_comfy_node_class(names) for names in (SAM3_IMAGE_LOADER_NODES, SAM3_IMAGE_SEGMENTATION_NODES)):
        reason = "Easy SAM3 is unavailable"
    else:
        reason = None
    if reason:
        message = f"Eyes Detailer skipped: {reason}"
        log_event("fallback", component="Eyes Detailer", level="warning", message=message)
        report(message, 0, total)
        return images

    settings = settings if isinstance(settings, dict) else {}
    bbox_threshold = _bounded_setting(settings, "bbox_threshold", 0, 1)
    crop_factor = _bounded_setting(settings, "bbox_crop_factor", 1, 4)
    drop_size = _bounded_setting(settings, "drop_size", 1, 4096)
    report("Eyes Detailer: detecting eyes", 0, total)
    detector_name = ensure_runtime_model(
        "ultralytics", _EYE_DETECTOR, repo_id="MIUProject/VNCCS_v3.0",
        filename=f"models/ultralytics/{_EYE_DETECTOR}",
        revision="dea2b04d71ff0f654ba98a971392dd02957b431d",
        sha256="0d574fd6b4f5d5f1310294ae375059369f850e80ea7a628e98e6e2dae2963152",
    )
    detector = _call_registered_node(_DETECTOR_NODES, model_name=detector_name)[0]
    regions = []
    for index, image in enumerate(images.split(1)):
        detection = _detect_eye_crop(image, detector, bbox_threshold, crop_factor, drop_size)
        if detection is not None:
            region, crop = detection
            regions.append((index, region, crop))
    del detector
    if not regions:
        report("Eyes Detailer: no eye regions found", total, total)
        return images

    segment = VNCCSChromaKey()._run_sam3_image_masks
    segmentation = {"sam3_prompt": "eyes", "sam3_threshold": _bounded_setting(settings, "sam3_threshold", 0, 1)}
    if _find_sam3_model_file(_EYE_SAM3_MODEL):
        segmentation["sam3_model"] = _EYE_SAM3_MODEL
    blend_settings = {
        "min_overlap": _bounded_setting(settings, "min_mask_overlap", 0, 1),
        "feather": _bounded_setting(settings, "feather", -1, 64),
    }
    crops = [crop[..., :3] for _, _, crop in regions]
    masks = segment(crops, segmentation, stage="Eyes Detailer source")
    result = images.clone()
    fallback = []
    blended = 0
    for (index, (x1, y1, x2, y2), _), crop, candidates in zip(regions, crops, masks):
        mask = candidates.amax(dim=0, keepdim=True).to(crop)
        if not torch.any(mask >= 0.5):
            continue
        reference = torch.cat((crop, mask[..., None]), dim=-1)
        report(f"Eyes Detailer: redrawing eyes for image {index + 1}/{total}", index, total)
        draft = redraw(reference)
        target = result[index:index + 1, y1:y2, x1:x2]
        if draft.shape[-1] == 4 and _blend_eye_crop(
            target, mask, draft, draft[..., 3], use_draft_alpha=True, **blend_settings,
        ):
            blended += 1
        else:
            fallback.append((target, mask, draft))
    if not fallback and not blended:
        report("Eyes Detailer: no eye masks found", total, total)
        return images

    if fallback:
        report("Eyes Detailer: segmenting redrawn eyes", 0, total)
        draft_masks = segment([draft[..., :3] for _, _, draft in fallback], segmentation, stage="Eyes Detailer result")
        for (target, mask, draft), candidates in zip(fallback, draft_masks):
            blended += _blend_eye_crop(
                target, mask, draft, candidates.amax(dim=0, keepdim=True), **blend_settings,
            )
    report(f"Eyes Detailer: refined {blended}/{total} images", total, total)
    return result
