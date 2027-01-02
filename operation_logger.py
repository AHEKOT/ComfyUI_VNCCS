"""Human-readable VNCCS console messages with structured LogRecord.vnccs diagnostics."""

from contextvars import ContextVar
from functools import wraps
import inspect
import json
import logging
import re
import time
import uuid


logger = logging.getLogger("VNCCS")
if logger.level == logging.NOTSET:
    logger.setLevel(logging.INFO)
_current_operation = ContextVar("vnccs_log_operation", default=None)


_pipe_assets = ContextVar("vnccs_pipe_assets", default=None)
_NODE_NAMES = {
    "Creator": "Character Creator V2", "Cloner": "Character Cloner",
    "CloneGenerator": "Character Clone Generator", "StylePreview": "Style Preview Test",
    "QwenVL": "Qwen VL", "QwenEncoder": "QWEN Encoder", "CGCreator": "CG Creator",
    "ImageProcessing": "Chroma Key", "Ideogram": "Ideogram 4.6",
}
_LABELS = {
    "cfg": "CFG", "vae": "VAE", "resolution_mp": "Resolution scale", "megapixels": "Resolution scale",
    "cache_dtype": "Cache precision", "cache_device": "Cache device", "magic_prompt": "Magic Prompt",
    "sampler_name": "Sampler", "max_length": "Max tokens", "loras": "LoRAs", "lora": "LoRA",
    "lora_skipped": "LoRA skipped", "clip_type": "CLIP type", "top_p": "Top P", "top_k": "Top K",
    "sampling": "Generation started", "sampling the character image": "Generation started",
    "std": "Standard deviation", "clip": "CLIP",
    "load_pipeline": "Pipeline loading", "download_asset": "Download", "generate": "Generation",
    "reconstruct": "Reconstruction", "prepare_tasks": "Task preparation", "import_reference": "Reference import",
    "free_vram_gib": "Free VRAM (GiB)", "gpu_limit": "GPU limit", "ram_limit": "RAM limit",
    "dtype": "Precision", "low_vram": "Low VRAM mode", "cpu_offload": "CPU offload",
    "TextEncodeQwenImage21": "Qwen Image 2.1 final prompt",
    "MiniMaxH3ImageConditioning": "MiniMax H3 Image final prompt",
}
_DIAGNOSTICS = {"component", "operation", "action", "node_id", "event", "context", "status",
                "stage", "current", "total", "message", "error", "error_type", "http_status",
                "request_id", "job_id", "rgb_sha256", "settings", "duration_s", "progress"}
_TEXT_EVENTS = {"prompts", "text_generation_input", "text_generation_output", "conditioning", "wizard_output"}
_TEXT_FIELDS = {"positive", "negative", "system", "user", "prompt", "system_prompt", "negative_prompt", "output"}


def _label(key):
    key = str(key)
    text = key.replace("_", " ")
    return _LABELS.get(key, text[:1].upper() + text[1:])


def _node_name(component):
    if " " in component:
        return component
    return _NODE_NAMES.get(component) or re.sub(r"(?<=[a-z])(?=[A-Z])", " ", component)


def _value(key, value):
    if isinstance(value, bool):
        return "On" if value else "Off"
    if key in {"resolution_mp", "megapixels"} and isinstance(value, (float, int)):
        return f"{value:.2f}".rstrip("0").rstrip(".") + " MP"
    if key == "bytes" and isinstance(value, (float, int)):
        return f"{value / (1024 ** 2):.1f} MB"
    if isinstance(value, (tuple, list)):
        return ", ".join(map(str, value)) or "None"
    return str(value).replace("\r", " ").replace("\n", " ")


def _details(fields):
    parts = []
    for key, value in fields.items():
        if key in _DIAGNOSTICS or (key in _TEXT_FIELDS and fields.get("event") in _TEXT_EVENTS) or isinstance(value, dict):
            continue
        if key == "width" and "height" in fields:
            parts.append(f"Resolution: {value} x {fields['height']}")
        elif key == "height" and "width" in fields:
            continue
        else:
            parts.append(f"{_label(key)}: {_value(key, value)}")
    return "  |  ".join(parts)


def _asset(event, fields):
    model = fields.get("model") or fields.get("path") or "Unknown"
    if event == "lora_applied":
        strength = fields.get("strength", fields.get("strength_model"))
        result = f"LoRA: {model}  |  Model weight: {strength}"
        if "clip_strength" in fields:
            result += f"  |  CLIP weight: {fields['clip_strength']}"
        return result
    result = f"{fields.get('role', 'Model')}: {model}"
    for key in ("loader", "precision", "device", "clip_type"):
        if fields.get(key) is not None:
            result += f"  |  {_label(key)}: {fields[key]}"
    return result


def record_pipe_assets(callback):
    """Carry only confirmed asset descriptions across cached pipe executions."""
    @wraps(callback)
    def build(*args, **kwargs):
        assets = []
        token = _pipe_assets.set(assets)
        try:
            result = callback(*args, **kwargs)
            pipe = result[0] if isinstance(result, tuple) else result
            pipe._vnccs_assets = tuple(assets)
            return result
        finally:
            _pipe_assets.reset(token)
    return build


def log_pipe_assets(pipe):
    """Describe the incoming pipe once per job, without guessing which optional LoRAs ran."""
    context = _current_operation.get()
    assets = getattr(pipe, "_vnccs_assets", ())
    if not assets:
        entry = getattr(pipe, "model_entry", None) or {}
        name = entry.get("name") if isinstance(entry, dict) else None
        assets = (name or "External model, CLIP and VAE",)
    if context is not None:
        if context.get("reported_assets") == assets:
            return
        context["reported_assets"] = assets
    log_event("pipe_assets", context="Using pipeline", display_text="\n".join(assets))


def _report(event, fields, display_text):
    action = _label(fields.get("action", "Operation"))
    stage = fields.get("stage")
    message = fields.get("message")
    elapsed = f" in {fields['duration_s']:.2f}s" if "duration_s" in fields else ""
    if display_text:
        details = _details(fields) if event == "conditioning" else ""
        return "\n".join(filter(None, [_label(fields.get("context") or event), details, display_text]))
    if event == "started":
        return "Preparing generation" if fields.get("action") == "generate" else f"{action} started"
    if event == "completed":
        return f"{action} completed{elapsed}"
    if event == "failed":
        reason = fields.get("error") or fields.get("error_type") or f"HTTP {fields.get('http_status')}"
        where = f" during {str(stage).replace('_', ' ')}" if stage else ""
        return f"{action} failed{where}. {reason}"
    if event in {"model_loaded", "lora_applied"}:
        prefix = "Applied" if event == "lora_applied" else "Reused cached" if fields.get("cache") == "hit" else "Loaded"
        return f"{prefix} {_asset(event, fields)}"
    if event in _TEXT_EVENTS:
        blocks = [f"{_label(key) if 'prompt' in key or key == 'output' else _label(key) + ' prompt'}:\n{value}"
                  for key, value in fields.items() if key in _TEXT_FIELDS]
        return "\n".join(filter(None, [_label(fields.get("context") or event), _details(fields), *blocks]))
    if event in {"stage", "background_stage"}:
        title = message or _label(stage)
        if fields.get("status") == "done":
            title = (message or ("Generation completed" if stage == "sampling" else f"{_label(stage)} completed")) + elapsed
        if fields.get("total") and "current" in fields:
            title += f" ({fields['current']}/{fields['total']})"
    elif message:
        parts = [str(message)]
        for key in ("path", "error"):
            value = fields.get(key)
            if value and str(value) not in str(message):
                parts.append(str(value))
        return "  |  ".join(parts)
    elif event == "preview_cache":
        title = "Reusing cached preview" if fields.get("cache") == "hit" else "Generating a new preview"
        fields = {k: v for k, v in fields.items() if k != "cache"}
    else:
        title = _label(fields.get("context") or event) + elapsed
    parts = [title, _details(fields), fields.get("error")]
    return "  |  ".join(str(part) for part in parts if part)


def log_event(event, *, component=None, level="info", exc_info=False, truncate=True, display_text=None, **fields):
    """Present resolved values to the user and retain correlation metadata for handlers."""
    context = _current_operation.get() or {}
    if event in {"model_loaded", "lora_applied"} and _pipe_assets.get() is not None:
        _pipe_assets.get().append(_asset(event, fields))
    severity = getattr(logging, level.upper())
    debug = logger.isEnabledFor(logging.DEBUG)
    if severity == logging.INFO and (event in {"lora_deferred", "queued", "text_encoder"} or
            (event == "pipeline_settings" and context) or
            event == "stage" and (fields.get("status") == "waiting" or fields.get("stage") in {
                "loading_text_encoder", "loading_vae", "loading_models", "creating the generation latent",
                "encoding the character prompt", "sampling the character image", "parsing_description",
            })):
        severity = logging.DEBUG
    if not logger.isEnabledFor(severity):
        return
    if context and event == "stage" and fields.get("stage") == "sampling":
        context.pop("last_prompts", None)
    if context and event == "prompts":
        # A wizard, variant or rewriter can report the exact text passed on to an encoder.
        prompts = {key: value for key, value in fields.items() if key in _TEXT_FIELDS and value}
        if prompts and context.get("last_prompts") == prompts and "variant_id" not in fields:
            return
        context["last_prompts"] = prompts
    if not debug:
        if event == "generation_settings":
            fields.pop("settings", None)
        if event in _TEXT_EVENTS and ("system" in fields or "system_prompt" in fields):
            fields.pop("system", None)
            fields.pop("system_prompt", None)
            display_text = None
    values = {key: context[key] for key in ("component", "operation", "action", "node_id") if key in context}
    if component is not None:
        values["component"] = component
    values.update(event=event, **fields)
    structured = {}
    for key, value in values.items():
        if value is None:
            continue
        if truncate and event not in _TEXT_EVENTS and isinstance(value, str) and len(value) > 240:
            value = value[:237] + "..."
        structured[key] = value
    owner = context.get("component") or component or "Generation"
    message = f"[VNCCS] {_node_name(owner)} | {_report(event, structured, display_text)}"
    logger.log(severity, message, extra={"vnccs": structured},
               exc_info=True if exc_info and (not truncate or debug) else None)


def log_stage(stage, status="running", *, current=None, total=None, **fields):
    """Log transitions and quarter milestones, never every image or poll."""
    context = _current_operation.get()
    elapsed = None
    if context is not None:
        if status == "error":
            return  # The operation boundary reports the exception once.
        context["stage"] = stage
        now = time.perf_counter()
        bucket = min(3, int(4 * current / total)) if current is not None and total and total > 0 else 0
        previous = context["stages"].get(stage)
        if previous and previous[:2] == (status, bucket) and not (stage == "sampling" and "seed" in fields):
            return
        started = previous[2] if previous and previous[0] != "done" else now
        context["stages"][stage] = (status, bucket, started)
        if status == "done":
            elapsed = round(now - started, 2)
    log_event("stage", stage=stage, status=status, current=current, total=total,
              duration_s=elapsed, level="error" if status == "error" else "info", **fields)


def log_prompts(context, *, component=None, **prompts):
    """Show full model prompts, keeping internal system templates at DEBUG."""
    prompts = {role: text for role, text in prompts.items() if text is not None}
    operation = _current_operation.get()
    component = (operation or {}).get("component", component or "Generation")
    log_event("prompts", component=component, context=context, truncate=False,
              display_text="\n\n".join(f"{role.capitalize()} prompt:\n{text}" for role, text in prompts.items()),
              **prompts)


def logged_operation(component, action):
    """Keep synchronous jobs correlated, including nested jobs and failures."""
    def decorate(callback):
        signature = inspect.signature(callback)

        @wraps(callback)
        def perform(*args, **kwargs):
            arguments = signature.bind_partial(*args, **kwargs).arguments
            node_id = arguments.get("unique_id")
            payload = arguments.get("post", arguments.get("data"))
            if node_id is None and isinstance(payload, dict):
                node_id = payload.get("node_id")
            if isinstance(node_id, (list, tuple)) and len(node_id) == 1:
                node_id = node_id[0]
            owner = component
            if component == "CharacterGenerator" and getattr(arguments.get("self"), "_generator_type", "") == "VNCCS_AdditionalPosesGenerator":
                owner = "AdditionalPosesGenerator"
            context = {"component": owner, "operation": uuid.uuid4().hex[:8],
                       "action": action, "node_id": node_id, "stages": {}}
            token = _current_operation.set(context)
            started = time.perf_counter()
            log_event("started")
            try:
                result = callback(*args, **kwargs)
                status = getattr(result, "status", None)
                failed = isinstance(status, int) and status >= 400
                error = None
                if failed:
                    try:
                        body = json.loads(getattr(result, "text", "") or "{}")
                        error = body.get("message") or body.get("error") if isinstance(body, dict) else None
                    except (ValueError, TypeError):
                        error = getattr(result, "text", None)
                log_event("failed" if failed else "completed", level="error" if failed else "info",
                          http_status=status, error=error, duration_s=round(time.perf_counter() - started, 2))
                return result
            except Exception as error:
                log_event("failed", level="error", stage=context.get("stage"),
                          error_type=type(error).__name__, error=str(error), exc_info=True,
                          duration_s=round(time.perf_counter() - started, 2))
                raise
            finally:
                _current_operation.reset(token)

        return perform
    return decorate
