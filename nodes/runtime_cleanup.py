"""ComfyUI executor boundaries for inference performed inside VNCCS nodes."""

import inspect
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from threading import RLock


_stage_depth = ContextVar("vnccs_inference_stage_depth", default=0)
# ponytail: one lock for shared ComfyUI model/allocator state; split only if the runtime isolates that state.
inference_lock = RLock()


class NodeUnavailable(RuntimeError):
    """An optional runtime capability is missing before execution starts."""


def _node_context(node_id):
    if node_id is None:
        return nullcontext()
    try:
        from comfy_execution.utils import CurrentNodeContext, get_executing_context
    except ImportError:
        return nullcontext()
    if get_executing_context() is not None:
        return nullcontext()
    return CurrentNodeContext(prompt_id="", node_id=str(node_id))


def invoke_node(cls, name, inputs, *, strict=False, methods=(), node_id=None):
    """Bind the supported arguments once. Never repeat inference after a node raises."""
    if cls is None:
        raise NodeUnavailable(f"Required node '{name}' is not available")
    if strict and hasattr(cls, "PREPARE_CLASS_CLONE"):
        cls = cls.PREPARE_CLASS_CLONE(None)
    instance = cls()
    candidates = (getattr(cls, "FUNCTION", None), *methods, "execute", "process", "process_image",
                  "load_model", "loadmodel", "load", "sample", "decode")
    method = next((getattr(instance, attr) for attr in candidates if attr and callable(getattr(instance, attr, None))), None)
    if method is None:
        raise NodeUnavailable(f"Node '{name}' has no callable FUNCTION")
    return call_node_method(method, name, inputs, strict=strict, node_id=node_id)


def call_node_method(method, name, inputs, *, strict=False, node_id=None):
    signature = inspect.signature(method)
    if not strict and not any(p.kind == p.VAR_KEYWORD for p in signature.parameters.values()):
        if "resolution_steps" in inputs and "resolution_steps" not in signature.parameters:
            from ..operation_logger import log_event
            log_event("unsupported_option", component=name, level="warning", option="resolution_steps")
        inputs = {key: value for key, value in inputs.items() if key in signature.parameters}
    try:
        signature.bind(**inputs)
    except TypeError as error:
        raise NodeUnavailable(f"Required node '{name}' has an incompatible interface: {error}") from error
    with _node_context(node_id):
        result = method(**inputs)
    return node_outputs(result)


def node_outputs(result):
    if type(result).__name__ == "NodeOutput" and hasattr(result, "result"):
        if getattr(result, "block_execution", None):
            raise RuntimeError(str(result.block_execution))
        result = result.result
    return result if isinstance(result, tuple) else (result,)


def cleanup_runtime():
    """Release executor-owned resources without unloading reusable model weights."""
    try:
        import comfy.memory_management as memory_management
        import comfy.model_management as model_management
        import comfy.model_prefetch as model_prefetch
        import comfy_aimdo.model_vbar as model_vbar
    except ImportError:
        return  # Older ComfyUI versions do not use the dynamic allocator.
    if not getattr(memory_management, "aimdo_enabled", False):
        return
    model_prefetch.cleanup_prefetch_queues()
    model_management.reset_cast_buffers()
    model_vbar.vbars_reset_watermark_limits()


@contextmanager
def inference_stage():
    """Clean up after a synchronous stage, including failure and nested calls."""
    with inference_lock:
        depth = _stage_depth.get()
        token = _stage_depth.set(depth + 1)
        try:
            yield
        finally:
            _stage_depth.reset(token)
            if depth == 0:
                cleanup_runtime()
