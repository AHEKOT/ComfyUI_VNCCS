"""Flux Klein conditioning encoder assembled from native ComfyUI nodes."""

from .runtime_cleanup import invoke_node
from ..operation_logger import log_event, log_prompts

try:
    import nodes as comfy_nodes
except Exception:  # pragma: no cover - only used outside ComfyUI
    comfy_nodes = None


def _call_comfy_node(class_name, **kwargs):
    mappings = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", {}) if comfy_nodes else {}
    return invoke_node(mappings.get(class_name), class_name, kwargs,
                       methods=("encode", "upscale", "zero_out", "append", "generate", "get_size"))


def _image_dimensions(image, multiple=1):
    shape = getattr(image, "shape", None)
    if shape is None or len(shape) < 3:
        raise RuntimeError("Scaled reference image has no valid B,H,W,C shape.")
    height = int(shape[-3])
    width = int(shape[-2])
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Scaled reference image has invalid dimensions: {width}x{height}.")
    width, height = width // multiple * multiple, height // multiple * multiple
    if width == 0 or height == 0:
        raise ValueError(f"Scaled reference image must be at least {multiple} pixels on each side.")
    return width, height


class VNCCS_Flux_Klein_Encoder:
    UPSCALE_METHODS = ["lanczos", "bicubic", "area", "bilinear", "nearest-exact"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP", {"tooltip": "Flux Klein text encoder."}),
                "prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "dynamicPrompts": True,
                        "tooltip": "Positive Flux Klein prompt.",
                    },
                ),
                "vae": ("VAE", {"tooltip": "Flux 2 VAE used for reference images."}),
            },
            "optional": {
                "image1": ("IMAGE", {"tooltip": "First optional reference image."}),
                "image2": ("IMAGE", {"tooltip": "Second optional reference image."}),
                "image3": ("IMAGE", {"tooltip": "Third optional reference image."}),
                "upscale_method": (
                    cls.UPSCALE_METHODS,
                    {"default": "lanczos", "tooltip": "Scaling method for sizing the output latent."},
                ),
                "megapixels": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.01,
                        "max": 16.0,
                        "step": 0.01,
                        "tooltip": "Output latent area at the first reference's aspect ratio. References keep their own sizes.",
                    },
                ),
                "resolution_steps": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 256,
                        "step": 1,
                        "tooltip": "Resolution step passed to Scale Image to Total Pixels.",
                    },
                ),
                "empty_width": (
                    "INT",
                    {
                        "default": 1024,
                        "min": 16,
                        "max": 16384,
                        "step": 16,
                        "tooltip": "Latent width used only when no reference image is connected.",
                    },
                ),
                "empty_height": (
                    "INT",
                    {
                        "default": 1024,
                        "min": 16,
                        "max": 16384,
                        "step": 16,
                        "tooltip": "Latent height used only when no reference image is connected.",
                    },
                ),
                "batch_size": (
                    "INT",
                    {"default": 1, "min": 1, "max": 4096, "step": 1},
                ),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "LATENT")
    RETURN_NAMES = ("positive", "negative", "latent")
    FUNCTION = "encode"
    CATEGORY = "VNCCS/encoding"
    DESCRIPTION = (
        "Builds Flux Klein text and optional reference-image conditioning "
        "with native ComfyUI nodes."
    )

    def encode(
        self,
        clip,
        prompt,
        vae,
        image1=None,
        image2=None,
        image3=None,
        upscale_method="lanczos",
        megapixels=1.0,
        resolution_steps=1,
        empty_width=1024,
        empty_height=1024,
        batch_size=1,
        align_image1=False,
    ):
        log_prompts("Flux Klein conditioning", component="Flux Klein Encoder", positive=prompt)
        positive = _call_comfy_node("CLIPTextEncode", clip=clip, text=prompt)[0]
        negative = _call_comfy_node("ConditioningZeroOut", conditioning=positive)[0]

        conditioned = positive
        references = [image for image in (image1, image2, image3) if image is not None]
        for image in references:
            latent = _call_comfy_node("VAEEncode", pixels=image, vae=vae)[0]
            conditioned = _call_comfy_node(
                "ReferenceLatent",
                conditioning=conditioned,
                latent=latent,
            )[0]
        width = int(empty_width)
        height = int(empty_height)
        if references:
            # Only the empty latent uses the scaled dimensions.
            width, height = _image_dimensions(_call_comfy_node(
                "ImageScaleToTotalPixels", image=references[0], upscale_method=upscale_method,
                megapixels=float(megapixels), resolution_steps=int(resolution_steps),
            )[0], multiple=32 if align_image1 else 1)

        log_event("encoder_resolution", component="Flux Klein Encoder", encoder="Flux Klein",
                  megapixels=megapixels if references else None,
                  width=width, height=height, batch_size=batch_size)
        latent = _call_comfy_node(
            "EmptyFlux2LatentImage",
            width=width,
            height=height,
            batch_size=int(batch_size),
        )[0]
        return conditioned, negative, latent


NODE_CLASS_MAPPINGS = {
    "VNCCS_Flux_Klein_Encoder": VNCCS_Flux_Klein_Encoder,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VNCCS_Flux_Klein_Encoder": "VNCCS Flux Klein Encoder",
}
