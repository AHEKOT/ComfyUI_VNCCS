"""Native MiniMax H3 Image generation and reference editing."""

from ..operation_logger import log_stage
from . import vnccs_control_center as cc
from .runtime_cleanup import inference_stage


DEFAULT_TARGET_SIZE = 16 * 1024
MAX_TARGET_SIZE = 32 * 1024

DEFAULTS = {
    "generation_mode": "minimaxh3",
    "diffusion_model_name": "minimax_h3_image_pruned_int8_convrot.safetensors",
    "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "clip_type": "minimax",
    "vae_name": "minimax_h3_image_vae_fp16.safetensors",
    "target_size": DEFAULT_TARGET_SIZE,
    "seed": 0,
    "steps": 6,
    "cfg": 1.0,
    "sampler": "euler",
    "scheduler": "simple",
    "turbo_enabled": False,
    "lora_stack": [],
}


def lucid_dreams_entry():
    config = cc._get_cc_config("MIUProject/VNCCS_v3.0")
    entry = cc._find_entry(config.get("lora", []), cc.H3_LUCID_DREAMS)
    if not entry:
        raise ValueError(f"{cc.H3_LUCID_DREAMS} is missing from Control Center.")
    return entry


@inference_stage()
def load_assets(settings):
    config = cc._get_cc_config("MIUProject/VNCCS_v3.0")

    def selected(section, category, field):
        name = settings[field].replace("\\", "/")
        for entry in config[section]:
            if cc._entry_kind(entry) == "minimaxh3" and cc._rel_within_folder(entry["local_path"]) == name:
                return entry
        return {"name": name, "kind": "minimaxh3", "local_path": f"models/{category}/{name}"}

    model = selected("models", "diffusion_models", "diffusion_model_name")
    clip = {**selected("clip", "text_encoders", "clip_name"), "clip_type": "minimax"}
    vae = selected("vae", "vae", "vae_name")
    return cc._load_model_block(
        model, "unet", {}, {"clip": [clip], "vae": [vae]}, [clip["name"]], vae["name"],
    )


def encode(clip, vae, prompt, width, height, images=()):
    from .character_generator import _call_comfy_node

    references = {f"image_{i}": image for i, image in enumerate(images, start=1) if image is not None}
    return _call_comfy_node(
        "MiniMaxH3ImageConditioning", clip=clip, vae=vae, prompt=prompt,
        width=width, height=height, images=references,
    )


def sample(model, positive, latent, sampler):
    from .character_generator import _call_comfy_node

    log_stage("sampling", **sampler)
    return _call_comfy_node(
        "KSampler", model=model, positive=positive, negative=positive, latent_image=latent, **sampler,
    )[0]


def decode(vae, samples):
    from .character_generator import _call_comfy_node

    log_stage("decoding")
    return _call_comfy_node("VAEDecode", vae=vae, samples=samples)[0].detach().cpu()


def generate_character(model, clip, vae, prompt, settings, width, height):
    path, installed = cc._model_file_for_load(lucid_dreams_entry(), "loras")
    if not installed:
        raise FileNotFoundError(f"{cc.H3_LUCID_DREAMS} is not installed.")
    model = cc._apply_lora_standard(model, None, path, 1.0)[0]
    positive, latent = encode(clip, vae, prompt, width, height)
    sampler = {
        "seed": int(settings["seed"]), "steps": int(settings["steps"]), "cfg": float(settings["cfg"]),
        "sampler_name": settings["sampler"], "scheduler": settings["scheduler"], "denoise": 1.0,
    }
    return decode(vae, sample(model, positive, latent, sampler))
