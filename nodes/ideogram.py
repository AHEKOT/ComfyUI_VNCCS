"""Shared Ideogram 4.6 loading, prompt rewriting and RGBA inference."""

import comfy.sd

from ..operation_logger import log_event, log_prompts, log_stage
from ..utils import basename_agnostic
from . import vnccs_control_center as cc
from .runtime_cleanup import inference_stage
from .runtime_model_download import ensure_runtime_model


RGBA_LORA_NAME = "VNCCS RGBA Ideogram 4.6"
MAGIC_LORA_NAME = "Ideogram 4.6 Magic Prompt"
CATALOG = "MIUProject/VNCCS_v3.0"
DEFAULTS = {
    "generation_mode": "ideogram4.6",
    "diffusion_model_name": "ideogram_4.6_int8_convrot.safetensors",
    "clip_name": "qwen3vl_8b_int8_convrot.safetensors",
    "clip_type": "ideogram4",
    "vae_name": "flux2-klein-rgba-vae.safetensors",
    "target_size": 1024,
    "seed": 0,
    "steps": 12,
    "cfg": 1.0,
    "sampler": "euler",
    "scheduler": "ideogram4",
    "turbo_enabled": False,
    "qi2_prompt_enhancement": True,
    "lora_stack": [],
}


def managed_loras(config=None):
    if config is None:
        config = cc._apply_active_installed_paths(cc._get_cc_config(CATALOG))
    return {item["name"]: item for item in config.get("lora", [])
            if cc._entry_kind(item) == "ideogram4.6" and not item.get("custom")}


def _installed_lora_path(name, config=None):
    entry = managed_loras(config).get(name)
    if not entry:
        raise FileNotFoundError(f"LoRA not found in Control Center: {name}")
    path, installed = cc._find_model_on_disk(entry["local_path"])
    if not installed:
        raise FileNotFoundError(f"LoRA '{name}' is not installed. Install it in Control Center.")
    return path


def ensure_ideogram_asset(category, filename):
    """Resolve an installed file or install its pinned Control Center entry."""
    section = {"diffusion_models": "models", "text_encoders": "clip", "vae": "vae"}[category]
    config = cc._get_cc_config(CATALOG)
    entry = next((item for item in config[section]
                  if cc._entry_kind(item) == "ideogram4.6" and not item.get("custom")
                  and filename.replace("\\", "/") in {
                      cc._rel_within_folder(item["local_path"]), basename_agnostic(item["local_path"])
                  }), None)
    if entry is None:
        raise FileNotFoundError(f"Ideogram 4.6 file not found in {category}: {filename}")
    path, installed = cc._find_model_on_disk(entry["local_path"])
    if installed:
        return path
    try:
        ensure_runtime_model(
            category, cc._rel_within_folder(entry["local_path"]),
            repo_id=entry["hf_repo"], filename=entry["hf_path"],
            revision=entry["revision"], sha256=entry["sha256"],
        )
    except Exception as exc:
        gated = cc._ideogram_access_error(entry, exc)
        if gated:
            raise RuntimeError(gated) from exc
        if getattr(getattr(exc, "response", None), "status_code", None) in {401, 403}:
            raise RuntimeError(
                f"Hugging Face restricted access to {entry['hf_repo']}/{entry['hf_path']}. "
                f"VNCCS needs an authorized local copy at {entry['local_path']}."
            ) from exc
        raise
    path, installed = cc._find_model_on_disk(entry["local_path"])
    if not installed:
        raise FileNotFoundError(f"Could not locate {entry['local_path']} after download.")
    return path


def apply_rgba(model, config=None):
    path = _installed_lora_path(RGBA_LORA_NAME, config)
    return cc._apply_lora_standard(model, None, path, 1.0)[0]


@inference_stage()
def load_assets(settings):
    """Use the same model cache and four-channel VAE as Control Center."""
    def entry(key, category):
        name = settings.get(key) or DEFAULTS[key]
        return {"name": name, "kind": "Ideogram4.6", "local_path": f"models/{category}/{name}"}

    unet = entry("diffusion_model_name", "diffusion_models")
    clip_entry = {**entry("clip_name", "text_encoders"), "clip_type": "ideogram4"}
    vae_entry = entry("vae_name", "vae")
    model, clip, vae = cc._load_model_block(
        unet, "unet", {}, {"clip": [clip_entry], "vae": [vae_entry]},
        [clip_entry["name"]], vae_entry["name"],
    )
    return apply_rgba(model), clip, vae


def _references(images):
    for image in images:
        if image is None:
            continue
        if image.ndim == 3:
            image = image.unsqueeze(0)
        if image.ndim != 4 or image.shape[-1] not in (3, 4) or not image.numel():
            raise ValueError("Ideogram 4.6 requires non-empty RGB or RGBA references.")
        yield image


@inference_stage()
def magic_prompt(clip, prompt, width, height, images=()):
    import torch
    from .character_generator import _call_comfy_node, _qi2_reference_image

    with torch.inference_mode():
        log_prompts("Magic Prompt input", user=prompt)
        path = _installed_lora_path(MAGIC_LORA_NAME)
        weights, _ = cc._load_lora_file(path)
        _, writer = comfy.sd.load_lora_for_models(None, clip, weights, 0.0, 1.0)
        log_event("lora_applied", component="Ideogram", model=basename_agnostic(path),
                  strength=0.0, clip_strength=1.0)
        # Qwen3-VL's JPEG preprocessing accepts RGB. The VAE still gets native alpha.
        references = {f"image{i}": _qi2_reference_image(image)
                      for i, image in enumerate(_references(images), start=1)}
        options = dict(seed=42, max_length=8192, temperature=0.7, top_k=20, top_p=0.8)
        log_stage("magic_prompt", component="Ideogram", references=len(references), **options)
        rewritten = _call_comfy_node(
            "Ideogram46MagicPrompt", clip=writer, prompt=prompt, width=width, height=height,
            images=references, **options,
        )[0]
        log_prompts("Magic Prompt result", positive=rewritten)
        return rewritten


@inference_stage()
def generate(model, clip, vae, prompt, width, height, seed, steps=12, sampler_name="euler",
             images=(), *, snapback=True):
    import torch
    from .character_generator import _call_comfy_node

    with torch.inference_mode():
        width, height = (max(32, round(d / 32) * 32) for d in (width, height))
        log_prompts("Ideogram 4.6 final prompt", positive=prompt)
        positive = _call_comfy_node("CLIPTextEncode", clip=clip, text=prompt)[0]
        references = {f"image{i}": image for i, image in enumerate(_references(images))}
        if references:
            source = references["image0"]
            if source.shape[1:3] != (height, width):
                source = _call_comfy_node(
                    "ImageScale", image=source, width=width, height=height,
                    upscale_method="lanczos", crop="disabled",
                )[0]
                references["image0"] = source
            # The first reference determines the sampling canvas. Keep VNCCS's
            # selected pixel count when scaling additional references.
            positive, _, latent = _call_comfy_node(
                "ReferenceMultiLatent", positive=positive, vae=vae, images=references,
                resolution={"resolution": "resize", "megapixels": width * height / (1024 ** 2)},
            )
        else:
            latent = _call_comfy_node("EmptyFlux2LatentImage", width=width, height=height, batch_size=1)[0]
        schedule = dict(mu=1.25, std=2.25, alpha=0.25)
        sigmas = _call_comfy_node(
            "Ideogram4Scheduler", steps=steps, width=width, height=height, **schedule,
        )[0]
        noise = _call_comfy_node("RandomNoise", noise_seed=seed)[0]
        guider = _call_comfy_node("BasicGuider", model=model, conditioning=positive)[0]
        sampler = _call_comfy_node("KSamplerSelect", sampler_name=sampler_name)[0]
        log_stage("sampling", component="Ideogram", width=width, height=height, steps=steps,
                  sampler=sampler_name, seed=seed, scheduler="Ideogram4", **schedule,
                  references=len(references), snapback=bool(references and snapback))
        samples = _call_comfy_node(
            "SamplerCustomAdvanced", noise=noise, guider=guider, sampler=sampler,
            sigmas=sigmas, latent_image=latent,
        )[0]
        decoded = _call_comfy_node("VAEDecode", vae=vae, samples=samples)[0]
        if decoded.shape[-1] != 4:
            raise RuntimeError("Ideogram 4.6 requires the four-channel VNCCS RGBA VAE.")
        log_event("decoded", component="Ideogram", format="RGBA", width=decoded.shape[2], height=decoded.shape[1])
        if references and snapback:
            # Snapback uses LAB color matching, which accepts exactly three channels.
            rgb = _call_comfy_node(
                "Ideogram46Snapback", image=decoded[..., :3], reference=source[..., :3],
                change_threshold=15.0, blur=8.0, feather=60.0, shade_match=True,
            )[0]
            decoded = torch.cat((rgb, decoded[..., 3:4]), dim=-1)
        return decoded
