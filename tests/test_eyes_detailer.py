import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from nodes import character_generator as cg
from nodes import eyes_detailer as eyes


@pytest.mark.parametrize("saved,expected", [
    ({"bbox_crop_factor": 1.25}, 1.0),
    ({"bbox_crop_factor": 1.5}, 1.5),
    ({"bbox_crop_factor": 1.25, "settings_version": 2}, 1.25),
])
def test_saved_eyes_settings_migrate_only_the_old_crop_default(saved, expected):
    saved = {**saved, "sam3_threshold": 0.62, "enabled": False}
    settings = cg.VNCCS_CharacterGenerator()._settings(json.dumps({"eyes_detailer": saved}))
    assert settings["eyes_detailer"]["bbox_crop_factor"] == expected
    assert settings["eyes_detailer"]["settings_version"] == 2
    assert settings["eyes_detailer"]["sam3_threshold"] == 0.62
    assert settings["eyes_detailer"]["enabled"] is False


@pytest.mark.parametrize("channels,feather", [(3, -1), (4, 0)])
def test_eye_detailer_aligns_and_blends_only_matching_eyes(monkeypatch, channels, feather):
    images = torch.full((3, 23, 37, 4), 0.2)
    images[..., 3] = 0.7
    original = images.clone()
    region = (5, 7, 26, 16)
    detected = SimpleNamespace(crop_region=region, confidence=0.91)
    detections = iter([[detected], [], [detected]])
    def detect(image, threshold, dilation, crop_factor, drop_size):
        assert (threshold, dilation, crop_factor, drop_size) == (0.62, 0, 1.5, 14)
        assert torch.equal(image, original[:1, ..., :3])
        return (23, 37), next(detections)

    detector = SimpleNamespace(detect=detect)
    monkeypatch.setattr(eyes, "_sam3_recovery_runtime_supported", lambda: True)
    monkeypatch.setattr(eyes, "_get_comfy_node_class", lambda names: True)
    monkeypatch.setattr(eyes, "ensure_runtime_model", lambda category, name, **source: name)
    monkeypatch.setattr(eyes, "_call_registered_node", lambda *args, **kwargs: (detector,))

    source_mask = torch.zeros(1, 9, 21)
    source_mask[:, 1:5, 2:7] = 1
    source_mask[:, 3:8, 14:19] = 1
    enlarged_mask = source_mask.repeat_interleave(3, -2).repeat_interleave(3, -1)

    def segment(self, batch, settings, *, stage):
        assert len(batch) == 2
        assert settings["sam3_prompt"] == "eyes"
        assert settings["sam3_threshold"] == 0.55
        if stage.endswith("source"):
            assert all(image.shape == (1, 9, 21, 3) for image in batch)
            return [source_mask, source_mask]
        assert all(image.shape == (1, 27, 63, 3) for image in batch)
        return [enlarged_mask, enlarged_mask.roll(3, dims=2)]

    def redraw(reference):
        assert reference.shape == (1, 9, 21, 4)
        assert torch.equal(reference[..., :3], original[:1, 7:16, 5:26, :3])
        assert torch.equal(reference[..., 3], source_mask)
        draft = torch.ones(1, 27, 63, channels)
        draft[..., :3] = torch.where(enlarged_mask[..., None] > 0, 0.8, 0.0)
        return draft

    monkeypatch.setattr(eyes.VNCCSChromaKey, "_run_sam3_image_masks", segment)
    result = eyes.run_eyes_detailer(images, redraw, lambda *args: None, settings={
        "bbox_threshold": 0.62, "bbox_crop_factor": 1.5, "drop_size": 14,
        "sam3_threshold": 0.55, "min_mask_overlap": 0.8, "feather": feather,
    })

    full_mask = torch.zeros(23, 37, dtype=torch.bool)
    full_mask[7:16, 5:26] = source_mask[0].bool()
    assert torch.equal(images, original)
    assert torch.equal(result[..., 3], original[..., 3])
    assert torch.equal(result[1:], original[1:])
    assert torch.equal(result[0, ~full_mask], original[0, ~full_mask])
    edge = result[0, 8, 7, 0].item()
    if feather == 0:
        assert edge == pytest.approx(0.8)
    else:
        assert 0.2 < edge < 0.8
    assert result[0, 10, 9, 0].item() == pytest.approx(0.8)


def test_eye_detailer_uses_correct_soft_alpha_without_segmenting_the_render(monkeypatch):
    images = torch.full((1, 18, 27, 4), 0.2)
    images[..., 3] = 0.7
    detected = SimpleNamespace(crop_region=(3, 5, 24, 14), confidence=0.91)
    def detect(image, threshold, dilation, crop_factor, drop_size):
        assert (threshold, dilation, crop_factor, drop_size) == (0.5, 0, 1.0, 10)
        return (18, 27), [detected]

    detector = SimpleNamespace(detect=detect)
    monkeypatch.setattr(eyes, "_sam3_recovery_runtime_supported", lambda: True)
    monkeypatch.setattr(eyes, "_get_comfy_node_class", lambda names: True)
    monkeypatch.setattr(eyes, "ensure_runtime_model", lambda category, name, **source: name)
    monkeypatch.setattr(eyes, "_call_registered_node", lambda *args, **kwargs: (detector,))
    monkeypatch.setattr(eyes, "_find_sam3_model_file", lambda name: name if name == "sam3.pt" else None)

    source_mask = torch.zeros(1, 9, 21)
    source_mask[:, 1:8, 2:19] = 1
    enlarged_alpha = source_mask.repeat_interleave(3, -2).repeat_interleave(3, -1) * 0.75
    # One high-res background pixel inside the downsample footprint must not tint the eye.
    enlarged_alpha[:, 12, 30] = 0
    draft = torch.zeros(1, 27, 63, 4)
    draft[..., 0] = (enlarged_alpha == 0).float()
    draft[..., 1] = (enlarged_alpha > 0).float()
    draft[..., 3] = enlarged_alpha

    def segment(self, batch, settings, *, stage):
        assert stage == "Eyes Detailer source"
        assert settings["sam3_model"] == "sam3.pt"
        return [source_mask]

    monkeypatch.setattr(eyes.VNCCSChromaKey, "_run_sam3_image_masks", segment)
    result = eyes.run_eyes_detailer(images, lambda reference: draft, lambda *args: None)
    # Source (0.2, 0.2, 0.2) blends with pure green by alpha 0.75 * 8/9.
    assert result[0, 9, 13].tolist() == pytest.approx([1 / 15, 11 / 15, 1 / 15, 0.7])
    full_mask = torch.zeros(18, 27, dtype=torch.bool)
    full_mask[5:14, 3:24] = source_mask[0].bool()
    assert torch.equal(result[0, ~full_mask], images[0, ~full_mask])
    assert torch.equal(result[..., 3], images[..., 3])


@pytest.mark.parametrize("mode,enabled", [("off", True), ("seedvr", True), ("off", False), ("seedvr", False)])
def test_eye_detailer_is_a_conditional_stage_at_the_selected_resolution(monkeypatch, mode, enabled):
    node = cg.VNCCS_CharacterGenerator()
    poses = torch.full((2, 4, 8, 3), 0.2)
    upscaled = torch.full((2, 8, 16, 3), 0.4)
    source = upscaled if mode == "seedvr" else poses
    completed = []
    upscaler_calls = []

    def detail(images, redraw, report, *, settings):
        assert torch.equal(images, source)
        return images + 0.1

    def upscale(images, *args, **kwargs):
        upscaler_calls.append(images)
        return upscaled

    def emit(unique_id, stage, status, *args, **kwargs):
        if status == "done":
            completed.append(stage)

    monkeypatch.setattr(cg, "run_eyes_detailer", detail)
    monkeypatch.setattr(node, "_run_upscaler", upscale)
    monkeypatch.setattr(node, "_extract_pipe", lambda pipe: {"seed": 42})
    monkeypatch.setattr(node, "_emit", emit)
    settings = node._settings("{}")
    settings["upscaler"]["mode"] = mode
    settings["eyes_detailer"]["enabled"] = enabled
    order = node._sprite_stages(settings)
    _, bg_input = node._run_sprite_postprocessing(
        poses, None, "Green", settings, None, order, "", None, unique_id=None, cache_dir=None,
    )
    expected = ["upscaler"]
    if enabled:
        expected.insert(0 if mode == "off" else 1, "eyes_detailer")
    assert completed == expected
    assert len(upscaler_calls) == int(mode == "seedvr")
    assert torch.equal(bg_input, source + 0.1 if enabled else source)


@pytest.mark.parametrize("branch", ["original", "naked"])
@pytest.mark.parametrize("start", ["eyes_detailer", "bg_remove"])
def test_clone_regenerates_eyes_from_raw_upscale_and_reuses_them_for_chroma(monkeypatch, branch, start):
    node = cg.VNCCS_CharacterCloneGenerator()
    settings = node._settings("{}")
    poses = torch.full((2, 4, 8, 3), 0.2)
    upscaled = torch.full((2, 8, 16, 3), 0.4)
    cached_final = torch.full_like(upscaled, 0.6)
    eye_stage = f"{branch}_eyes_detailer"
    bg_stage = f"{branch}_bg_remove"
    eye_cache = torch.full_like(upscaled, 0.7)
    cache = {f"{branch}_pose_generation": poses, f"{branch}_upscaler": upscaled, eye_stage: eye_cache, bg_stage: cached_final}
    calls = []

    def detail(images, redraw, report, *, settings):
        calls.append("eyes")
        assert settings == eyes.EYES_DETAILER_DEFAULTS
        assert torch.equal(images, upscaled[1:2])
        return images + 0.3

    def chroma(images, *args, **kwargs):
        calls.append(kwargs["stage"])
        assert images[0, 0, 0, 0].item() == pytest.approx(0.7)
        return images

    def unexpected(*args, **kwargs):
        pytest.fail("Regenerating BG Remove must reuse raw generation and upscale caches.")

    monkeypatch.setattr(node, "_load_cached_stage", lambda cache_dir, stage, *args, **kwargs: cache[stage])
    monkeypatch.setattr(cg, "_load_cached_images", lambda cache_dir, stage: cache[stage])
    monkeypatch.setattr(cg, "_stage_cache_is_current", lambda *args: True)
    monkeypatch.setattr(node, "_run_pose_generation", unexpected)
    monkeypatch.setattr(node, "_run_upscaler", unexpected)
    monkeypatch.setattr(node, "_save_stage", lambda *args, **kwargs: None)
    monkeypatch.setattr(node, "_emit", lambda *args, **kwargs: None)
    monkeypatch.setattr(cg, "run_eyes_detailer", detail)
    monkeypatch.setattr(node, "_run_bg_remove", chroma)
    result, _, raw = node._run_sprite_branch(
        poses, poses[:1], None, "", "Green", settings, None, None, branch, None,
        regenerate_from=f"{branch}_{start}", regenerate_index=1,
    )
    assert calls == (["eyes", bg_stage] if start == "eyes_detailer" else [bg_stage])
    assert torch.equal(result[:1], cached_final[:1])
    assert result[1, 0, 0, 0].item() == pytest.approx(0.7)
    assert (raw == 0.4).all()


@pytest.mark.parametrize("kind,node_type", [
    ("qi2", cg.VNCCS_CharacterGenerator),
    ("qi2", cg.VNCCS_CharacterCloneGenerator),
    ("klein9b", cg.VNCCS_AdditionalPosesGenerator),
    ("klein9b", cg.VNCCS_ClothesGenerator),
    ("minimaxh3", cg.VNCCS_CharacterGenerator),
    ("minimaxh3", cg.VNCCS_ClothesGenerator),
])
def test_eye_redraw_shares_the_pose_generation_path_and_resolution(monkeypatch, kind, node_type):
    node = node_type()
    pipe, lora = object(), object()
    values = dict(model="model", clip="clip", vae="vae", audio_vae="audio_vae", model_kind=kind,
                  seed=13, steps=8, cfg=2.0, sampler="heun", scheduler="normal")
    monkeypatch.setattr(node, "_extract_pipe", lambda selected: values if selected is pipe else None)
    inherited = []
    monkeypatch.setattr(node, "_apply_pose_lora_to_model", lambda *args: inherited.append(args) or "patched")
    monkeypatch.setattr(node, "_validate_conditioning_for_model", lambda *args: None)
    widget_data = ('{"pose_sampler":{"denoise":0.8},"pose_generation":{"target_size":1420},'
                   '"common":{"target_size":1800},"vae_decode":{"tile_size":320}}')
    is_clone = node_type is cg.VNCCS_CharacterCloneGenerator
    settings = node._clone_settings(widget_data) if is_clone else node._settings(widget_data)
    if is_clone:
        settings["pose_generation"].update(override_resolution=True, resolution=2240)
    settings["bg_remove"]["preset"] = "Native"
    eyes_prompt = "" if is_clone else "one pink iris and one red iris"

    def load_config(name):
        assert name == "Alice"
        return {"character_info": {"eyes": f" {eyes_prompt} ", "hair": "black hair"}}

    monkeypatch.setattr(cg, "load_config", load_config)

    image = torch.zeros(1, 9, 21, 3)
    eye_crop = torch.zeros(1, 9, 21, 4)
    eye_crop[:, 1:8, 2:19, 3] = 1
    h3_latent = {"samples": torch.zeros(1, 24, 2, 4, 4)}
    calls = []
    references = []
    prompts = []

    def call(name, **kwargs):
        if name in {"TextEncodeQwenImage21", "MiniMaxH3ReferenceToVideo", "VNCCS_Flux_Klein_Encoder"}:
            prompts.append(kwargs["prompt"])
        if name == "TextEncodeQwenImage21":
            references.append(len(kwargs["images"]))
            first_reference = kwargs["images"]["image_1"]
            if len(kwargs["images"]) == 1:
                assert torch.equal(first_reference, eye_crop)
            else:
                assert first_reference.shape[-1] == 3
        elif name == "MiniMaxH3ReferenceToVideo":
            references.append(len(kwargs["ref_images"]))
        elif name == "VNCCS_Flux_Klein_Encoder":
            references.append(1 + (kwargs["image2"] is not None))
        frame_fields = {"prompt", "images", "image", "ref_images", "image1", "image2", "samples"}
        calls.append((name, {key: value for key, value in kwargs.items() if key not in frame_fields}))
        if name in {"ImageScaleToTotalPixels", "ImageScale", "VAEDecode", "VAEDecodeTiled"}:
            return (image,)
        if name in {"TextEncodeQwenImage21", "VNCCS_Flux_Klein_Encoder"}:
            return "positive", "negative", "latent"
        if name == "MiniMaxH3ReferenceToVideo":
            return "positive", h3_latent
        if name == "SamplerCustomAdvanced":
            return ({"samples": torch.zeros(1, 24, 2, 4, 4)},)
        return (name,)

    monkeypatch.setattr(cg, "_call_comfy_node", call)
    monkeypatch.setattr(cg, "run_eyes_detailer", lambda images, redraw, report, **kwargs: redraw(eye_crop))
    node._run_pose_generation(
        image, image, pipe, "Pose", settings["pose_generation"], lora_info=lora, background="",
        sampler_settings=settings["pose_sampler"], vae_decode_settings=settings["vae_decode"],
    )
    pose_calls = calls.copy()
    calls.clear()
    result, _ = node._detail_sprite_eyes(
        image, settings, pipe, lora, unique_id=None, cache_dir=None, stage="eyes_detailer", character_root="Alice",
    )
    assert torch.equal(result, image)
    expected_prompt = eyes.EYES_DETAILER_PROMPT
    if eyes_prompt:
        expected_prompt += f", {eyes_prompt}"
    assert prompts == ["Pose", expected_prompt]
    if kind == "qi2":
        pose_calls = [
            (name, {**inputs, "model": "model"} if name == "QwenImage21Cache" else inputs)
            for name, inputs in pose_calls
        ]
    assert calls == pose_calls
    assert references == [2, 1]
    assert inherited == [("model", "clip", pipe, lora)] * (1 if kind == "qi2" else 2)
    args = dict(calls)
    if kind == "qi2":
        assert args["ImageScaleToTotalPixels"]["megapixels"] == (1.8 if is_clone else 1.4)
        assert args["TextEncodeQwenImage21"]["resolution"] == (2240 if is_clone else 1216)
    elif kind == "klein9b":
        assert args["VNCCS_Flux_Klein_Encoder"]["megapixels"] == 1420 / 1024
        assert args["VNCCS_Flux_Klein_Encoder"]["align_image1"] == (node_type is cg.VNCCS_ClothesGenerator)
    else:
        width = 1824 if node_type is cg.VNCCS_ClothesGenerator else 1856
        assert args["MiniMaxH3ReferenceToVideo"]["width"] == width
        assert ("ImageScale" in args) == (node_type is cg.VNCCS_ClothesGenerator)
