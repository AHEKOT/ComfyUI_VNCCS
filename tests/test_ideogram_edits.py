"""Ideogram edits with independent image fixtures and no model downloads."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from PIL import Image

import utils
from nodes import character_generator as cg, clothes_designer as cd, ideogram


@pytest.fixture
def pipe():
    return SimpleNamespace(
        model="rgba", clip="clip", vae="vae", model_entry={"kind": "Ideogram4.6"},
        sample_steps=12, sampler_name="euler", scheduler="ideogram4", seed_int=7,
        cfg=1.0, denoise=1.0, lora_entries=[], lora_states=[],
    )


def test_pose_weights_only_apply_to_pose_generation(monkeypatch, pipe):
    node = cg.VNCCS_CharacterCloneGenerator()
    settings = node._clone_settings("{}", pipe)
    source = torch.rand(1, 64, 32, 4)
    pose = torch.ones(1, 32, 32, 3)
    edits = []

    def apply(name, **kwargs):
        assert name == "LoraLoaderModelOnly"
        assert kwargs["model"] == pipe.model and kwargs["strength_model"] == 1.0
        assert kwargs["lora_name"] == "releases/new/pose.safetensors"
        return ("rgba+pose",)

    def generate(model, clip, vae, prompt, width, height, **kwargs):
        edits.append((model, kwargs))
        return source

    monkeypatch.setattr(cg, "_call_comfy_node", apply)
    assert node._find_pose_lora(pipe)["status"] == "missing"
    pipe.lora_entries = [{
        "name": cg.IDEOGRAM_POSE_GENERATION_LORA_NAME, "kind": "Ideogram4.6",
        "local_path": "models/loras/releases/new/pose.safetensors",
    }]
    monkeypatch.setattr(cg, "_find_model_on_disk", lambda path: (path, True))
    monkeypatch.setattr(ideogram, "generate", generate)
    node._run_pose_generation(pose, source, pipe, "Standing", settings["pose_generation"],
                              lora_info=node._find_pose_lora(pipe), bg_remove_settings=settings["bg_remove"])
    node._run_remove_clothes(source, pipe, settings["remove_clothes"], lora_info=node._find_clothes_lora(pipe))
    assert [name for name, _ in edits] == ["rgba+pose", "rgba"]
    assert edits[0][1]["snapback"] is False
    first, second = edits[0][1]["images"]
    torch.testing.assert_close(first, pose)
    assert second is source and edits[1][1]["images"][0] is source
    assert settings["pose_generation"]["target_size"] == 3072


@pytest.mark.parametrize("mode,enhance", [("generate", True), ("generate", False), ("clone", True)])
def test_ideogram_clothing_preview_skips_clothes_core(monkeypatch, tmp_path, pipe, mode, enhance):
    monkeypatch.setattr(utils, "base_output_dir", lambda: str(tmp_path / "characters"))
    utils.save_costume_info("Alice", "Dress", {})
    reference = tmp_path / "reference.png"
    Image.new("RGBA", (32, 64), (4, 5, 6, 128)).save(reference)
    monkeypatch.setattr(cd, "get_latest_sprite_path", lambda *args: str(reference))
    monkeypatch.setattr(cd, "resolve_comfy_image_path", lambda info: str(reference))
    monkeypatch.setattr(cd.server.PromptServer.instance, "send_sync", lambda *args: None, raising=False)
    pipe.lora_entries = [{"kind": "QI2", "name": "VNCCS Clothes Core QI2", "local_path": "missing.safetensors"}]
    written = []

    def rewrite(clip, prompt, width, height, images):
        assert mode == "generate" and enhance and "red coat" in prompt
        written.append(images[0])
        return '{"caption":"red coat"}'

    def generate(model, clip, vae, prompt, width, height, **kwargs):
        assert model == "rgba" and kwargs["steps"] == 12
        assert len(kwargs["images"]) == (2 if mode == "clone" else 1)
        if mode == "generate" and enhance:
            assert prompt == '{"caption":"red coat"}' and written[0] is kwargs["images"][0]
        else:
            assert not written and prompt.startswith("Dress")
        return kwargs["images"][0]

    monkeypatch.setattr(ideogram, "magic_prompt", rewrite)
    monkeypatch.setattr(ideogram, "generate", generate)
    data = {"character": "Alice", "costume": "Dress", "activeTab": mode,
            "costume_info": {"top": "red coat"}, "clone_image": "fixture.png",
            "gen_settings": {"qi2_prompt_enhancement": enhance}}
    result, _, background = cd.ClothesDesigner().process(pipe, data)
    assert background == "Alpha"
    assert torch.allclose(result[..., 3], torch.tensor(128 / 255))


def test_emotion_crop_keeps_alpha_and_original_bounds(monkeypatch, pipe):
    node = cg.VNCCS_EmotionsGenerator()
    image = torch.rand(1, 64, 64, 4)
    monkeypatch.setattr(cg, "_face_detector_name", lambda name: name)
    monkeypatch.setattr(cg, "_call_comfy_node", lambda name, **kwargs: ("detector",))
    monkeypatch.setattr(node, "_vnccs_bbox_extract_face",
                        lambda *args, **kwargs: (image[:, 4:36, 5:37], (5, 4, 37, 36)))

    def generate(model, clip, vae, prompt, width, height, **kwargs):
        assert "Smile" in prompt and kwargs["seed"] == 0 and model == "rgba"
        assert kwargs["images"][0].shape == (1, 32, 32, 4)
        return torch.full_like(kwargs["images"][0], 0.4)

    monkeypatch.setattr(ideogram, "generate", generate)
    result, _, mask = node._run_emotion_generation_one(
        image, None, pipe, "Smile", "", "", 0, detailer_settings={"feather": 0},
    )
    torch.testing.assert_close(result[mask == 0], image[mask == 0])
    assert torch.all(result[mask == 1] == 0.4)
