"""Creator and Emotion Studio exercise the shared Ideogram loader without model files."""

import json

import pytest

torch = pytest.importorskip("torch")
from nodes import character_creator_v2 as creator, emotion_generator_v2 as emotion, ideogram


@pytest.mark.parametrize("enhance", [True, False])
def test_creator_uses_only_magic_prompt_and_keeps_alpha(monkeypatch, tmp_path, enhance, caplog):
    monkeypatch.setattr(creator, "character_dir", lambda name: str(tmp_path / name))
    monkeypatch.setattr(creator, "sheets_dir", lambda name: str(tmp_path / name / "Sheets"))
    monkeypatch.setattr(creator, "faces_dir", lambda name: str(tmp_path / name / "Faces"))
    monkeypatch.setattr(creator, "ensure_character_structure", lambda name: None)
    monkeypatch.setattr(creator, "load_config", lambda name, **kwargs: None)
    monkeypatch.setattr(creator, "save_config", lambda *args: str(tmp_path / "config.json"))
    monkeypatch.setattr(creator.server.PromptServer.instance, "send_sync", lambda *args: None, raising=False)
    monkeypatch.setattr(ideogram, "load_assets", lambda settings: ("rgba", "clip", "vae"))
    prompts = []

    def magic(clip, prompt, width, height):
        prompts.append(prompt)
        return "rewritten"

    def generate(model, clip, vae, prompt, width, height, seed, steps, sampler_name):
        assert (model, clip, vae) == ("rgba", "clip", "vae")
        assert (seed, steps, sampler_name) == (17, 12, "euler")
        assert width % 32 == height % 32 == 0
        prompts.append(prompt)
        return torch.zeros((1, 32, 32, 4))

    monkeypatch.setattr(ideogram, "magic_prompt", magic)
    monkeypatch.setattr(ideogram, "generate", generate)
    settings = {"generation_mode": "ideogram4.6", "seed": 17}
    if not enhance:
        settings["qi2_prompt_enhancement"] = False
    data = {"character": "Alice", "character_info": {"age": 25, "background_color": "Transparent", "hair": "red hair"},
            "gen_settings": settings, "preview_valid": False}
    image, _, background = creator.CharacterCreatorV2().process(json.dumps(data))
    assert image.shape[-1] == 4 and background == "Alpha"
    assert "red hair" in prompts[0]
    assert prompts[1:] == (["rewritten"] if enhance else [])
    assert f"Magic Prompt: {'Enabled' if enhance else 'Disabled'}" in caplog.text
    assert "Resolution scale: 1.0 MP" in caplog.text and "Seed: 17" in caplog.text


def test_ideogram_emotion_pipe_uses_rgba_once_and_skips_qi2_turbo(monkeypatch):
    monkeypatch.setattr(ideogram, "load_assets", lambda settings: ("rgba", "clip", "vae"))
    monkeypatch.setattr(ideogram.cc, "_get_cc_config", lambda repo: {"lora": [
        {"name": name, "kind": "Ideogram4.6", "local_path": f"models/loras/demo/{file}"}
        for name, file in [(ideogram.RGBA_LORA_NAME, "alpha.safetensors"), (ideogram.MAGIC_LORA_NAME, "writer.safetensors")]
    ]})
    settings = {"mode_settings": {"ideogram4.6": {
        "seed": 7, "turbo_enabled": True, "qi2_cache": {"device": "gpu"},
        "lora_stack": [{"name": r"demo\alpha.safetensors"}, {"name": "demo/writer.safetensors"}],
    }}}
    pipe, seed = emotion.build_emotion_pipe("Ideogram4.6", json.dumps(settings))
    assert seed == 7
    assert pipe.model_kind == "ideogram4.6" and pipe.model_entry["kind"] == "Ideogram4.6"
    assert (pipe.model, pipe.clip, pipe.vae) == ("rgba", "clip", "vae")
    assert (pipe.sample_steps, pipe.cfg, pipe.sampler_name, pipe.scheduler) == (12, 1, "euler", "ideogram4")
    assert not getattr(pipe, "lora_states", None)
