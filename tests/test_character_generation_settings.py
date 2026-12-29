"""A character keeps the generation profile that produced its sprites.

The UI holds the checkpoint, LoRA stack and sampler settings in browser-side widget
data, so a character opened in a fresh session used to render with the node's
defaults instead of the model it was authored on. These settings belong with the
character, and this pins both the stored shape and the write path.
"""

import pytest

import utils
from creator_storage_helpers import load_creator_storage


@pytest.fixture
def creator(monkeypatch, tmp_path):
    monkeypatch.setattr(utils, "base_output_dir", lambda: str(tmp_path))
    return load_creator_storage(monkeypatch)


def _character_info():
    return {
        "name": "Base 2",
        "hair": "shaved head",
        "eyes": "green eyes",
        "seed": 0,
        "lora_prompt": "",
        "negative_prompt": "bad quality",
    }


def _gen_settings(**overrides):
    settings = {
        "generation_mode": "illustrious",
        "seed": 8518246223909,
        "steps": 20,
        "cfg": 8.0,
        "sampler": "euler",
        "scheduler": "normal",
        "target_size": 1024,
        "ckpt_name": "Illustrious/ILFlatMix.safetensors",
        "lora_stack": [
            {"name": "", "strength": 1.0},
            {"name": "IL/character.safetensors", "strength": 0.8},
        ],
        "mode_settings": {
            "illustrious": {
                "ckpt_name": "Illustrious/ILFlatMix.safetensors",
                "steps": 20,
                "cfg": 8.0,
                "seed": 8518246223909,
                "lora_stack": [{"name": "IL/character.safetensors", "strength": 0.8}],
            },
            "qi2": {
                "diffusion_model_name": "qwen_image_2.1_turbo_int8_convrot.safetensors",
                "clip_name": "qwen3vl_8b_int8_convrot.safetensors",
                "steps": 8,
                "cfg": 1.0,
                "seed": 0,
                "lora_stack": [],
            },
        },
    }
    settings.update(overrides)
    return settings


def test_profile_records_mode_model_and_loras(creator):
    stored = creator._storable_gen_settings(_gen_settings())
    assert stored["generation_mode"] == "illustrious"
    active = stored["mode_settings"]["illustrious"]
    assert active["ckpt_name"] == "Illustrious/ILFlatMix.safetensors"
    assert active["seed"] == 8518246223909
    assert active["lora_stack"] == [{"name": "IL/character.safetensors", "strength": 0.8}]


def test_other_modes_keep_their_own_model(creator):
    stored = creator._storable_gen_settings(_gen_settings())
    qi2 = stored["mode_settings"]["qi2"]
    assert qi2["diffusion_model_name"] == "qwen_image_2.1_turbo_int8_convrot.safetensors"
    assert qi2["clip_name"] == "qwen3vl_8b_int8_convrot.safetensors"


def test_empty_lora_slots_are_not_persisted(creator):
    stack = [{"name": "", "strength": 1.0}, {"name": "None", "strength": 1.0},
             {"name": "IL/character.safetensors", "strength": None}]
    stored = creator._storable_gen_settings(_gen_settings(lora_stack=stack, mode_settings={}))
    assert stored["mode_settings"]["illustrious"]["lora_stack"] == [
        {"name": "IL/character.safetensors", "strength": 1.0}
    ]


def test_unknown_modes_and_keys_are_dropped(creator):
    settings = _gen_settings(mode_settings={
        "sdxl": {"ckpt_name": "junk.safetensors"},
        "anima": {"diffusion_model_name": "anima-base-v1.0.safetensors", "nonsense": 1},
    }, junk_key="ignored")
    stored = creator._storable_gen_settings(settings)
    assert "sdxl" not in stored["mode_settings"]
    assert "nonsense" not in stored["mode_settings"]["anima"]
    assert "junk_key" not in stored
    assert "junk_key" not in stored["mode_settings"]["illustrious"]


def test_active_mode_records_merged_values(creator):
    """A mode the user never visited still records what the run actually used."""
    settings = _gen_settings(generation_mode="qi2", seed=424242,
                             diffusion_model_name="qwen_image_2.1_int8_convrot.safetensors")
    stored = creator._storable_gen_settings(settings)
    assert stored["generation_mode"] == "qi2"
    assert stored["mode_settings"]["qi2"]["seed"] == 424242
    assert stored["mode_settings"]["qi2"]["diffusion_model_name"] == "qwen_image_2.1_int8_convrot.safetensors"


def test_character_config_round_trips_the_profile(creator):
    creator.CharacterCreatorV2.create_character("Alice", "creator_v2")
    creator._write_character_config("Alice", _character_info(), _gen_settings())

    config = utils.load_config("Alice", strict=True)
    assert config["character_info"]["seed"] == 8518246223909
    stored = config["gen_settings"]
    assert stored["generation_mode"] == "illustrious"
    assert stored["mode_settings"]["illustrious"]["ckpt_name"] == "Illustrious/ILFlatMix.safetensors"
    assert stored["mode_settings"]["illustrious"]["lora_stack"] == [
        {"name": "IL/character.safetensors", "strength": 0.8}
    ]


def test_existing_authored_fields_survive_a_profile_save(creator):
    creator.CharacterCreatorV2.create_character("Alice", "creator_v2")
    config = utils.load_config("Alice", strict=True)
    config["costumes"] = {"Coat": {"top": "authored coat"}}
    utils.save_config("Alice", config)

    creator._write_character_config("Alice", _character_info(), _gen_settings())

    saved = utils.load_config("Alice", strict=True)
    assert saved["costumes"] == {"Coat": {"top": "authored coat"}}
    assert saved["character_info"]["hair"] == "shaved head"
    assert saved["gen_settings"]["generation_mode"] == "illustrious"
