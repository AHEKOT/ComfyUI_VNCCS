"""A character keeps the per-mode style and prompt settings it was authored with.

character_info records one set of style fields for whichever mode was active, so a
character authored with an Illustrious style came back with the stock defaults of
whatever mode the node happened to hold. The UI already tracks these per mode; this
pins the stored shape, the write path and the metadata payload.
"""

import pytest

import utils
from creator_storage_helpers import load_creator_storage


@pytest.fixture
def creator(monkeypatch, tmp_path):
    monkeypatch.setattr(utils, "base_output_dir", lambda: str(tmp_path))
    return load_creator_storage(monkeypatch)


def _character_info():
    return {"name": "Base 2", "hair": "shaved head", "seed": 0, "negative_prompt": "bad quality"}


def _gen_settings():
    return {"generation_mode": "illustrious", "seed": 8518246223909,
            "ckpt_name": "Illustrious/ILFlatMix.safetensors",
            "mode_settings": {"illustrious": {"ckpt_name": "Illustrious/ILFlatMix.safetensors"}}}


def _prompt_modes():
    return {
        "illustrious": {
            "aesthetics": "masterpiece, best quality, score_7",
            "negative_prompt": "bad quality, worst quality, sketch",
            "style": "anima_artist_87540",
            "custom_style": "",
            "style_prompt": "flat shading, thick outlines",
            "style_label": "Anima Artist",
            "style_description": "Illustrious style",
            "style_reference": "",
            "secondary_style": {"style": "none"},
            "derived": "the UI recomputes this",
        },
        "qi2": {
            "aesthetics": "",
            "negative_prompt": "blurry",
            "style": "none",
            "style_prompt": "",
        },
    }


def test_prompt_profiles_keep_style_fields_per_mode(creator):
    stored = creator._storable_prompt_modes(_prompt_modes())
    assert set(stored) == {"illustrious", "qi2"}
    illustrious = stored["illustrious"]
    assert illustrious["style"] == "anima_artist_87540"
    assert illustrious["style_prompt"] == "flat shading, thick outlines"
    assert illustrious["style_label"] == "Anima Artist"
    assert illustrious["secondary_style"] == {"style": "none"}
    assert illustrious["aesthetics"].startswith("masterpiece")


def test_derived_and_unknown_keys_are_dropped(creator):
    stored = creator._storable_prompt_modes(_prompt_modes())
    assert "derived" not in stored["illustrious"]
    assert creator._storable_prompt_modes({"sdxl": {"style": "x"}}) == {}
    assert creator._storable_prompt_modes(None) == {}
    assert creator._storable_prompt_modes("broken") == {}


def test_prompt_profiles_round_trip_through_the_config(creator):
    creator.CharacterCreatorV2.create_character("Alice", "creator_v2")
    creator._write_character_config("Alice", _character_info(), _gen_settings(), _prompt_modes())

    config = utils.load_config("Alice", strict=True)
    assert config["prompt_modes"]["illustrious"]["style"] == "anima_artist_87540"
    assert config["prompt_modes"]["qi2"]["negative_prompt"] == "blurry"


def test_saving_without_prompt_profiles_keeps_the_stored_ones(creator):
    creator.CharacterCreatorV2.create_character("Alice", "creator_v2")
    creator._write_character_config("Alice", _character_info(), _gen_settings(), _prompt_modes())
    creator._write_character_config("Alice", _character_info(), _gen_settings())

    config = utils.load_config("Alice", strict=True)
    assert config["prompt_modes"]["illustrious"]["style"] == "anima_artist_87540"


def test_payload_carries_prompt_profiles(creator):
    config = {"character_info": {"name": "Alice"}, "prompt_modes": _prompt_modes()}
    payload = creator._character_info_payload(config)
    assert payload[creator.CHARACTER_INFO_PROMPT_KEY]["illustrious"]["style"] == "anima_artist_87540"


@pytest.mark.parametrize("config", [
    {"character_info": {"name": "Alice"}},
    {"character_info": {"name": "Alice"}, "prompt_modes": {}},
    {"character_info": {"name": "Alice"}, "prompt_modes": None},
])
def test_payload_omits_absent_prompt_profiles(creator, config):
    payload = creator._character_info_payload(config)
    assert creator.CHARACTER_INFO_PROMPT_KEY not in payload
