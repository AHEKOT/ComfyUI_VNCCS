"""The character metadata response also carries the profile that rendered it.

The UI needs both halves in one atomic snapshot: the authored character fields and
the generation settings, so loading a character cannot mix a character with another
character's checkpoint. The profile travels under a reserved key that the front end
strips before treating the payload as character fields.
"""

import pytest

import utils
from creator_storage_helpers import load_creator_storage


@pytest.fixture
def creator(monkeypatch, tmp_path):
    monkeypatch.setattr(utils, "base_output_dir", lambda: str(tmp_path))
    return load_creator_storage(monkeypatch)


def test_character_info_payload_carries_the_profile(creator):
    config = {"character_info": {"name": "Alice", "hair": "red"},
              "gen_settings": {"generation_mode": "illustrious"}}
    payload = creator._character_info_payload(config)
    assert payload["name"] == "Alice"
    assert payload[creator.CHARACTER_INFO_PROFILE_KEY] == {"generation_mode": "illustrious"}


@pytest.mark.parametrize("config", [
    {"character_info": {"name": "Alice"}},
    {"character_info": {"name": "Alice"}, "gen_settings": None},
    {"character_info": {"name": "Alice"}, "gen_settings": "broken"},
])
def test_character_info_payload_omits_absent_profiles(creator, config):
    payload = creator._character_info_payload(config)
    assert payload == {"name": "Alice"}


def test_payload_does_not_mutate_the_stored_character_info(creator):
    info = {"name": "Alice", "hair": "red"}
    config = {"character_info": info, "gen_settings": {"generation_mode": "qi2"}}
    creator._character_info_payload(config)
    assert creator.CHARACTER_INFO_PROFILE_KEY not in info
