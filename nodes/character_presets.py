"""Curated Creator V2 presets and non-destructive species prompt expansion."""

import json
import os
import re

from ..operation_logger import log_event

CHARACTER_PRESETS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "character_template", "character_presets_v2.json",
)


def _validated_presets(document):
    if not isinstance(document, dict) or not isinstance(document.get("tags"), dict):
        raise ValueError("Missing preset tags")
    for group, entries in document["tags"].items():
        if not isinstance(entries, list):
            raise ValueError(f"Invalid preset group {group}")
        fields = ("tag", "label", "prompt") if group == "races" else ("tag", "label")
        for entry in entries:
            if (not isinstance(entry, dict) or not all(isinstance(entry.get(key), str) for key in fields)
                    or not isinstance(entry.get("synonyms", []), list)
                    or not all(isinstance(alias, str) for alias in entry.get("synonyms", []))):
                raise ValueError(f"Invalid preset in {group}")
    return document


try:
    with open(CHARACTER_PRESETS_PATH, encoding="utf-8") as preset_file:
        CHARACTER_PRESETS = _validated_presets(json.load(preset_file))
except (OSError, ValueError, RecursionError) as error:
    log_event("warning", component="Creator", level="warning",
              message=f"Character presets unavailable: {CHARACTER_PRESETS_PATH}", error=str(error))
    CHARACTER_PRESETS = {"tags": {}}


def preset_key(value):
    return " ".join(str(value or "").replace("_", " ").lower().split())


RACE_PRESETS = {}
for preset in CHARACTER_PRESETS["tags"].get("races", []):
    for alias in (preset["tag"], preset["label"], *preset.get("synonyms", [])):
        RACE_PRESETS[preset_key(alias)] = preset


def race_features(value, *, plain=False):
    """Explain known species once, without changing supplied character fields."""
    source = str(value or "").strip()
    descriptions = []
    seen = set()
    for token in source.split(","):
        token = token.strip().strip("()[]")
        token = re.sub(r":\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)\s*$", "", token)
        preset = RACE_PRESETS.get(preset_key(token))
        if preset and preset["tag"] not in seen:
            seen.add(preset["tag"])
            if plain and preset["tag"] == "human":
                continue
            descriptions.append(preset["prompt"] if plain else f'{preset["label"]}: {preset["prompt"]}')
    if not descriptions:
        return ""
    if plain:
        return " ".join(descriptions)
    return (
        "Typical species features (explicit character traits override these defaults): "
        + " ".join(descriptions)
    )


def race_prompt(value):
    """Keep supplied species/custom traits verbatim and append their visual hints."""
    source = str(value or "").strip()
    features = race_features(source)
    return f"{source}; {features}" if features else source
