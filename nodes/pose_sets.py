"""Pose sets owned by this project, independent of the Utils pose library."""

import base64
import copy
import hashlib
import io
import json
import re
import uuid
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageOps
from .pose_repository import checkout_repository, read_repository_file

from ..utils import (atomic_output_path, character_dir, character_storage_lock,
                     ensure_safe_name, list_characters, list_costumes,
                     indexed_pose_paths, list_pose_preview_files, safe_join_under)

ROOT = Path(__file__).resolve().parents[1] / "PoseSetLibrary"
BUNDLED = Path(__file__).resolve().parents[1] / "pose_set_defaults"
MAX_POSES = 600
_pending_downloads = {}


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{32}", value):
        raise ValueError("Invalid library identifier")
    return value


def library_path(group, name):
    if group == "bundled":
        return Path(safe_join_under(str(BUNDLED), identifier(name) + ".json"))
    return Path(safe_join_under(str(ROOT), group, identifier(name) + ".json"))


def read_json(path):
    with open(path, "rb") as handle:
        return json.load(handle)


def write_json(path, value):
    data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    with atomic_output_path(str(path)) as temporary:
        Path(temporary).write_bytes(data)


def text(value, label, limit, required=False):
    if not isinstance(value, str) or len(value) > limit or (required and not value.strip()):
        raise ValueError(f"Invalid {label}")
    return value.strip()


def thumbnail(image):
    if image.width * image.height > 64 * 1024 * 1024:
        raise ValueError("Preview image is too large")
    image = ImageOps.exif_transpose(image).convert("RGBA")
    image.thumbnail((240, 360), Image.Resampling.LANCZOS)
    output = io.BytesIO()
    image.save(output, format="WEBP", quality=86)
    return base64.b64encode(output.getvalue()).decode("ascii")


def preview_bytes(value):
    if not isinstance(value, str):
        raise ValueError("Invalid pose preview")
    try:
        raw = base64.b64decode(value, validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            return thumbnail(image)
    except (OSError, ValueError) as error:
        raise ValueError("Invalid pose preview") from error


def record_fields(data):
    if not isinstance(data, dict):
        raise ValueError("Pose set must be an object")
    asset = data.get("asset")
    if not isinstance(asset, dict) or asset.get("type") != "pose_set":
        raise ValueError("Invalid pose set asset")
    poses = asset.get("poses")
    if not isinstance(poses, list) or not 1 <= len(poses) <= MAX_POSES or any(not isinstance(p, dict) for p in poses):
        raise ValueError("Pose set must contain 1 to 600 poses")
    json.dumps(asset, allow_nan=False)
    previews = data.get("previews")
    if not isinstance(previews, list) or len(previews) != len(poses):
        raise ValueError("Each pose needs a preview")
    if any(not isinstance(preview, str) for preview in previews):
        raise ValueError("Invalid pose preview")
    return {"id": identifier(data.get("id")), "name": text(data.get("name"), "name", 160, True),
            "description": text(data.get("description", ""), "description", 4000),
            "asset": asset, "previews": previews}


def validate_record(data):
    record = record_fields(data)
    record["previews"] = [preview_bytes(p) for p in record["previews"]]
    return record


def sprite_paths(character, costume):
    root = character_dir(character)
    costume = ensure_safe_name(costume, "costume")
    allowed = Path(safe_join_under(root, "Sprites", costume)).resolve()
    files = (Path(path) for path in list_pose_preview_files(character, costume=costume))
    return indexed_pose_paths((file for file in files if file.resolve().is_relative_to(allowed)), numbered_only=True)


def _preview_count(paths):
    # Saving reads exactly 1..N, even when later numbered sprites exist.
    count = 0
    while count + 1 in paths:
        count += 1
    return count


def preview_sources():
    return [{"character": character, "costume": costume, "count": _preview_count(paths)}
            for character in list_characters() for costume in list_costumes(character)
            if (paths := sprite_paths(character, costume))]


def save_set(data):
    if not isinstance(data, dict):
        raise ValueError("Request must be an object")
    record = {**data, "id": uuid.uuid4().hex}
    selection = data.get("preview_source")
    if selection:
        if not isinstance(selection, dict):
            raise ValueError("Invalid preview character")
        character = ensure_safe_name(selection.get("character"), "character")
        costume = ensure_safe_name(selection.get("costume"), "costume")
        poses = data.get("asset", {}).get("poses", [])
        if not isinstance(poses, list) or not 1 <= len(poses) <= MAX_POSES:
            raise ValueError("Invalid pose count")
        with character_storage_lock(character_dir(character)):
            paths = sprite_paths(character, costume)
            record["previews"] = []
            for index in range(1, len(poses) + 1):
                if index not in paths:
                    raise ValueError(f"The selected character is missing sprite {index}")
                with Image.open(paths[index]) as image:
                    record["previews"].append(thumbnail(image))
    record = record_fields(record) if selection else validate_record(record)
    with character_storage_lock(str(ROOT)):
        write_json(library_path("local", record["id"]), record)
    return record


@lru_cache(maxsize=4)
def _cached_document(path, signature):
    return read_json(path)


def _read_set(source, name, preview_index=None):
    identifier(name)
    direct = source in {"local", "bundled"}
    path = library_path(source, name) if direct else library_path("repositories", source)
    with character_storage_lock(str(ROOT)):
        stat = path.stat()
        document = _cached_document(path, (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        record = document if direct else next((item for item in document["sets"]
            if isinstance(item, dict) and item.get("id") == name), None)
        if record is None:
            return _missing()
        if preview_index is not None:
            if not 0 <= preview_index < len(record["previews"]):
                raise ValueError("Invalid pose index")
            return base64.b64decode(record["previews"][preview_index], validate=True)
        # Callers may edit returned data; never let them mutate the shared preview cache.
        return copy.deepcopy(record)


def get_set(source, name):
    return _read_set(source, name)


def get_preview(source, name, index):
    return _read_set(source, name, int(index))


def _missing():
    raise FileNotFoundError("Pose set not found")


def local_sets(errors=None):
    return read_sets(Path(safe_join_under(str(ROOT), "local")), errors)


def read_sets(directory, errors=None):
    records = []
    for path in sorted(directory.glob("*.json")):
        try:
            record = read_json(Path(safe_join_under(str(directory), identifier(path.stem) + ".json")))
            fields = record_fields(record)
            if fields["id"] != path.stem:
                raise ValueError("Pose set ID does not match its file")
            records.append({**record, **fields})
        except (OSError, ValueError, TypeError, KeyError, RecursionError) as error:
            if errors is None:
                raise
            errors.append({"path": f"{directory.name}/{path.name}", "message": str(error)})
    return records


def catalog():
    errors = []
    entries = [("bundled", item) for item in read_sets(BUNDLED, errors)]
    entries.extend(("local", item) for item in local_sets(errors))
    repositories = []
    directory = Path(safe_join_under(str(ROOT), "repositories"))
    for file in sorted(directory.glob("*.json")):
        try:
            repo = read_json(library_path("repositories", file.stem))
            if (not isinstance(repo, dict) or identifier(repo.get("id")) != file.stem
                    or not isinstance(repo.get("sets"), list) or type(repo.get("enabled")) is not bool):
                raise ValueError("Invalid pose repository metadata")
            repositories.append({**{key: repo[key] for key in ("id", "repo_id", "enabled", "revision")},
                                 "count": len(repo["sets"])})
        except (OSError, ValueError, TypeError, KeyError, RecursionError) as error:
            errors.append({"path": f"repositories/{file.name}", "message": str(error)})
            continue
        for index, item in enumerate(repo["sets"]):
            try:
                item = record_fields(item)
                if repo["enabled"]:
                    entries.append((repo["id"], item))
            except (ValueError, TypeError, KeyError, RecursionError) as error:
                errors.append({"path": f"repositories/{file.name}, set {index + 1}", "message": str(error)})
    return {"sets": [{"source": source, "id": item["id"], "name": item["name"],
                      "description": item["description"], "count": len(item["asset"]["poses"])}
                     for source, item in entries], "repositories": repositories, "errors": errors}


def delete_set(name, source="local"):
    if source != "local":
        raise ValueError("Only user pose sets can be deleted")
    with character_storage_lock(str(ROOT)):
        library_path("local", name).unlink()


def repository_action(data):
    action = data.get("action")
    if action in ("remove", "toggle"):
        with character_storage_lock(str(ROOT)):
            path = library_path("repositories", data.get("id"))
            if action == "remove":
                path.unlink()
                _pending_downloads.pop(path, None)
            else:
                record = read_json(path)
                if not isinstance(data.get("enabled"), bool):
                    raise ValueError("Invalid enabled state")
                record["enabled"] = data["enabled"]
                write_json(path, record)
        return
    if action not in ("download", "refresh"):
        raise ValueError("Invalid repository action")
    repo_id = data.get("repo_id", "")
    if not isinstance(repo_id, str) or not re.fullmatch(r"[\w.-]+/[\w.-]+", repo_id, re.ASCII) or ".." in repo_id:
        raise ValueError("Use a public Hugging Face repository in owner/name format")
    key = hashlib.sha256(repo_id.encode()).hexdigest()[:32]
    destination = library_path("repositories", key)
    token = object()
    with character_storage_lock(str(ROOT)):
        if action == "refresh" and not destination.is_file():
            raise FileNotFoundError("Pose repository not found")
        _pending_downloads[destination] = token
    try:
        revision, records = _download_sets(repo_id)
        with character_storage_lock(str(ROOT)):
            if _pending_downloads.get(destination) is not token:
                return
            target = library_path("repositories", key)
            enabled = read_json(target)["enabled"] if target.exists() else True
            write_json(target, {"id": key, "repo_id": repo_id, "revision": revision,
                                "enabled": enabled, "sets": records})
    finally:
        with character_storage_lock(str(ROOT)):
            if _pending_downloads.get(destination) is token:
                del _pending_downloads[destination]


def _download_sets(repo_id):
    with checkout_repository(ROOT, repo_id) as repository:
        revision = repository.head().decode("ascii")
        manifest = json.loads(read_repository_file(repository, "pose_sets.json", repo_id, ROOT))
    if not isinstance(manifest, dict) or manifest.get("version") != 1 or not isinstance(manifest.get("sets"), list):
        raise ValueError("Invalid pose set repository")
    records = [validate_record(item) for item in manifest["sets"]]
    if len({record["id"] for record in records}) != len(records):
        raise ValueError("Duplicate set identifiers")
    return revision, records
