"""VNCCS utilities - common functions for character management."""
if __package__:
    from .operation_logger import log_event
else:
    from operation_logger import log_event

import os
import ntpath
import json
import random
import re
import tempfile
import hashlib
import shutil
import threading
import uuid
from contextlib import ExitStack, contextmanager
from functools import lru_cache, wraps
from urllib.parse import urlparse
from typing import Optional, Dict, Any, List, Tuple


EMOTIONS = ["neutral"]
MAIN_DIRS = ["Sprites", "Faces", "Sheets"]
SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9 _-]{1,120}$")
SPRITE_ARCHIVE_DIR_RE = re.compile(r"^V[0-9]+$", re.IGNORECASE)
PRIVILEGED_REQUEST_HEADER = "X-VNCCS-CSRF"
PRIVILEGED_REQUEST_VALUE = "1"
_STORAGE_LOCKS = tuple(threading.RLock() for _ in range(64))
COSTUME_TEXT_FIELDS = {"top", "bottom", "shoes", "head", "face", "negative_prompt"}


class StorageConflictError(ValueError):
    """An older editor cannot replace the current disk document."""

AGE_CONTROL_POINTS = [
    (0, -5.0),
    (3, -4.0),
    (5, -3.0),
    (7, -2.0),
    (9, -1.0),
    (11, 0.0),
    (14, 1.0),
    (16, 1.5),
    (18, 2.0),
    (30, 2.5),
    (40, 3.0),
    (50, 3.5),
    (60, 3.5),
    (70, 4.0),
    (80, 5.0),
]


def base_output_dir() -> str:
    """Get base output directory path."""
    try:
        from folder_paths import get_output_directory
        return os.path.join(get_output_directory(), "VNCCS", "Characters")
    except ImportError:
        # Fallback for local usage
        current_dir = os.path.dirname(__file__)
        return os.path.abspath(os.path.join(current_dir, "..", "..", "output", "VNCCS", "Characters"))


def ensure_safe_name(value: str, field: str = "name") -> str:
    """Validate a user-controlled path segment used by VNCCS."""
    if value is None:
        raise ValueError(f"{field} is required")
    value = str(value).strip()
    if not value:
        raise ValueError(f"{field} is required")
    if value in {".", ".."} or ".." in value:
        raise ValueError(f"{field} contains invalid path traversal")
    if not SAFE_NAME_RE.match(value):
        raise ValueError(f"{field} may only contain letters, numbers, spaces, underscores and hyphens")
    return value


def is_sprite_archive_dir(name: str) -> bool:
    """Return whether a sprite directory is a generated version archive."""
    return bool(SPRITE_ARCHIVE_DIR_RE.fullmatch(str(name or "")))


def normalize_filesystem_path(value: str) -> str:
    """Normalize slash direction for paths persisted by any OS."""
    return str(value or "").strip().replace("\\", os.sep).replace("/", os.sep)


def _model_path_variants(name: str) -> List[str]:
    raw = str(name or "").strip()
    if not raw:
        return []

    variants = []
    for candidate in (raw, raw.replace("\\", "/"), raw.replace("/", "\\")):
        if candidate and candidate not in variants:
            variants.append(candidate)
    return variants


def _safe_get_model_folder_paths(folder_paths, category: str) -> List[str]:
    try:
        return folder_paths.get_folder_paths(category) or []
    except Exception:
        return []


def _is_under_any_model_folder(path: str, folders: List[str]) -> bool:
    try:
        path_abs = os.path.abspath(normalize_filesystem_path(path))
        for folder in folders:
            folder_abs = os.path.abspath(normalize_filesystem_path(folder))
            try:
                if os.path.commonpath([os.path.realpath(folder_abs), os.path.realpath(path_abs)]) == os.path.realpath(folder_abs):
                    return True
            except ValueError:
                # Windows paths on different drives have no common path.
                continue
    except Exception:
        return False
    return False


def get_full_path_agnostic(folder_paths, category: str, name: str, require_exists: bool = False):
    """Find a ComfyUI model path regardless of slash style or host OS."""
    folders = _safe_get_model_folder_paths(folder_paths, category)
    first_match = None

    for candidate in _model_path_variants(name):
        if any(part in {".", ".."} or "\0" in part for part in _portable_parts(candidate)):
            continue
        if is_absolute_path_any_os(candidate) and not _is_under_any_model_folder(candidate, folders):
            continue
        try:
            found = folder_paths.get_full_path(category, candidate)
        except Exception:
            found = None
        if found and _is_under_any_model_folder(found, folders):
            if os.path.exists(found):
                return found
            if first_match is None:
                first_match = found

        for folder in folders:
            joined = os.path.join(folder, normalize_filesystem_path(candidate))
            if not _is_under_any_model_folder(joined, folders):
                continue
            if os.path.exists(joined):
                return joined
            if first_match is None:
                first_match = joined

        if is_absolute_path_any_os(candidate) and _is_under_any_model_folder(candidate, folders):
            normalized_candidate = normalize_filesystem_path(candidate)
            if os.path.exists(normalized_candidate):
                return normalized_candidate
            if first_match is None:
                first_match = normalized_candidate

    return None if require_exists else first_match


def basename_agnostic(path: str) -> str:
    """Return a basename for either POSIX or Windows-style paths."""
    normalized = str(path or "").rstrip("\\/")
    if not normalized:
        return ""
    return normalized.replace("\\", "/").rsplit("/", 1)[-1]


def _portable_parts(value: str) -> List[str]:
    normalized = str(value or "").strip().replace("\\", "/")
    return [part for part in normalized.split("/") if part]


def is_absolute_path_any_os(value: str) -> bool:
    """Return True for POSIX, Windows drive, UNC, or home-rooted paths."""
    raw = str(value or "").strip()
    normalized = raw.replace("\\", "/")
    return (
        os.path.isabs(raw)
        or ntpath.isabs(raw)
        or bool(ntpath.splitdrive(raw)[0])
        or normalized.startswith("/")
        or normalized.startswith("~")
    )


def is_path_under(base: str, path: str) -> bool:
    """Compare filesystem containment after normalizing slash style."""
    try:
        base_abs = os.path.abspath(normalize_filesystem_path(base))
        path_abs = os.path.abspath(normalize_filesystem_path(path))
        return os.path.commonpath([base_abs, path_abs]) == base_abs
    except Exception:
        return False


def safe_join_under(base: str, *parts: str) -> str:
    """Join path parts and ensure the result remains under base."""
    base_abs = os.path.abspath(normalize_filesystem_path(base))
    normalized_parts = []
    for part in parts:
        raw = str(part)
        if is_absolute_path_any_os(raw):
            raise ValueError("path escapes allowed directory")
        part_items = _portable_parts(raw)
        if any(item in {".", ".."} or "\0" in item for item in part_items):
            raise ValueError("path escapes allowed directory")
        normalized_parts.extend(part_items)
    target = os.path.abspath(os.path.join(base_abs, *normalized_parts))
    if not is_path_under(base_abs, target):
        raise ValueError("path escapes allowed directory")
    if os.path.commonpath([os.path.realpath(base_abs), os.path.realpath(target)]) != os.path.realpath(base_abs):
        raise ValueError("path resolves outside allowed directory")
    return target


def file_fingerprint(path: str) -> str:
    """Hash disk inputs so unchanged widget values cannot reuse stale files."""
    path = os.path.abspath(path)
    try:
        stat = os.stat(path)
    except OSError:
        return _hash_file(path)
    return _cached_fingerprint(path, (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))


@lru_cache(maxsize=1024)
def _cached_fingerprint(path, identity):
    return _hash_file(path)


def _hash_file(path):
    digest = hashlib.sha256()
    digest.update(path.encode("utf-8"))
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except FileNotFoundError:
        digest.update(b"missing")
    except OSError as error:
        digest.update(f"unreadable:{error.errno}".encode("ascii"))
    return digest.hexdigest()


@contextmanager
def character_storage_lock(path):
    """Coordinate publication and maintenance with a bounded lock registry."""
    key = os.path.normcase(os.path.realpath(path))
    index = int(hashlib.sha256(key.encode("utf-8")).hexdigest(), 16) % len(_STORAGE_LOCKS)
    with _STORAGE_LOCKS[index]:
        yield


def _link_or_copy(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


@contextmanager
def image_publication(lock_root):
    """Keep related replacements reversible until the last write succeeds."""
    with ExitStack() as publication:
        if lock_root:
            publication.enter_context(character_storage_lock(lock_root))
        yield publication


@contextmanager
def staged_image_batch(target_dir, *, version_existing=True, lock_root=None, commit=None, before_publish=None,
                       publication=None):
    """Publish a complete image directory and restore the old one on failure."""
    parent = os.path.dirname(os.path.abspath(target_dir))
    os.makedirs(parent, exist_ok=True)
    with character_storage_lock(lock_root or target_dir):
        stage = tempfile.mkdtemp(prefix=".vnccs-sprites-", dir=parent)
        backup = None
        try:
            yield stage
            image_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
            existing = os.listdir(target_dir) if os.path.isdir(target_dir) else []
            old_images = [name for name in existing if os.path.isfile(os.path.join(target_dir, name))
                          and os.path.splitext(name)[1].lower() in image_exts]
            version_dir = None
            if version_existing and old_images:
                number = 1
                while os.path.lexists(os.path.join(target_dir, f"V{number}")):
                    number += 1
                version_dir = os.path.join(stage, f"V{number}")
                os.makedirs(version_dir)
            subdirectories = []
            for name in existing:
                source = os.path.join(target_dir, name)
                destination = os.path.join(stage, name)
                if name in old_images and version_dir:
                    destination = os.path.join(version_dir, name)
                elif os.path.exists(destination):
                    continue
                if os.path.islink(source):
                    os.symlink(os.readlink(source), destination)
                elif os.path.isdir(source):
                    if before_publish is None:
                        subdirectories.append(name)
                    else:
                        # A journaled publication must keep its backup self-contained.
                        shutil.copytree(source, destination, copy_function=_link_or_copy, symlinks=True)
                else:
                    _link_or_copy(source, destination)
            if os.path.exists(target_dir):
                backup = tempfile.mkdtemp(prefix=".vnccs-rollback-", dir=parent)
                os.rmdir(backup)
            if before_publish is not None:
                before_publish(stage, backup)
            if backup:
                os.replace(target_dir, backup)
            moved = []
            published = False

            def finish(error_type, error, traceback):
                if error_type is not None:
                    current = target_dir if published else stage
                    for name in reversed(moved):
                        os.replace(os.path.join(current, name), os.path.join(backup, name))
                    if published:
                        os.replace(target_dir, stage)
                    if backup:
                        os.replace(backup, target_dir)
                    obsolete = stage
                else:
                    obsolete = backup
                if obsolete:
                    try:
                        shutil.rmtree(obsolete)
                    except OSError as cleanup_error:
                        log_event("cleanup_warning", component="Storage", level="warning",
                                  message="Sprites published; could not remove rollback directory" if error_type is None else "Could not remove failed sprite stage",
                                  path=obsolete, error=str(cleanup_error))

            with ExitStack() as pending:
                pending.push(finish)
                for name in subdirectories:
                    os.replace(os.path.join(backup, name), os.path.join(stage, name))
                    moved.append(name)
                os.replace(stage, target_dir)
                published = True
                if commit is not None:
                    commit()
                if publication is not None:
                    publication.push(pending.pop_all())
        finally:
            if os.path.exists(stage) and not (backup and os.path.exists(backup)):
                shutil.rmtree(stage)
            # A failed rollback leaves its backup in place for recovery.


def archive_current_image_batch(target_dir, *, lock_root=None, publication=None):
    """Move current images into the next V* archive without publishing replacements."""
    image_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    with character_storage_lock(lock_root or target_dir):
        if not os.path.isdir(target_dir):
            return False
        current_images = [
            name for name in os.listdir(target_dir)
            if os.path.isfile(os.path.join(target_dir, name))
            and os.path.splitext(name)[1].lower() in image_exts
        ]
        if not current_images:
            return False
        with staged_image_batch(target_dir, lock_root=lock_root, publication=publication):
            pass
    return True


def validate_costume_info(info):
    """Validate supported costume fields while preserving extension metadata."""
    if not isinstance(info, dict):
        raise ValueError("Costume info must be an object")
    if any(not isinstance(key, str) for key in info):
        raise ValueError("Costume info keys must be strings")
    for field in COSTUME_TEXT_FIELDS:
        if field in info and not isinstance(info[field], str):
            raise ValueError(f"Costume field '{field}' must be a string")
    return dict(info)


def safe_relative_path(value: str, field: str = "path") -> str:
    """Validate a relative path sent by UI for resources below a known root."""
    if value is None:
        raise ValueError(f"{field} is required")
    normalized = str(value).strip().replace("\\", "/")
    if not normalized:
        raise ValueError(f"{field} is required")
    if is_absolute_path_any_os(normalized):
        raise ValueError(f"{field} must be relative")
    parts = [part for part in normalized.split("/") if part]
    if not parts or any(part in {".", ".."} for part in parts):
        raise ValueError(f"{field} contains invalid path traversal")
    if any("\0" in part for part in parts):
        raise ValueError(f"{field} contains invalid characters")
    return "/".join(parts)


def validate_privileged_request(request) -> None:
    """Validate state-changing VNCCS API calls from the same ComfyUI origin."""
    host = (request.headers.get("Host") or "").lower()
    sec_fetch_site = (request.headers.get("Sec-Fetch-Site") or "").lower()
    has_marker = request.headers.get(PRIVILEGED_REQUEST_HEADER) == PRIVILEGED_REQUEST_VALUE
    if sec_fetch_site == "cross-site":
        raise ValueError("cross-site privileged request rejected")
    # Fetch Metadata describes the browser-facing origin, before a reverse proxy
    # rewrites Host. Web pages cannot forge Sec-Fetch-* headers. Require our
    # non-simple header as well; never trust arbitrary forwarded host headers.
    proxy_same_origin = sec_fetch_site == "same-origin" and has_marker
    same_origin = False
    # Origin is authoritative; Referer is a fallback, not a second origin check.
    # Launchers and proxies can rewrite one header without rewriting the other.
    raw = request.headers.get("Origin")
    if raw is None:
        raw = request.headers.get("Referer")
    if raw is not None:
        parsed = urlparse(raw)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("invalid privileged request origin")
        if host and parsed.netloc.lower() == host:
            same_origin = True
        elif host and not proxy_same_origin:
            raise ValueError("cross-origin privileged request rejected")

    if has_marker:
        return

    if same_origin and sec_fetch_site in {"", "same-origin", "same-site", "none"}:
        return

    raise ValueError(f"missing {PRIVILEGED_REQUEST_HEADER} header")


def privileged_route(handler):
    """Apply the same origin check before any expensive or mutating handler."""
    @wraps(handler)
    async def guarded(request):
        try:
            validate_privileged_request(request)
        except ValueError as error:
            from aiohttp import web
            return web.json_response({"error": str(error)}, status=403)
        return await handler(request)
    return guarded


def character_dir(name: str) -> str:
    """Get character directory path."""
    return safe_join_under(base_output_dir(), ensure_safe_name(name, "character"))


def faces_dir(name: str, costume: str = "Naked", emotion: str = "neutral") -> str:
    """Get faces directory path."""
    return safe_join_under(
        character_dir(name),
        "Faces",
        ensure_safe_name(costume, "costume"),
        ensure_safe_name(emotion, "emotion"),
        "face_neutral",
    )


def sheets_dir(name: str, costume: str = "Naked", emotion: str = "neutral") -> str:
    """Get sheets directory path."""
    return safe_join_under(
        character_dir(name),
        "Sheets",
        ensure_safe_name(costume, "costume"),
        ensure_safe_name(emotion, "emotion"),
        "sheet_neutral",
    )


def sprites_dir(name: str, costume: str = "Naked", emotion: str = "neutral") -> str:
    """Get sprites directory path."""
    return safe_join_under(
        character_dir(name),
        "Sprites",
        ensure_safe_name(costume, "costume"),
        ensure_safe_name(emotion, "emotion"),
        "sprite_neutral",
    )


def ensure_character_structure(name: str, emotions: List[str] = None, main_dirs: List[str] = None) -> None:
    """Create basic character directory structure.
    
    Note: Emotion folders are NOT created here. They are created on-demand
    when images are actually saved.
    """
    if main_dirs is None:
        main_dirs = MAIN_DIRS
    
    char_path = character_dir(name)
    base_path = base_output_dir()
    group_paths = [safe_join_under(char_path, main_dir) for main_dir in main_dirs]
    naked_paths = [safe_join_under(char_path, main_dir, "Naked") for main_dir in main_dirs]
    
    if not os.path.exists(base_path):
        os.makedirs(base_path)
    
    if not os.path.exists(char_path):
        os.makedirs(char_path)
    
    for main_dir_path, naked_path in zip(group_paths, naked_paths):
        if not os.path.exists(main_dir_path):
            os.makedirs(main_dir_path)
        
        if not os.path.exists(naked_path):
            os.makedirs(naked_path)


def ensure_costume_structure(name: str, costume: str, emotions: List[str] = None) -> None:
    """Create costume directory structure.
    
    Note: Emotion folders are NOT created here. They are created on-demand
    when images are actually saved.
    """
    with pending_costume_folders(name, ensure_safe_name(costume, "costume")):
        pass


def remove_library_directory(directory):
    """Detach a complete library entry before attempting recursive cleanup under its owner's lock."""
    if os.path.islink(directory) or not os.path.isdir(directory):
        raise ValueError("Expected a saved directory without symbolic links")
    pending = os.path.join(os.path.dirname(directory), ".vnccs-delete-" + uuid.uuid4().hex)
    os.replace(directory, pending)
    try:
        shutil.rmtree(pending)
    except OSError as error:
        warning = f"Deleted successfully. Temporary files remain at {pending}: {error}"
        log_event("cleanup_warning", component="Storage", level="warning", message=warning)
        return warning


def list_characters(*, strict=False) -> List[str]:
    """Get list of existing characters from the current VNCCS character root."""
    base_path = base_output_dir()
    try:
        return sorted(d for d in os.listdir(base_path) if not d.startswith(".vnccs-delete-")
                      and os.path.isdir(os.path.join(base_path, d)))
    except FileNotFoundError:
        return []
    except OSError as exc:
        if strict:
            raise
        log_event('warning', component='Storage', level='warning', message=f"list_characters: failed to list new character path '{base_path}': {exc}", error=str(exc))
        return []


def generate_seed(value: int) -> int:
    """Generate seed. If value == 0, creates new 64-bit non-zero seed."""
    if value == 0:
        seed = random.getrandbits(64)
        if seed == 0:
            seed = random.getrandbits(64) or 1
        return seed
    return value


def inherit_seed(input_seed: int, upstream_seed: Optional[int]) -> int:
    """Inherit seed from upstream if input_seed == 0."""
    if input_seed != 0:
        return input_seed
    if upstream_seed and upstream_seed != 0:
        return upstream_seed
    return generate_seed(0)


def normalize_sex(raw: Optional[str]) -> str:
    """Normalize gender value."""
    if not raw:
        return "female"
    raw_lower = raw.lower().strip()
    if raw_lower in ["male", "man", "boy", "m"]:
        return "male"
    return "female"


def sex_positive_tokens(sex: str, mode: str = "default") -> List[str]:
    """Get positive tokens for gender."""
    if sex == "male":
        if mode == "creator":
            return ["1boy", "solo:2 male_focus"]
        else:
            return ["1boy", "male_focus"]
    else:
        return ["1girl"]


def sex_negative_tokens(sex: str, mode: str = "default") -> List[str]:
    """Get negative tokens for gender."""
    if sex == "male":
        if mode == "creator":
            return ["1girl", "girl", "woman", "femine", "breasts", "vagina", "boobs", "small breasts", "medium breasts", "big breasts", "erected", "erected_penis", "water_drop", "bra"]
        else:
            return ["1girl", "girl", "woman", "femine", "breasts", "vagina"]
    else:
        return ["1boy", "man", "penis", "dick"]


def apply_sex(sex: str, positive_prompt: str, negative_prompt: str) -> Tuple[str, str]:
    """Apply gender settings to prompts."""
    sex = normalize_sex(sex)
    
    pos_tokens = sex_positive_tokens(sex)
    for token in pos_tokens:
        positive_prompt += f", ({token})"
    
    neg_tokens = sex_negative_tokens(sex)
    if sex == "male":
        negative_prompt += f", (((({', '.join(neg_tokens)}))))"
    else:
        negative_prompt += f", {', '.join(neg_tokens)}"
    
    return positive_prompt, negative_prompt


def age_strength(age: int) -> float:
    """Calculate LoRA strength for age."""
    try:
        age_int = int(age)
    except (ValueError, TypeError):
        age_int = 18
    
    if age_int <= AGE_CONTROL_POINTS[0][0]:
        return AGE_CONTROL_POINTS[0][1]
    if age_int >= AGE_CONTROL_POINTS[-1][0]:
        return AGE_CONTROL_POINTS[-1][1]
    
    for (x0, y0), (x1, y1) in zip(AGE_CONTROL_POINTS, AGE_CONTROL_POINTS[1:]):
        if age_int <= x1:
            t = (age_int - x0) / (x1 - x0)
            return round(y0 + t * (y1 - y0), 3)
    
    return AGE_CONTROL_POINTS[-1][1]


def age_body_descriptor(age: int, sex: str) -> str:
    """Get body type descriptor by age."""
    try:
        age_int = int(age)
    except (ValueError, TypeError):
        return ""
    if sex == "female":
        if age_int <= 3:
            return "toddler girl"
        elif age_int <= 11:
            return "loli"
        elif age_int <= 18:
            return "teenager girl"
        elif age_int <= 24:
            return "young_adult woman"
        elif age_int <= 50:
            return "adult woman"
        elif age_int <= 60:
            return "old woman"
        else:
            return ""
    else:
        if age_int <= 3:
            return "toddler boy"
        elif age_int <= 11:
            return "shota"
        elif age_int <= 16:
            return "teenager boy"
        elif age_int <= 18:
            return "young_adult man"
        elif age_int <= 24:
            return "young_adult man"
        elif age_int <= 50:
            return "adult man"
        elif age_int <= 60:
            return "old man"
        else:
            return ""


def append_age(positive_prompt: str, age: int, sex: str) -> str:
    """Add age descriptors to prompt."""
    try:
        age_int = int(age)
    except (ValueError, TypeError):
        age_int = 18
    
    positive_prompt += f", {age_int}yo"
    
    body_desc = age_body_descriptor(age_int, sex)
    if body_desc:
        positive_prompt += f", {body_desc}"
    
    return positive_prompt


def config_path(character_name: str) -> str:
    """Get character config file path."""
    character_name = ensure_safe_name(character_name, "character")
    return safe_join_under(character_dir(character_name), f"{character_name}_config.json")


def load_config(character_name: str, *, strict=False) -> Optional[Dict[str, Any]]:
    """Load character configuration."""
    config_file = config_path(character_name)
    try:
        with open(config_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if strict and (not isinstance(data, dict) or any(
            key in data and not isinstance(data[key], dict) for key in ("character_info", "costumes")
        )):
            raise ValueError("Invalid character configuration structure")
        if strict and "costume_ids" in data and (not isinstance(data["costume_ids"], dict)
                or any(not isinstance(value, str) for value in data["costume_ids"].values())):
            raise ValueError("Invalid costume storage identities")
        return data
    except FileNotFoundError:
        return None
    except Exception as e:
        if strict:
            raise OSError(f"Cannot read configuration for '{character_name}': {e}") from e
        log_event('warning', component='Storage', level='warning', message=f'Error loading configuration {character_name}: {e}', error=str(e))
    return None


@contextmanager
def atomic_output_path(path):
    """Publish a completed file without truncating the previous version."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{os.path.basename(path)}.", suffix=".tmp", dir=directory)
    os.close(descriptor)
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        except OSError as error:
            log_event("cleanup_warning", component="Storage", level="warning", truncate=False,
                      message="Could not remove temporary output file",
                      path=temporary, error=str(error))


def save_config(character_name: str, data: Dict[str, Any]) -> str:
    """Save character configuration."""
    char_dir = character_dir(character_name)
    if not os.path.exists(char_dir):
        os.makedirs(char_dir, exist_ok=True)
    
    config_file = config_path(character_name)
    try:
        with atomic_output_path(config_file) as temporary:
            with open(temporary, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=4)
        return config_file
    except Exception as e:
        log_event('warning', component='Storage', level='warning', message=f'Error saving configuration {character_name}: {e}', error=str(e))
        return ""


def load_character_info(character_name: str) -> Optional[Dict[str, Any]]:
    """Load character info with sex/gender unification."""
    config = load_config(character_name)
    if not config:
        return None
    
    if not isinstance(config, dict):
        raise ValueError("Character config must be an object")
    char_info = config.get("character_info", {})
    if not isinstance(char_info, dict):
        raise ValueError("Character profile must be an object")
    
    sex = char_info.get("sex") or char_info.get("gender")
    if sex:
        char_info["sex"] = normalize_sex(sex)
        char_info["gender"] = char_info["sex"]
    
    return char_info


def normalize_hair_tags(hair: str) -> str:
    """Ensure free-form hair input mentions hair."""
    if not hair:
        return ""

    normalized = str(hair).strip()
    if not normalized:
        return ""
    if "hair" not in normalized.lower():
        normalized = f"{normalized} hair"
    return normalized


def build_face_details(char_info: Dict[str, Any]) -> str:
    """Build face_details string from character info."""
    details_parts = []
    
    sex = char_info.get("sex") or char_info.get("gender")
    if sex == "male":
        details_parts.append("1boy")
    else:
        details_parts.append("1girl")
    
    if char_info.get("race"):
        details_parts.append(f"{char_info['race']} race")
    
    if char_info.get("eyes"):
        eyes = str(char_info["eyes"])
        details_parts.append(eyes if re.search(r"\beyes\b", eyes, re.IGNORECASE) else f"{eyes} eyes")
    
    hair = normalize_hair_tags(char_info.get("hair", ""))
    if hair:
        details_parts.append(hair)
    
    if char_info.get("face"):
        details_parts.append(f"{char_info['face']} face")
    
    if char_info.get("skin_color"):
        details_parts.append(f"{char_info['skin_color']} skin")
    
    if char_info.get("additional_details"):
        details = char_info["additional_details"]
        details_parts.append(", ".join(str(item) for item in details) if isinstance(details, list) else str(details))
    
    
    return ",".join([p for p in details_parts if p])


def dedupe_tokens(line: str) -> str:
    """Remove duplicate tokens from prompt string."""
    if not line:
        return line
    
    parts = []
    seen = set()
    
    for segment in line.split(','):
        token = segment.strip()
        if not token:
            continue
        if token not in seen:
            seen.add(token)
            parts.append(token)
    
    return ','.join(parts)


def load_costume_info(character_name: str, costume_name: str) -> Dict[str, Any]:
    """Load character costume info."""
    config = load_config(character_name, strict=True)
    if not config:
        return {}
    costumes = config.get("costumes", {})
    return validate_costume_info(costumes.get(costume_name, {}))


def require_existing_costume(character_name: str, costume_name: str) -> None:
    """Reject deleted selections while retaining legacy sprite-only costumes."""
    character_name = ensure_safe_name(character_name, "character")
    costume_name = ensure_safe_name(costume_name, "costume")
    root = character_dir(character_name)
    with character_storage_lock(root):
        config = load_config(character_name, strict=True) or {}
        if costume_name in config.get("costumes", {}):
            return
        if not os.path.isdir(safe_join_under(root, "Sprites", costume_name)):
            raise ValueError(f"Costume '{costume_name}' no longer exists. Reload the costume selection before generating.")


def json_revision(info, identity=""):
    value = [identity, info] if identity else info
    content = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return f'"{hashlib.sha256(content).hexdigest()}"'


costume_revision = json_revision


def load_costume_snapshot(character_name, costume_name):
    with character_storage_lock(character_dir(character_name)):
        config = load_config(character_name, strict=True) or {}
        info = validate_costume_info(config.get("costumes", {}).get(costume_name, {}))
        return info, json_revision(info, config.get("costume_ids", {}).get(costume_name, ""))


@contextmanager
def pending_costume_folders(character, costume):
    """Remove only the empty directories created by a failed save."""
    root = character_dir(character)
    folders = [safe_join_under(root, group, costume) for group in MAIN_DIRS]
    created = []
    try:
        for folder in folders:
            for directory in (root, os.path.dirname(folder), folder):
                if not os.path.isdir(directory):
                    os.makedirs(directory, exist_ok=True)
                    created.append(directory)
        yield
    except BaseException:
        for directory in reversed(created):
            try:
                os.rmdir(directory)
            except OSError:
                pass  # Never remove contents supplied by another operation.
        raise


def save_costume_info(character_name: str, costume_name: str, costume_data: Dict[str, Any]) -> bool:
    """Save character costume info."""
    costume_data = validate_costume_info(costume_data)
    with character_storage_lock(character_dir(character_name)):
        config = load_config(character_name, strict=True)
        if not config:
            config = {"character_info": {}, "costumes": {}}
        if "costumes" not in config:
            config["costumes"] = {}
        identities = config.setdefault("costume_ids", {})
        if costume_name not in config["costumes"] or costume_name not in identities:
            identities[costume_name] = uuid.uuid4().hex
        config["costumes"][costume_name] = {**config["costumes"].get(costume_name, {}), **costume_data}
        return save_config(character_name, config) != ""


def save_costume_entry(character, costume, info, *, create):
    """Check ownership and publish metadata and directories under the same character lock."""
    root = character_dir(character)
    with character_storage_lock(root):
        if not os.path.isdir(root):
            raise FileNotFoundError("The selected character no longer exists. Reload the character list.")
        saved = (load_config(character, strict=True) or {}).get("costumes", {})
        if create:
            key = costume.casefold()
            names = {"original", "naked", *(name.casefold() for name in saved)}
            for group in MAIN_DIRS:
                folder = safe_join_under(root, group)
                if os.path.isdir(folder):
                    names.update(name.casefold() for name in os.listdir(folder))
            if key in names:
                raise FileExistsError(f"Costume '{costume}' already exists. Choose a new name or edit the existing costume.")
        elif costume not in saved and not os.path.isdir(safe_join_under(root, "Sprites", costume)):
            raise FileNotFoundError("This costume no longer exists. Select or create a costume before saving. Your local draft is retained.")
        with pending_costume_folders(character, costume):
            if not save_costume_info(character, costume, info):
                raise OSError(f"Could not save costume '{costume}'. Check storage permissions and free space.")
        return load_costume_snapshot(character, costume)[1]


def costume_cache_name(name):
    # Legacy names with spaces and literal underscores used the same underscored path.
    return name.replace(" ", "_") + ("." + hashlib.sha256(name.encode()).hexdigest()[:16] if " " in name else "")


def delete_costume(character_name: str, costume_name: str) -> Optional[str]:
    """Remove an editable costume, restoring its files if publication fails."""
    character_name = ensure_safe_name(character_name, "character")
    costume_name = ensure_safe_name(costume_name, "costume")
    if costume_name.casefold() in {"naked", "original"}:
        raise ValueError("Cannot delete base sprite set.")
    root = character_dir(character_name)
    with character_storage_lock(root):
        config = load_config(character_name, strict=True)
        costumes = config.get("costumes", {}) if config is not None else {}
        cache_name = costume_name.replace(" ", "_")
        # Legacy preview names can be shared by costumes such as "Red Dress"
        # and "Red_Dress". Keep that cache while another costume uses it.
        shared_cache = any(
            name != costume_name and name.replace(" ", "_").casefold() == cache_name.casefold()
            for name in list_costumes(character_name)
        )
        paths = [safe_join_under(root, group, costume_name) for group in MAIN_DIRS]
        current_cache = costume_cache_name(costume_name)
        if current_cache != cache_name:
            paths.extend([safe_join_under(root, "cache", f"preview_{current_cache}.png"),
                          safe_join_under(root, "cache", f"preview_info_{current_cache}.json")])
        if not shared_cache:
            paths.extend([
                safe_join_under(root, "cache", f"preview_{cache_name}.png"),
                safe_join_under(root, "cache", f"preview_info_{cache_name}.json"),
            ])
        # Reject aliases even when their resolved destination is inside the root.
        # A costume symlink must never let deletion touch a protected base set.
        if any(os.path.islink(path) for path in [root, config_path(character_name), *paths,
                                                *(os.path.dirname(path) for path in paths)]):
            raise ValueError("Cannot delete a costume through symbolic links.")
        existing = [path for path in paths if os.path.lexists(path)]
        if costume_name not in costumes and not existing:
            raise FileNotFoundError(f"Costume '{costume_name}' was not found.")
        staging = tempfile.mkdtemp(prefix=".vnccs-delete-", dir=root)
        moved = []
        try:
            for index, path in enumerate(existing):
                backup = os.path.join(staging, str(index))
                os.replace(path, backup)
                moved.append((path, backup))
            if costume_name in costumes:
                del costumes[costume_name]
                config.get("costume_ids", {}).pop(costume_name, None)
                if not save_config(character_name, config):
                    raise OSError(f"Could not save configuration after deleting '{costume_name}'.")
        except BaseException:
            for path, backup in reversed(moved):
                os.replace(backup, path)
            os.rmdir(staging)
            raise
        try:
            shutil.rmtree(staging)
        except OSError as error:
            warning = (
                f"Costume '{costume_name}' was deleted. Some removed files remain at '{staging}': {error}. "
                "Check storage permissions, then remove that temporary directory."
            )
            log_event("warning", component="Storage", level="warning", message=f'{warning}')
            return warning
        return None


def list_costumes(character_name: str) -> List[str]:
    """Get list of available costumes for character."""
    costumes = ["Naked"]
    
    config = load_config(character_name)
    if config:
        costumes_dict = config.get("costumes", {})
        for c in costumes_dict.keys():
            if c not in costumes:
                costumes.append(c)
    
    char_dir = character_dir(character_name)
    sprites_dir_path = os.path.join(char_dir, "Sprites")
    if os.path.exists(sprites_dir_path):
        try:
            for item in os.listdir(sprites_dir_path):
                item_path = os.path.join(sprites_dir_path, item)
                if os.path.isdir(item_path) and item not in costumes:
                    costumes.append(item)
        except OSError as exc:
            log_event('warning', component='Storage', level='warning', message=f"Failed to scan Sprites costumes for '{character_name}': {exc}", error=str(exc))
    
    return costumes


create_costume_folders = ensure_costume_structure


def indexed_pose_paths(paths, *, numbered_only=False):
    """Keep generated pose IDs stable across gaps. Old unnumbered sprites retain their list positions."""
    result = {}
    for position, path in enumerate(paths, 1):
        match = re.fullmatch(r"sprite_pose_(\d+)\.(png|webp|jpe?g|bmp)", os.path.basename(path), re.IGNORECASE)
        if not match and numbered_only:
            continue
        index = int(match[1]) if match else position
        if index <= 0 or index in result:
            raise ValueError(f"Ambiguous or invalid sprite number {index} in {os.path.dirname(path)}")
        result[index] = path
    return dict(sorted(result.items()))


def list_pose_preview_files(character_name, costume=None):
    try:
        base_char_path = character_dir(character_name)
        sprite_roots = []
        if costume:
            costume = ensure_safe_name(costume, "costume")
            sprite_roots.extend([
                os.path.join(base_char_path, "Sprites", costume, "Neutral"),
                os.path.join(base_char_path, "Sprites", costume, "neutral"),
                os.path.join(base_char_path, "Sprites", costume),
            ])
        sprite_roots.extend([
            os.path.join(base_char_path, "Sprites", "Naked", "Neutral"),
            os.path.join(base_char_path, "Sprites", "Naked", "neutral"),
            os.path.join(base_char_path, "Sprites", "Original", "Neutral"),
            os.path.join(base_char_path, "Sprites", "Original", "neutral"),
            os.path.join(base_char_path, "Sprites", "Naked"),
            os.path.join(base_char_path, "Sprites", "Original"),
        ])
        log_event("pose_preview_scan", component="Creator", level="debug", character=character_name, costume=costume)

        image_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        files = []
        for poses_dir in sprite_roots:
            try:
                poses_dir = safe_join_under(base_char_path, os.path.relpath(poses_dir, base_char_path))
            except ValueError:
                continue
            if not os.path.isdir(poses_dir):
                continue
            root_files = []
            for filename in os.listdir(poses_dir):
                if os.path.splitext(filename)[1].lower() not in image_exts:
                    continue
                try:
                    path = safe_join_under(base_char_path, os.path.relpath(os.path.join(poses_dir, filename), base_char_path))
                except ValueError:
                    continue
                if os.path.isfile(path):
                    root_files.append(path)
            if root_files:
                files = sorted(root_files)
                break
        log_event("pose_preview_list", component="Creator", level="debug", character=character_name, count=len(files))
        return files
    except Exception as e:
        log_event('warning', component='Creator', level='warning', message=f'Pose Preview List Failed: {e}', error=str(e))
        return []
