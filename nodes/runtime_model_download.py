"""Install pinned node-owned weights in ComfyUI's model directories."""

from functools import lru_cache
import hashlib
import os
import tempfile

from huggingface_hub import hf_hub_download

from ..operation_logger import log_stage
from ..utils import _safe_get_model_folder_paths, character_storage_lock, get_full_path_agnostic, safe_join_under


@lru_cache(maxsize=32)
def _digest(path, identity):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_managed_file(path, sha256):
    stat = os.stat(path)
    identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    if _digest(path, identity) != sha256:
        raise ValueError(f"Existing weights at {path} did not match the pinned file. The file has been preserved.")


def ensure_runtime_model(category, name, *, repo_id, filename, revision, sha256):
    import folder_paths

    roots = _safe_get_model_folder_paths(folder_paths, category)
    root = roots[0] if roots else safe_join_under(folder_paths.models_dir, category)
    target = safe_join_under(root, name)
    with character_storage_lock(target):
        existing = get_full_path_agnostic(folder_paths, category, name, require_exists=True)
        if existing and os.path.isfile(existing):
            _verify_managed_file(existing, sha256)
            return name
        if os.path.isfile(target):
            _verify_managed_file(target, sha256)
            return name
        log_stage("download", component="RuntimeModel", file=filename, repository=repo_id)
        cached = hf_hub_download(repo_id=repo_id, filename=filename, revision=revision, token=False)
        directory = os.path.dirname(target)
        os.makedirs(directory, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=".vnccs-model-", suffix=".part", dir=directory)
        try:
            digest = hashlib.sha256()
            with os.fdopen(descriptor, "wb") as output, open(cached, "rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
                    output.write(chunk)
            if digest.hexdigest() != sha256:
                raise ValueError(f"Downloaded weights for {name} did not match the pinned file")
            try:
                os.link(temporary, target)
            except FileExistsError:
                if not os.path.isfile(target):
                    raise
                _verify_managed_file(target, sha256)
            except OSError as error:
                raise OSError(f"Could not install {name} safely. The model directory must support hard links: {directory}") from error
        finally:
            os.unlink(temporary)
    return name
