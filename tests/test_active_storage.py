"""Disk publication and validation stay testable without the model runtime."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

import utils
from nodes.preview_runtime import run_wizard_job


@pytest.mark.parametrize("phase", ["write", "replace"])
@pytest.mark.parametrize("cleanup_error", [None, PermissionError("File is in use"), OSError("Cleanup I/O failure")])
def test_atomic_output_preserves_original_failure(tmp_path, monkeypatch, caplog, phase, cleanup_error):
    target = tmp_path / "cache.pt"
    target.write_bytes(b"previous")
    original_error = RuntimeError("Tensor serialization failed") if phase == "write" else OSError("Atomic replacement failed")

    def fail_replace(source, destination):
        raise original_error

    def fail_cleanup(path):
        raise cleanup_error

    if phase == "replace":
        monkeypatch.setattr(utils.os, "replace", fail_replace)
    if cleanup_error is not None:
        monkeypatch.setattr(utils.os, "unlink", fail_cleanup)

    with pytest.raises(type(original_error)) as raised:
        with utils.atomic_output_path(target) as temporary:
            Path(temporary).write_bytes(b"partial")
            if phase == "write":
                raise original_error

    assert raised.value is original_error
    assert target.read_bytes() == b"previous"
    assert Path(temporary).exists() == (cleanup_error is not None)
    warnings = [record.vnccs for record in caplog.records if record.name == "VNCCS"]
    if cleanup_error is None:
        assert not warnings
    else:
        assert len(warnings) == 1
        assert warnings[0]["event"] == "cleanup_warning"
        assert warnings[0]["path"] == temporary
        assert warnings[0]["error"] == str(cleanup_error)


def test_atomic_output_publishes_completed_file_without_residue(tmp_path):
    target = tmp_path / "cache.pt"
    target.write_bytes(b"previous")
    with utils.atomic_output_path(target) as temporary:
        Path(temporary).write_bytes(b"complete")
        assert target.read_bytes() == b"previous"
    assert target.read_bytes() == b"complete"
    assert list(tmp_path.iterdir()) == [target]


def test_paths_reject_symlink_escape_and_portable_traversal(tmp_path):
    root, outside = tmp_path / "root", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (root / "escape").symlink_to(outside, target_is_directory=True)
    for path in ("escape/file.png", "../outside/file.png", "..\\outside\\file.png", "C:\\outside\\file.png"):
        with pytest.raises(ValueError):
            utils.safe_join_under(str(root), path)


@pytest.mark.parametrize("operation", ["read", "write"])
def test_character_config_rejects_external_file_symlinks(tmp_path, monkeypatch, operation):
    root = tmp_path / "characters"
    character = root / "Alice"
    character.mkdir(parents=True)
    outside = tmp_path / "outside.json"
    original = b'{"private": "must stay outside the character library"}'
    outside.write_bytes(original)
    config = character / "Alice_config.json"
    config.symlink_to(outside)
    monkeypatch.setattr(utils, "base_output_dir", lambda: str(root))
    with pytest.raises(ValueError, match="outside allowed directory"):
        if operation == "read":
            utils.load_config("Alice", strict=True)
        else:
            utils.save_config("Alice", {"character_info": {}})
    assert outside.read_bytes() == original
    assert config.is_symlink()


@pytest.mark.parametrize("group", utils.MAIN_DIRS)
@pytest.mark.parametrize("kind", ["character", "costume"])
@pytest.mark.parametrize("redirect_group", [True, False])
def test_structure_helpers_validate_all_paths_before_creating_directories(tmp_path, monkeypatch, group, kind, redirect_group):
    root, outside = tmp_path / "characters", tmp_path / "outside"
    character = root / "Alice"
    character.mkdir(parents=True)
    outside.mkdir()
    destination = character / group
    if not redirect_group:
        destination.mkdir()
        destination /= "Naked" if kind == "character" else "Coat"
    destination.symlink_to(outside, target_is_directory=True)
    before = set(root.rglob("*"))
    monkeypatch.setattr(utils, "base_output_dir", lambda: str(root))
    with pytest.raises(ValueError, match="outside allowed directory"):
        if kind == "character":
            utils.ensure_character_structure("Alice")
        else:
            utils.ensure_costume_structure("Alice", "Coat")
    assert set(root.rglob("*")) == before
    assert not list(outside.iterdir())


def test_invalid_costume_data_never_writes_config(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "base_output_dir", lambda: str(tmp_path))
    for value in ([], "shirt", {"top": []}, {"negative_prompt": None}):
        with pytest.raises(ValueError):
            utils.save_costume_info("Alice", "Coat", value)
    assert not list(tmp_path.iterdir())
    utils.save_costume_info("Alice", "Coat", {"top": "silk", "extension": {"id": 1}})
    assert utils.load_costume_info("Alice", "Coat")["extension"] == {"id": 1}


def test_failed_image_preparation_keeps_current_batch(tmp_path):
    target = tmp_path / "Neutral"
    target.mkdir()
    (target / "old.png").write_bytes(b"old")
    with pytest.raises(OSError, match="disk full"):
        with utils.staged_image_batch(str(target)) as stage:
            Path(stage, "new.png").write_bytes(b"partial")
            raise OSError("disk full")
    assert list(target.iterdir()) == [target / "old.png"]
    assert (target / "old.png").read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [target]


def test_failed_publication_restores_current_batch(tmp_path, monkeypatch):
    target = tmp_path / "Neutral"
    target.mkdir()
    (target / "old.png").write_bytes(b"old")
    replace = utils.os.replace

    def fail_stage(source, destination):
        if Path(source).name.startswith(".vnccs-sprites-") and Path(destination) == target:
            raise OSError("publication failed")
        return replace(source, destination)

    monkeypatch.setattr(utils.os, "replace", fail_stage)
    with pytest.raises(OSError, match="publication failed"):
        with utils.staged_image_batch(str(target)) as stage:
            Path(stage, "new.png").write_bytes(b"new")
    assert (target / "old.png").read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [target]


def test_successful_publication_versions_current_and_preserves_archives(tmp_path):
    target = tmp_path / "Neutral"
    (target / "V1").mkdir(parents=True)
    (target / "V1" / "first.png").write_bytes(b"first")
    (target / "old.png").write_bytes(b"old")
    with utils.staged_image_batch(str(target)) as stage:
        Path(stage, "new.png").write_bytes(b"new")
    assert (target / "new.png").read_bytes() == b"new"
    assert (target / "V2" / "old.png").read_bytes() == b"old"
    assert (target / "V1" / "first.png").read_bytes() == b"first"
    assert not (target / "old.png").exists()
    assert list(tmp_path.iterdir()) == [target]


def test_publication_preserves_lowercase_archives_on_case_insensitive_filesystems(tmp_path, monkeypatch):
    target = tmp_path / "Neutral"
    (target / "v1").mkdir(parents=True)
    (target / "v1" / "first.png").write_bytes(b"first")
    (target / "old.png").write_bytes(b"old")
    lexists = utils.os.path.lexists

    def case_insensitive_lexists(path):
        candidate = Path(path)
        if candidate.parent == target:
            return any(entry.name.casefold() == candidate.name.casefold() for entry in target.iterdir())
        return lexists(path)

    monkeypatch.setattr(utils.os.path, "lexists", case_insensitive_lexists)
    with utils.staged_image_batch(str(target)) as stage:
        Path(stage, "new.png").write_bytes(b"new")
    assert (target / "v1" / "first.png").read_bytes() == b"first"
    assert (target / "V2" / "old.png").read_bytes() == b"old"
    assert (target / "new.png").read_bytes() == b"new"
    assert not (target / "old.png").exists()
    assert list(tmp_path.iterdir()) == [target]


def test_grouped_publication_restores_both_families_without_copying_history(tmp_path, monkeypatch):
    roots = [tmp_path / name for name in ("one", "two")]
    for root in roots:
        (root / "V1").mkdir(parents=True)
        (root / "V1" / "archive.png").write_bytes(b"history")
        (root / "current.png").write_bytes(b"old")
    monkeypatch.setattr(utils.shutil, "copytree", lambda *args, **kwargs: pytest.fail("Traversed history"))
    with pytest.raises(OSError, match="later write"):
        with utils.image_publication(tmp_path) as group:
            for root in roots:
                with utils.staged_image_batch(root, publication=group, lock_root=tmp_path) as stage:
                    Path(stage, "current.png").write_bytes(b"new")
            raise OSError("later write")
    for root in roots:
        assert (root / "current.png").read_bytes() == b"old"
        assert (root / "V1" / "archive.png").read_bytes() == b"history"
        assert not (root / "V2").exists()


def test_archive_current_image_batch_retires_only_active_images(tmp_path):
    target = tmp_path / "Original" / "Neutral"
    (target / "V1").mkdir(parents=True)
    (target / "V1" / "first.png").write_bytes(b"first")
    (target / "old.png").write_bytes(b"old")

    assert utils.archive_current_image_batch(str(target), lock_root=str(tmp_path)) is True
    assert (target / "V1" / "first.png").read_bytes() == b"first"
    assert (target / "V2" / "old.png").read_bytes() == b"old"
    assert not list(target.glob("*.png"))
    assert utils.archive_current_image_batch(str(target), lock_root=str(tmp_path)) is False
    assert not (target / "V3").exists()


def test_base_generator_retires_original_only_after_publishing_naked():
    source = (Path(__file__).resolve().parents[1] / "nodes" / "character_generator.py").read_text(encoding="utf-8")
    base_process, clone_source = source.split('@logged_operation("CharacterGenerator", "generate")', 1)[1].split(
        "class VNCCS_CharacterCloneGenerator", 1
    )
    publish = base_process.index("saved_paths = self._save_final_sprites(")
    retire = base_process.index("archive_current_image_batch(")
    assert publish < retire
    assert "archive_current_image_batch(" not in clone_source.split("class VNCCS_ClothesGenerator", 1)[0]


def test_regeneration_retains_other_current_images(tmp_path):
    target = tmp_path / "Neutral"
    target.mkdir()
    for name in ("one.png", "two.png"):
        (target / name).write_bytes(b"old")
    with utils.staged_image_batch(str(target), version_existing=False) as stage:
        Path(stage, "one.png").write_bytes(b"new")
    assert (target / "one.png").read_bytes() == b"new"
    assert (target / "two.png").read_bytes() == b"old"


def test_post_commit_cleanup_warns_without_rejecting_published_images(tmp_path, monkeypatch, caplog):
    target = tmp_path / "Neutral"
    target.mkdir()
    (target / "old.png").write_bytes(b"old")
    remove = utils.shutil.rmtree
    def deny_backup(path, **kwargs):
        if ".vnccs-rollback-" in str(path):
            raise PermissionError("Backup is locked")
        return remove(path, **kwargs)
    monkeypatch.setattr(utils.shutil, "rmtree", deny_backup)
    with utils.staged_image_batch(str(target)) as stage:
        Path(stage, "new.png").write_bytes(b"new")
    assert (target / "new.png").read_bytes() == b"new"
    assert (target / "V1" / "old.png").read_bytes() == b"old"
    backups = list(tmp_path.glob(".vnccs-rollback-*"))
    assert len(backups) == 1
    assert str(backups[0]) in caplog.text












def test_wizard_worker_keeps_event_loop_responsive_and_scopes_events(monkeypatch):
    import threading
    import server

    started, release = threading.Event(), threading.Event()
    events = []
    monkeypatch.setattr(server.PromptServer.instance, "send_sync", lambda name, data: events.append((name, data)), raising=False)

    def inference(payload):
        started.set()
        assert release.wait(2)
        return SimpleNamespace(status=200)

    async def run():
        job = asyncio.create_task(run_wizard_job(inference, {"node_id": "17", "request_id": "request"}, "character"))
        try:
            for _ in range(100):
                await asyncio.sleep(0.002)
                if started.is_set():
                    break
            assert started.is_set(), "Inference did not start"
            assert not job.done(), "The event loop must run while inference is pending"
        finally:
            release.set()
        assert (await job).status == 200

    asyncio.run(run())
    assert [data["status"] for _, data in events] == ["queued", "running", "done"]
    assert all(name == "vnccs.wizard.stage" and data["node_id"] == "17" and data["request_id"] == "request" for name, data in events)


@pytest.mark.parametrize("existing", [False, True])
def test_metadata_commit_failure_restores_the_image_directory(tmp_path, existing):
    target = tmp_path / "Images"
    if existing:
        (target / "V1").mkdir(parents=True)
        (target / "V1" / "older.png").write_bytes(b"older")
        (target / "current.png").write_bytes(b"current")
    before = {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    def fail():
        assert (target / "new.png").read_bytes() == b"new"
        raise OSError("JSON commit failed")
    with pytest.raises(OSError, match="JSON commit failed"):
        with utils.staged_image_batch(str(target), commit=fail) as stage:
            Path(stage, "new.png").write_bytes(b"new")
    assert {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before
    assert sorted(path.name for path in tmp_path.iterdir()) == (["Images"] if existing else [])
