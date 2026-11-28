"""Cross-owner CG contracts without importing Utils, Torch or model weights."""

from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys

import pytest
from PIL import Image

from helpers.backend_package import service_package

load = service_package("vnccs_cg_migration_test")
bridge = load("nodes.cg_creator")
storage = load("nodes.cg_creator")
owner = storage.background
CAMERA = {"position": [0, 0, 3], "target": [0, 0, 0], "up": [0, 1, 0], "fov": 60}


@pytest.fixture
def library(monkeypatch, tmp_path):
    monkeypatch.setattr(storage, "root", lambda: tmp_path / "library")
    monkeypatch.setattr(owner, "root", storage.root)
    return tmp_path


def test_unavailable_factory_is_reported_without_importing_it(monkeypatch):
    import nodes
    for node in (None, type("OldFactory", (), {})):
        monkeypatch.setattr(nodes, "NODE_CLASS_MAPPINGS", {"VNCCS_3DFactory": node}, raising=False)
        with pytest.raises(RuntimeError, match="3D Factory runtime is unavailable"):
            bridge.provider()
        assert "error" in bridge.frontend_configuration()


@pytest.mark.parametrize("has_registration", [False, True])
def test_registered_factory_without_cg_provider_reuses_its_loaded_runtime(monkeypatch, tmp_path, has_registration):
    import nodes
    package = ModuleType("installed_utils.nodes.factory3d")
    package.runtime = SimpleNamespace(_model_operation_lock=lambda: lock)
    package.storage = SimpleNamespace(_generation_settings=lambda settings: settings)
    module = ModuleType(package.__name__ + ".node")
    module.__package__ = package.__name__
    extension_root = tmp_path / "renamed-utils"
    implementation = "backend/runtime" if has_registration else "nodes/factory3d"
    module.__file__ = str(extension_root / implementation / "node.py")
    factory = type("VNCCS_3DFactory", (), {"__module__": module.__name__})
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(nodes, "NODE_CLASS_MAPPINGS", {"VNCCS_3DFactory": factory}, raising=False)
    if has_registration:
        factory.RELATIVE_PYTHON_MODULE = "custom_nodes.renamed-utils"
    monkeypatch.setattr(nodes, "LOADED_MODULE_DIRS", {"renamed-utils": extension_root}, raising=False)
    web_root = extension_root / "web"
    (web_root / "factory3d").mkdir(parents=True)
    for name in ("viewer.js", "editor_commands.mjs", "styles.css"):
        (web_root / "factory3d" / name).touch()
    mounts = {"comfyui-image-compare": tmp_path / "comfyui-image-compare", "Installed Utils": web_root}
    monkeypatch.setattr(nodes, "EXTENSION_WEB_DIRS", mounts, raising=False)
    lock = object()
    value = bridge.provider()
    assert value["runtime"] is package.runtime
    assert value["storage"] is package.storage
    assert bridge.model_operation_lock() is lock
    assert bridge.model_settings({"provider": "pixal3d"})["provider"] == "worldmirror"
    expected = {"version": 1, "module_url": "/extensions/vnccs-cg-factory/factory3d/viewer.js"}
    assert bridge.frontend_configuration() == expected
    del mounts["Installed Utils"]
    assert bridge.frontend_configuration() == expected


def test_provider_discovery_uses_registered_mount_instead_of_checkout_name(monkeypatch, tmp_path):
    import nodes
    value = {"version": 1, "storage": object(), "runtime": object(), "web_root": tmp_path / "web"}
    assets = value["web_root"] / "factory3d"
    assets.mkdir(parents=True)
    for name in ("viewer.js", "editor_commands.mjs", "styles.css"):
        (assets / name).touch()
    factory = type("Factory", (), {"cg_provider": classmethod(lambda cls: value)})
    monkeypatch.setattr(nodes, "NODE_CLASS_MAPPINGS", {"VNCCS_3DFactory": factory}, raising=False)
    monkeypatch.setattr(nodes, "EXTENSION_WEB_DIRS", {"Renamed Utils": value["web_root"]}, raising=False)
    assert bridge.provider() is value
    assert bridge.frontend_configuration() == {"version": 1, "module_url": "/extensions/vnccs-cg-factory/factory3d/viewer.js"}
    (assets / "viewer.js").unlink()
    assert bridge.frontend_configuration() == {
        "version": 1, "error": "The installed 3D Factory web extension is missing factory3d/viewer.js.",
    }
    value["version"] = 2
    with pytest.raises(RuntimeError, match="Unsupported"):
        bridge.provider()


def test_background_regeneration_invalidates_model_and_preserves_independent_cg(library):
    document = owner.create_background("Room", {"description": "Original background"})
    document = owner.add_image(document["background_id"], Image.new("RGB", (64, 32), "red"), {})
    image_id = document["selected_image_id"]
    old_source = owner.image_path(document["background_id"], image_id).read_bytes()
    source = library / "factory-scene"
    source.mkdir()
    (source / "model.ply").write_bytes(b"immutable model fixture")
    scene = {"camera": CAMERA, "objects": [{"object_id": "d" * 32, "files": {"ply": "model.ply"}}]}
    document = storage.commit_model(document["background_id"], image_id, source, scene, {}, document["revision"])
    model_id = document["models"][0]["model_id"]
    image = Image.new("RGB", (64, 32), "blue")
    document = storage.commit_cg(document["background_id"], "View", image, image, CAMERA, model_id, document["revision"])
    cg_id = document["cgs"][0]["cg_id"]
    document = owner.save_background(document["background_id"], {"description": "New authored settings"})
    document = owner.add_image(document["background_id"], Image.new("RGB", (64, 32), "green"), {})
    assert document["selected_image_id"] == image_id
    assert owner.image_path(document["background_id"], image_id).read_bytes() != old_source
    assert storage.cg_image_path(document["background_id"], cg_id).is_file()
    loaded = storage.load_background(document["background_id"])
    assert loaded["models"] == []
    assert loaded["cgs"][0]["model_id"] == model_id


def test_cg_reads_recover_the_background_publication_journal(library, monkeypatch):
    document = owner.create_background("Room")
    calls = []
    recover = owner._recover_set_publication
    monkeypatch.setattr(owner, "_recover_set_publication", lambda directory: (calls.append(directory), recover(directory)))
    assert storage.load_background(document["background_id"]) == document
    assert calls == [storage.root() / "Room"]
