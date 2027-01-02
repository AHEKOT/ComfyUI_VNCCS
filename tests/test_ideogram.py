"""Ideogram asset ownership and RGBA behavior with isolated model doubles."""

import pytest

from nodes import ideogram


@pytest.mark.parametrize("relative", ["first/a.safetensors", "other/subdir/b.safetensors"])
def test_rgba_uses_only_installed_catalog_weights(monkeypatch, tmp_path, relative):
    cc = ideogram.cc
    catalog = {"lora": [{"name": ideogram.RGBA_LORA_NAME, "kind": "Ideogram4.6",
                         "local_path": f"models/loras/{relative}", "type": "Helper"}]}
    monkeypatch.setattr(cc.folder_paths, "get_folder_paths", lambda category: [str(tmp_path)])
    monkeypatch.setattr(cc, "_apply_lora_standard", lambda *args: (args, None))
    monkeypatch.setattr(cc, "_download_with_progress", lambda *a, **kw: pytest.fail("Unexpected download"))
    monkeypatch.setattr(ideogram, "ensure_runtime_model", lambda *a, **kw: pytest.fail("Unexpected download"))
    with pytest.raises(FileNotFoundError, match="Install it in Control Center"):
        ideogram.apply_rgba("pose", catalog)
    target = tmp_path / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"installed")
    for base in ("pose", "preview"):
        assert ideogram.apply_rgba(base, catalog) == (base, None, str(target), 1.0)


def test_standalone_loading_uses_ideogram_clip_and_rgba_vae(monkeypatch, caplog):
    cc = ideogram.cc
    monkeypatch.setattr(cc, "_get_cc_config", lambda repo: {"lora": [{
        "kind": "Ideogram4.6", "name": ideogram.RGBA_LORA_NAME, "local_path": "models/loras/demo/alpha.safetensors",
    }]})
    monkeypatch.setattr(cc, "_find_model_on_disk", lambda path: (path, True))
    monkeypatch.setattr(cc, "_load_unet", lambda path, settings: "unpatched")
    monkeypatch.setattr(cc, "_validate_downloaded_model_file", lambda *args: None)
    monkeypatch.setattr(cc, "_load_lora_file", lambda path: (path, {}))
    monkeypatch.setattr(cc.comfy.sd, "load_lora_for_models", lambda model, *args: (model + "+rgba", None), raising=False)
    monkeypatch.setattr(cc.comfy.sd, "CLIPType", type("Types", (), {"IDEOGRAM4": "ig"}), raising=False)
    monkeypatch.setattr(cc.comfy.sd, "load_clip", lambda **kw: kw["clip_type"], raising=False)
    from nodes import vnccs_load_vae
    monkeypatch.setattr(vnccs_load_vae, "load_flux2_klein_rgba_vae", lambda path: path)
    from _vnccs.operation_logger import logged_operation
    load = logged_operation("Creator", "preview")(ideogram.load_assets)
    assert load({}) == ("unpatched+rgba", "ig", "models/vae/flux2-klein-rgba-vae.safetensors")
    assert "Character Creator V2 | Loaded Text encoder: qwen3vl_8b_int8_convrot.safetensors" in caplog.text
    assert "VAE: flux2-klein-rgba-vae.safetensors  |  Loader: VNCCS Load VAE (RGBA)" in caplog.text
    assert "Applied LoRA: alpha.safetensors  |  Model weight: 1.0  |  CLIP weight: 0.0" in caplog.text


@pytest.mark.parametrize("editing,ref_size", [(False, (64, 96)), (True, (64, 96)), (True, (128, 192))])
def test_prompt_writer_is_isolated_and_snapback_preserves_decoded_alpha(monkeypatch, editing, ref_size, caplog):
    torch = pytest.importorskip("torch")
    from nodes import character_generator

    source = torch.zeros(1, *ref_size, 4)
    donor = torch.ones(1, 32, 64, 3)
    references = (source, donor) if editing else ()
    decoded = torch.full((1, 64, 96, 4), 0.25)
    resized = torch.zeros_like(decoded)
    writer_path = "demo/writer.safetensors"
    monkeypatch.setattr(ideogram.cc, "_get_cc_config", lambda repo: {"lora": [{
        "kind": "Ideogram4.6", "name": ideogram.MAGIC_LORA_NAME, "local_path": f"models/loras/{writer_path}",
    }]})
    monkeypatch.setattr(ideogram.cc, "_find_model_on_disk", lambda path: (writer_path, True))
    monkeypatch.setattr(ideogram.cc, "_load_lora_file", lambda path: (path, {}))

    def apply(model, clip, weights, strength_model, strength_clip):
        assert (model, clip, weights) == (None, "clean", writer_path)
        assert (strength_model, strength_clip) == (0.0, 1.0)
        return None, "writer"

    def call(name, **kwargs):
        if name == "Ideogram46MagicPrompt":
            assert kwargs["clip"] == "writer"
            if editing:
                assert torch.all(kwargs["images"]["image1"] == 1)
                assert kwargs["images"]["image1"].shape[-1] == 3
                assert kwargs["images"]["image2"] is donor
            else:
                assert not kwargs["images"]
            return ('{"caption":"ink"}',)
        if name == "CLIPTextEncode":
            assert kwargs == {"clip": "clean", "text": '{"caption":"ink"}'}
            return ("text",)
        if name == "ReferenceMultiLatent":
            assert editing and kwargs["images"]["image0"] is source and kwargs["images"]["image1"] is donor
            assert kwargs["vae"] == "rgba"
            assert kwargs["resolution"] == {"resolution": "keep resolution"}
            return "conditioned", None, "edit"
        if name == "EmptyFlux2LatentImage":
            assert kwargs == {"width": 96, "height": 64, "batch_size": 1}
            return ("empty",)
        if name == "BasicGuider":
            assert kwargs["conditioning"] == ("conditioned" if editing else "text")
        if name == "SamplerCustomAdvanced":
            assert kwargs["latent_image"] == "empty"
        if name == "VAEDecode":
            return (decoded,)
        if name == "ImageScale":
            assert kwargs["image"] is source
            assert (kwargs["width"], kwargs["height"]) == (96, 64)
            return (resized,)
        if name == "Ideogram46Snapback":
            assert editing and kwargs["image"].shape == kwargs["reference"].shape == (1, 64, 96, 3)
            return (kwargs["reference"],)
        return (object(),)

    monkeypatch.setattr(ideogram.comfy.sd, "load_lora_for_models", apply, raising=False)
    monkeypatch.setattr(character_generator, "_call_comfy_node", call)
    from _vnccs.operation_logger import logged_operation

    @logged_operation("Creator", "preview")
    def preview():
        caption = ideogram.magic_prompt("clean", "ink", 96, 64, references)
        return ideogram.generate("model", "clean", "rgba", caption, 96, 64, 7, images=references)

    output = preview()
    messages = [r.getMessage() for r in caplog.records if r.name == "VNCCS"]
    assert all(message.startswith("[VNCCS] Character Creator V2 | ") for message in messages)
    assert "User prompt:\nink" in caplog.text
    assert "writer.safetensors" in caplog.text
    assert "Model weight: 0.0  |  CLIP weight: 1.0" in caplog.text
    assert caplog.text.count('{"caption":"ink"}') == 1
    assert "Generation started  |  Resolution: 96 x 64" in caplog.text
    assert "Seed: 7" in caplog.text and "Format: RGBA" in caplog.text
    assert not any(token in caplog.text for token in ("operation=", "event=", "positive_chars="))
    assert torch.equal(output[..., 3], decoded[..., 3])
    assert torch.equal(output[..., :3], (resized if editing else decoded)[..., :3])
