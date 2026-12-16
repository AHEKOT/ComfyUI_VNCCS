"""Independent image fixtures for VNCCS Snapback."""

import pytest

torch = pytest.importorskip("torch")

pytest.importorskip("scipy")
pytest.importorskip("kornia")

from nodes.snapback import NODE_CLASS_MAPPINGS


def apply_edit(image, reference, **options):
    node = NODE_CLASS_MAPPINGS["VNCCSSnapback"]()
    inputs = node.INPUT_TYPES()["required"]
    params = {name: spec["default"] for name, (_, spec) in inputs.items() if "default" in spec}
    params.update(options)
    result, = getattr(node, node.FUNCTION)(image=image, reference=reference, **params)
    return result


def test_opaque_rgba_matches_rgb_with_default_settings():
    original = torch.full((1, 128, 128, 3), .25)
    edit = original + .01
    edit[:, 52:76, 40:82] = .85
    rgb = apply_edit(edit, original)
    rgba = apply_edit(torch.nn.functional.pad(edit, (0, 1), value=1.), original)
    assert torch.equal(rgba[..., :3], rgb)
    assert torch.all(rgba[..., 3] == 1)


def test_rgb_edit_keeps_reference_alpha():
    reference = torch.zeros(1, 128, 128, 4)
    reference[:, 16:112, 16:112, 3] = .75
    result = apply_edit(torch.ones_like(reference[..., :3]), reference)
    assert torch.equal(result[..., 3], reference[..., 3])
    assert torch.all(result[:, 64, 64, :3] == 1)


def test_alpha_only_edit_matches_load_image_transparency():
    original = torch.zeros(1, 128, 128, 4)
    edit = original.clone()
    edit[:, 32:96, 32:96, 3] = .75
    result = apply_edit(edit[..., :3], original[..., :3],
                        image_mask=1 - edit[..., 3], reference_mask=1 - original[..., 3])
    assert torch.equal(result, apply_edit(edit, original))
    assert result[0, 64, 64, 3] == .75
    assert result[0, 0, 0, 3] == 0


def test_feather_does_not_mix_in_hidden_rgb():
    original = torch.tensor([1., 0., 0., 0.]).expand(1, 8, 8, 4)
    edit = torch.tensor([0., 0., 1., .5]).expand_as(original)
    mask = torch.zeros(8, 8)
    mask[:, 0] = 1
    result = apply_edit(edit, original, change_threshold=255., blur=0., feather=4., mask=mask)
    assert torch.equal(result[0, 0, 2], torch.tensor([0., 0., 1., .25]))
    assert torch.equal(result[0, 0, 7], original[0, 0, 7])
