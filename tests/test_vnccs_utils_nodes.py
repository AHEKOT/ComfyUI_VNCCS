"""Tests for nodes/vnccs_utils.py — internal image processing helpers."""

import os
import sys

import pytest

torch = pytest.importorskip("torch")
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import nodes.vnccs_utils as vnccs_utils
from nodes.vnccs_utils import (
    _ensure_float01, _unwrap_node_result,
    VNCCSChromaKey, VNCCS_MaskExtractor,
)


def test_registered_node_result_unwraps_comfy_node_output():
    NodeOutput = type("NodeOutput", (), {})
    output = NodeOutput()
    output.result = ({"processor": object()},)
    output.args = ()

    assert _unwrap_node_result(output) is output.result[0]


@pytest.mark.parametrize("method", ["chroma_soft", "guided_edge", "pymatting_if_available"])
@pytest.mark.parametrize("output_mode", ["straight_rgba", "premultiplied_rgba"])
def test_chroma_key_preserves_existing_transparent_and_partial_alpha(monkeypatch, method, output_mode):
    node = VNCCSChromaKey()
    monkeypatch.setattr(node, "_pymatting_refine_if_available", lambda image, alpha, *args: alpha)
    image = torch.zeros(1, 64, 64, 4)
    image[..., 1] = 1
    image[..., 3] = 1
    image[:, 16:48, 16:48, :3] = torch.tensor([1.0, 0.0, 0.0])
    image[:, 20:28, 20:28, 3] = 0
    image[:, 28:40, 28:40, 3] = .5

    rgba, alpha, _ = node.chroma_key(
        image, .15, .12, .65, 3, .1, .35, .75, .08,
        method, "green", output_mode,
    )

    assert torch.all(alpha <= image[..., 3])
    assert alpha[0, 24, 24] == 0
    assert alpha[0, 32, 32] == .5
    assert alpha[0, 44, 44] == 1
    torch.testing.assert_close(rgba[..., 3], alpha)
    expected_red = .5 if output_mode == "premultiplied_rgba" else 1
    assert rgba[0, 32, 32, 0] == expected_red


def test_standalone_chroma_key_has_no_sam3_recovery():
    node = VNCCSChromaKey()
    for inputs in node.INPUT_TYPES().values():
        assert not any("sam3" in name for name in inputs)
    assert not hasattr(node, "_chroma_key_with_sam3_recovery")
    assert not hasattr(vnccs_utils, "_ensure_sam3_model_available")


def test_standalone_chroma_key_executes_saved_widget_values():
    node = vnccs_utils.NODE_CLASS_MAPPINGS["VNCCSChromaKey"]()
    widget_values = [0.2, 0.1, 0.7, 3, 0.1, 0.3, 0.8, 0.1, "guided_edge", "auto", "straight_rgba"]
    widget_names = list(node.INPUT_TYPES()["required"])[1:]
    image = torch.zeros((1, 32, 32, 3), dtype=torch.float32)
    image[..., 1] = 1.0
    image[:, 8:24, 8:24] = torch.tensor([1.0, 0.0, 0.0])

    rgba, matte, debug = getattr(node, node.FUNCTION)(image=image, **dict(zip(widget_names, widget_values, strict=True)))

    assert rgba.shape == (1, 32, 32, 4)
    assert matte.shape == (1, 32, 32)
    assert debug.shape == (1, 32, 32, 3)
    assert matte[0, 0, 0].item() == pytest.approx(0.0)
    assert matte[0, 16, 16].item() == pytest.approx(1.0)
    assert torch.equal(rgba[..., 3], matte)
    assert torch.isfinite(rgba).all() and torch.isfinite(debug).all()


@pytest.mark.parametrize("channels", [3, 4])
@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("output_mode", ["straight_rgba", "premultiplied_rgba"])
def test_chroma_key_batch_preserves_frame_order_and_alpha(channels, batch_size, output_mode):
    image = torch.zeros(batch_size, 32, 32, channels)
    image[..., 1] = 1
    if channels == 4:
        image[..., 3] = 0.5
    for i in range(batch_size):
        image[i, 8:24, 4 + 4*i:12 + 4*i, :3] = torch.tensor([1., 0., 0.])
    rgba, matte, debug = VNCCSChromaKey().chroma_key(
        image, .15, .12, .65, 3, .1, .35, .75, .08, "guided_edge", "green", output_mode,
    )
    assert rgba.shape == (batch_size, 32, 32, 4)
    assert matte.shape == (batch_size, 32, 32)
    assert debug.shape == (batch_size, 32, 32, 3)
    torch.testing.assert_close(rgba[..., 3], matte)
    alpha = 0.5 if channels == 4 else 1.0
    for i in range(batch_size):
        x = 8 + 4*i
        assert matte[i, 0, 0] == 0
        assert matte[i, 16, x] == alpha
        assert rgba[i, 16, x, 0] == (alpha if output_mode == "premultiplied_rgba" else 1.0)
        assert matte[i, 16].argmax().item() in range(4 + 4*i, 12 + 4*i)


def test_chroma_key_clears_border_connected_shifted_screen_color():
    node = VNCCSChromaKey()
    key_color = torch.tensor([0.31, 0.77, 0.56], dtype=torch.float32)
    shifted_screen = torch.tensor([0.49, 0.75, 0.66], dtype=torch.float32)
    foreground = torch.tensor([0.90, 0.25, 0.35], dtype=torch.float32)
    image = key_color.expand(1, 40, 40, 3).clone()
    image[:, :, 18:22, :] = shifted_screen
    image[:, 14:26, 14:26, :] = foreground

    _, low_tolerance_matte, _ = node.chroma_key(
        image,
        0.0,
        0.16,
        0.5,
        3,
        0.2,
        0.35,
        0.7,
        0.2,
        "guided_edge",
        "green",
        "straight_rgba",
    )
    rgba, matte, debug = node.chroma_key(
        image,
        0.2,
        0.16,
        0.5,
        3,
        0.2,
        0.35,
        0.7,
        0.2,
        "guided_edge",
        "green",
        "straight_rgba",
    )

    assert rgba.shape == (1, 40, 40, 4)
    assert matte.shape == (1, 40, 40)
    assert debug.shape == (1, 40, 40, 3)
    assert low_tolerance_matte[0, 5, 19].item() > 0.5
    assert matte[0, 5, 19].item() == pytest.approx(0.0)
    assert matte[0, 20, 20].item() > 0.95


def test_connected_screen_cleanup_requires_chroma_and_rgb_similarity():
    node = VNCCSChromaKey()
    key_color = torch.tensor([0.31, 0.77, 0.56], dtype=torch.float32)
    image = key_color.expand(16, 16, 3).clone()
    pale_foreground = torch.tensor([1.0, 0.80, 0.80], dtype=torch.float32)
    image[:, 7:9, :] = pale_foreground
    alpha = torch.full((16, 16), 0.4, dtype=torch.float32)
    alpha[:, 7:9] = 1.0

    cleaned = node._suppress_connected_key_fringe(
        image=image,
        alpha=alpha,
        key_color=key_color,
        tolerance=0.20,
        softness=0.16,
        amount=1.0,
    )

    assert cleaned[2, 2].item() == pytest.approx(0.0)
    assert cleaned[2, 7].item() == pytest.approx(1.0)


def test_connected_screen_cleanup_preserves_confident_same_hue_foreground():
    node = VNCCSChromaKey()
    key_color = torch.tensor([0.23, 0.44, 0.37], dtype=torch.float32)
    image = key_color.expand(24, 24, 3).clone()
    dark_same_hue_foreground = key_color * 0.45
    image[:, 10:14] = dark_same_hue_foreground
    alpha = torch.zeros((24, 24), dtype=torch.float32)
    alpha[:, 10:14] = 1.0

    cleaned = node._suppress_connected_key_fringe(
        image=image,
        alpha=alpha,
        key_color=key_color,
        tolerance=0.15,
        softness=0.16,
        amount=1.0,
    )

    assert cleaned[12, 12].item() == pytest.approx(1.0)


def test_screen_cleanup_handles_dark_border_and_enclosed_background():
    node = VNCCSChromaKey()
    key_color = torch.tensor([0.30, 0.70, 0.60], dtype=torch.float32)
    image = key_color.expand(32, 32, 3).clone()
    alpha = torch.full((32, 32), 0.4, dtype=torch.float32)

    dark_border = key_color * 0.3
    image[:, -1] = dark_border
    alpha[:, -1] = 0.5

    foreground = torch.tensor([0.90, 0.20, 0.30], dtype=torch.float32)
    image[9:23, 9:23] = foreground
    alpha[9:23, 9:23] = 1.0
    enclosed_screen = torch.tensor([0.38, 0.68, 0.61], dtype=torch.float32)
    image[12:20, 12:20] = enclosed_screen
    alpha[12:20, 12:20] = 0.2

    cleaned = node._suppress_connected_key_fringe(
        image=image,
        alpha=alpha,
        key_color=key_color,
        tolerance=0.20,
        softness=0.16,
        amount=1.0,
    )

    assert cleaned[16, -1].item() == pytest.approx(0.0)
    assert cleaned[16, 16].item() == pytest.approx(0.0)
    assert cleaned[10, 10].item() == pytest.approx(1.0)


def test_despill_strength_controls_edge_decontamination():
    node = VNCCSChromaKey()
    key_color = torch.tensor([0.05, 0.95, 0.10], dtype=torch.float32)
    image = key_color.expand(32, 32, 3).clone()
    image[8:24, 8:24] = torch.tensor([0.80, 0.15, 0.20])
    image[8:24, 8] = torch.tensor([0.25, 0.75, 0.20])

    outputs = []
    for despill_strength in (0.0, 1.0):
        rgba, _, _ = node._process_single(
            image,
            tolerance=0.15,
            softness=0.16,
            despill_strength=despill_strength,
            edge_width=3,
            matte_cleanup=0.20,
            foreground_recover=0.0,
            edge_decontaminate=0.70,
            edge_choke=0.0,
            matte_method="guided_edge",
            screen_mode="green",
            output_mode="straight_rgba",
        )
        outputs.append(rgba)

    no_despill, full_despill = outputs
    assert full_despill[12, 8, 1].item() < no_despill[12, 8, 1].item()
    assert not torch.allclose(no_despill[..., :3], full_despill[..., :3])


def test_edge_color_bleed_removes_hidden_key_color_without_changing_alpha():
    node = VNCCSChromaKey()
    key_color = torch.tensor([0.2, 0.8, 0.3], dtype=torch.float32)
    foreground = torch.tensor([0.9, 0.2, 0.3], dtype=torch.float32)
    image = key_color.expand(16, 16, 3).clone()
    image[6:10, 6:10] = foreground
    alpha = torch.zeros((16, 16), dtype=torch.float32)
    alpha[6:10, 6:10] = 1.0
    alpha[5:11, 5:11] = torch.maximum(alpha[5:11, 5:11], torch.full((6, 6), 0.5))
    edge = torch.zeros_like(alpha)
    edge[4:12, 4:12] = 1.0
    original_alpha = alpha.clone()

    cleaned = node._bleed_clean_edge_colors(
        image=image,
        alpha=alpha,
        edge=edge,
        key_color=key_color,
        dominant_idx=1,
        other_indices=[0, 2],
        radius=3,
        amount=1.0,
    )

    assert torch.equal(alpha, original_alpha)
    assert cleaned[5, 7, 1].item() < image[5, 7, 1].item()
    assert torch.allclose(cleaned[4, 7], foreground)
    assert torch.allclose(cleaned[0, 0], key_color)


@pytest.mark.parametrize(
    ("key_rgb", "foreground_rgb", "screen_mix"),
    [
        ([0.23, 0.44, 0.37], [0.05, 0.05, 0.50], 0.10),  # Teal screen into blue foreground.
        ([0.23, 0.44, 0.37], [0.05, 0.05, 0.50], 0.50),
        ([0.08, 0.15, 0.95], [0.75, 0.08, 0.10], 0.10),  # Blue screen into red foreground.
        ([0.08, 0.15, 0.95], [0.75, 0.08, 0.10], 0.50),
        ([0.95, 0.12, 0.08], [0.08, 0.10, 0.75], 0.10),  # Red screen into blue foreground.
        ([0.95, 0.12, 0.08], [0.08, 0.10, 0.75], 0.50),
    ],
)
def test_edge_color_bleed_removes_full_rgb_key_contamination(key_rgb, foreground_rgb, screen_mix):
    node = VNCCSChromaKey()
    key_color = torch.tensor(key_rgb, dtype=torch.float32)
    foreground = torch.tensor(foreground_rgb, dtype=torch.float32)
    contaminated = foreground * (1.0 - screen_mix) + key_color * screen_mix
    image = key_color.expand(16, 16, 3).clone()
    image[5:11, 5:11] = contaminated
    image[6:10, 6:10] = foreground
    alpha = torch.zeros((16, 16), dtype=torch.float32)
    alpha[5:11, 5:11] = 0.5
    alpha[6:10, 6:10] = 1.0
    edge = torch.zeros_like(alpha)
    edge[4:12, 4:12] = 1.0
    dominant_idx = int(torch.argmax(key_color).item())
    other_indices = [index for index in range(3) if index != dominant_idx]

    cleaned = node._bleed_clean_edge_colors(
        image=image,
        alpha=alpha,
        edge=edge,
        key_color=key_color,
        dominant_idx=dominant_idx,
        other_indices=other_indices,
        radius=3,
        amount=1.0,
    )

    before = torch.linalg.vector_norm(image[5, 7] - foreground)
    after = torch.linalg.vector_norm(cleaned[5, 7] - foreground)
    assert after.item() < before.item() * 0.1
    assert torch.allclose(cleaned[5, 7], foreground, atol=1e-4)


def test_edge_color_bleed_does_not_trust_high_alpha_fringe_as_foreground():
    node = VNCCSChromaKey()
    key_color = torch.tensor([0.10, 0.70, 0.35], dtype=torch.float32)
    foreground = torch.tensor([0.08, 0.12, 0.72], dtype=torch.float32)
    contaminated = foreground * 0.55 + key_color * 0.45
    image = key_color.expand(32, 32, 3).clone()
    image[6:26, 6:26] = foreground
    image[6:26, 6] = contaminated
    image[6:26, 25] = contaminated

    alpha = torch.zeros((32, 32), dtype=torch.float32)
    alpha[6:26, 6:26] = 1.0
    # These pixels are visually blended even though guided refinement made
    # their matte nearly opaque and placed them outside the hard edge band.
    alpha[10:22, 6] = 0.985
    edge = torch.zeros_like(alpha)
    original_alpha = alpha.clone()

    cleaned = node._bleed_clean_edge_colors(
        image=image,
        alpha=alpha,
        edge=edge,
        key_color=key_color,
        dominant_idx=1,
        other_indices=[0, 2],
        radius=5,
        amount=1.0,
    )

    assert torch.equal(alpha, original_alpha)
    assert torch.allclose(cleaned[14, 6], foreground, atol=1e-4)


@pytest.mark.parametrize("error", [ValueError("invalid mask"), RuntimeError("cancelled"), MemoryError("capacity")])
def test_chroma_key_does_not_hide_processing_failures(monkeypatch, error):
    node = VNCCSChromaKey()
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(node, "_process_single", fail)
    with pytest.raises(type(error), match=str(error)):
        node.chroma_key(torch.zeros((1, 4, 4, 3)), .15, .12, .65, 3, .1, .35, .75, .08,
                        "guided_edge", "auto", "straight_rgba")


def test_edge_color_bleed_uses_interior_anchor_for_opaque_boundary_spill():
    node = VNCCSChromaKey()
    key_color = torch.tensor([0.10, 0.70, 0.35], dtype=torch.float32)
    foreground = torch.tensor([0.08, 0.12, 0.72], dtype=torch.float32)
    contaminated = foreground * 0.55 + key_color * 0.45
    image = key_color.expand(32, 32, 3).clone()
    image[6:26, 6:26] = foreground
    image[6:26, 6] = contaminated

    alpha = torch.zeros((32, 32), dtype=torch.float32)
    alpha[6:26, 6:26] = 1.0
    edge = torch.zeros_like(alpha)
    edge[6:26, 6] = 1.0

    cleaned = node._bleed_clean_edge_colors(
        image=image,
        alpha=alpha,
        edge=edge,
        key_color=key_color,
        dominant_idx=1,
        other_indices=[0, 2],
        radius=5,
        amount=1.0,
    )

    assert torch.allclose(cleaned[14, 6], foreground, atol=1e-4)


# ── _ensure_float01 ───────────────────────────────────────────────────────────

class TestEnsureFloat01:
    def test_frame_ranges_and_alpha_are_independent(self):
        frames = torch.tensor([[[[0.25, 0.5, 1, 0.75]]], [[[255, 0, 255, 0.5]]]])
        result = _ensure_float01(frames)
        torch.testing.assert_close(result[0], frames[0])
        torch.testing.assert_close(result[1, 0, 0], torch.tensor([1., 0., 1., 0.5]))

    def test_uint8_normalized(self):
        t = torch.tensor([0, 128, 255], dtype=torch.uint8)
        result = _ensure_float01(t)
        assert torch.is_floating_point(result)
        assert result.max().item() <= 1.0

    def test_float_above_1_normalized(self):
        t = torch.tensor([0.0, 128.0, 255.0])
        result = _ensure_float01(t)
        assert result.max().item() <= 1.0

    def test_float_already_01_unchanged(self):
        t = torch.tensor([0.0, 0.5, 1.0])
        result = _ensure_float01(t)
        assert torch.allclose(result, t)

    def test_float_byte_range_is_scaled(self):
        t = torch.tensor([0.5, 1.5, 2.0])
        result = _ensure_float01(t)
        assert torch.allclose(result, t / 255.0)

    def test_clamps_below_0(self):
        t = torch.tensor([-0.5, 0.5])
        result = _ensure_float01(t)
        assert result.min().item() == 0.0


class TestAlphaFill:
    @pytest.mark.parametrize("background,rgb", [
        ("Green", (0.0, 1.0, 0.0)),
        (" blue ", (0.0, 0.0, 1.0)),
        ("White", (1.0, 1.0, 1.0)),
        ("Alpha", (0.0, 1.0, 0.0)),
    ])
    @pytest.mark.parametrize("batched", [False, True])
    def test_fills_transparency_without_changing_opaque_pixels(self, background, rgb, batched):
        image = torch.tensor([[[0.2, 0.4, 0.6, 0.0], [0.2, 0.4, 0.6, 0.5], [0.2, 0.4, 0.6, 1.0]]])
        if batched:
            image = image.unsqueeze(0)
        original = image.clone()
        result, = VNCCS_MaskExtractor().fill_alpha_with_color(image, background_color=background)
        expected = image[..., :3] * image[..., 3:4] + torch.tensor(rgb) * (1.0 - image[..., 3:4])
        torch.testing.assert_close(result, expected)
        assert torch.equal(image, original)

    def test_rgba_extracts_rgb(self):
        image = torch.rand(1, 8, 8, 4)
        result, = VNCCS_MaskExtractor().fill_alpha_with_color(image)
        assert result.shape[-1] == 3

    def test_rgb_passes_through(self):
        image = torch.rand(1, 8, 8, 3)
        result, = VNCCS_MaskExtractor().fill_alpha_with_color(image)
        assert result.shape[-1] == 3

