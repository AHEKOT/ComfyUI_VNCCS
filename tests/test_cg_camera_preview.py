import json

import numpy as np
import pytest
from PIL import Image

from nodes import cg_camera_preview as preview


def _scene(scale=1.):
    h, w = 70, 110
    y, x = np.mgrid[:h, :w]
    z = (1.5 + .5 * x / w + .25 * y / h).astype(np.float32) * scale
    rgb = np.repeat((x * 2).astype(np.uint8)[..., None], 3, axis=2)
    k = np.array([[80., 0., w / 2], [0., 80., h / 2], [0., 0., 1.]])
    poses = np.repeat(np.eye(4)[None], 4, axis=0)
    poses[1:, :3, 3] = np.array([[0., .2, 0.], [-.2, 0., 0.], [.2, 0., 0.]]) * scale
    return rgb, z, k, poses


def test_candidate_pose_and_coverage_are_independent_of_scene_units(tmp_path):
    selected = []
    for scale in (1., 8.):
        path = tmp_path / str(scale)
        result = preview.write_camera_preview(path, *_scene(scale), {}, lambda: None)
        assert json.loads((path / "camera-candidates.json").read_bytes()) == result
        with Image.open(path / "camera-candidates.jpg") as sheet:
            sheet.verify()
        assert result["status"] == "selected" and result["candidates_checked"] == 48
        choice = result["selected"]
        assert choice["nearest_angle_deg"] >= 4 and choice["overlap"] >= .55
        pose = np.array(choice["capture_world_to_camera"])
        np.testing.assert_allclose(pose[:3, :3] @ pose[:3, :3].T, np.eye(3), atol=1e-6)
        pose[:3, 3] /= scale
        selected.append(pose)
    np.testing.assert_allclose(*selected, atol=1e-6)


def test_no_geometry_or_time_keeps_four_and_cancellation_propagates(tmp_path, monkeypatch):
    image, depth, k, poses = _scene()
    result = preview.write_camera_preview(tmp_path, image, depth * 0, k, poses, {}, lambda: None)
    assert result["selected"] is None and result["status"] == "insufficient_geometry"
    monkeypatch.setattr(preview, "_CANDIDATE_BUDGET_SECONDS", 0)
    result = preview.write_camera_preview(tmp_path, image, depth, k, poses, {}, lambda: None)
    assert result["selected"] is None and result["status"] == "time_budget"

    def cancel():
        raise InterruptedError
    with pytest.raises(InterruptedError):
        preview.write_camera_preview(tmp_path, image, depth, k, poses, {}, cancel)


def test_observed_interior_gap_changes_selected_camera_side(tmp_path):
    image, depth, k, poses = _scene()
    depth.fill(2.)
    mask = np.zeros(depth.shape, bool)
    mask[18:46, 48:60] = True
    for view, side in [(2, 1), (3, -1)]:
        result = preview.write_camera_preview(tmp_path, image, depth, k, poses, {view: mask}, lambda: None)
        choice = result["selected"]
        assert choice["defect_fraction"] > .01
        pose = np.array(choice["capture_world_to_camera"])
        center = -pose[:3, :3].T @ pose[:3, 3]
        assert side * center[0] > abs(center[1])


def test_exterior_band_has_no_bracketed_depth_targets():
    mask = np.zeros((48, 64))
    mask[:9] = 1.
    depth = np.where(mask == 0, 2., 0.)
    targets = preview._hole_targets(mask, depth, np.eye(3), np.eye(3), np.zeros(3))
    assert all(len(points) == 0 for points, *_ in targets)
