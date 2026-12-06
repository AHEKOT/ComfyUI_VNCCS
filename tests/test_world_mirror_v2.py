import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cv2")

import comfy
import folder_paths
import huggingface_hub
from nodes import world_mirror_v2 as mirror
from nodes._world_mirror_v2_model import _GaussianParameters, _WorldMirror


def test_streamed_dense_heads_keep_frame_order_and_gaussian_parameters(monkeypatch):
    monkeypatch.setitem(sys.modules, "comfy.model_management",
                        SimpleNamespace(throw_exception_if_processing_interrupted=lambda: None))
    class Depth:
        projects = [None]

        def __call__(self, tokens, *, images, patch_start_idx):
            depth = tokens[0][..., :1].reshape(1, images.shape[1], 1, 1, 1).expand(1, -1, 2, 2, 1)
            return depth, depth[..., 0], depth[..., 0]

    class GaussianDepth(Depth):
        def __call__(self, tokens, *, images, patch_start_idx):
            depth, conf, mask = super().__call__(tokens, images=images, patch_start_idx=patch_start_idx)
            return images[:, :, :2], depth, conf, mask

    renderer = _GaussianParameters(feature_dim=4).eval()
    model = SimpleNamespace(depth_head=Depth(), gs_head=GaussianDepth(), gs_renderer=renderer, enable_gs=True)
    images = torch.rand(1, 3, 3, 2, 2)
    tokens = [torch.tensor([2., 4., 6.]).reshape(1, 3, 1, 1)]
    cameras = {"camera_poses": torch.eye(4)[None, None].repeat(1, 3, 1, 1),
               "camera_intrs": torch.eye(3)[None, None].repeat(1, 3, 1, 1)}
    features, depth, _, _ = model.gs_head(tokens, images=images, patch_start_idx=0)
    with torch.inference_mode():
        expected = renderer(features, images, {**cameras, "gs_depth": depth})
        streamed = _WorldMirror._stream_dense_heads(model, tokens, images, 0, cameras)
    torch.testing.assert_close(streamed["gs_depth"], depth)
    for key in expected:
        torch.testing.assert_close(streamed["splats"][key], expected[key])


def test_model_files_download_only_missing_files(monkeypatch, tmp_path):
    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path))
    directory = tmp_path / "WorldMirror-V2"
    model_dir = directory / "HY-WorldMirror-2.0"
    model_dir.mkdir(parents=True)
    config = model_dir / "config.json"
    config.write_text("{}")
    weights = model_dir / "model.safetensors"
    calls = []

    def download(*, repo_id, revision, filename, local_dir, token):
        assert repo_id == "tencent/HY-World-2.0"
        assert len(revision) == 40 and token is False
        path = Path(local_dir) / filename
        assert path == weights
        path.touch()
        calls.append(path)
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    assert mirror._model_files() == [config, weights]
    assert mirror._model_files() == [config, weights]
    assert calls == [weights]


def test_reconstruction_keeps_batch_and_native_outputs(monkeypatch):
    monkeypatch.setattr(comfy, "model_management", SimpleNamespace(
        load_models_gpu=lambda models, **options: None,
        throw_exception_if_processing_interrupted=lambda: None,
    ), raising=False)
    loader = mirror.VNCCS_WorldMirrorV2Loader
    reconstruct = mirror.VNCCS_WorldMirrorV2Reconstruction
    assert loader.RETURN_TYPES == reconstruct.INPUT_TYPES()["required"]["model"]
    assert set(loader.INPUT_TYPES()["optional"]["precision"][0]) == {"bf16", "convrot8", "convrot4"}

    class Network(torch.nn.Module):
        enable_gs = enable_pts = enable_norm = True

        def __init__(self):
            super().__init__()
            self.gs_renderer = _GaussianParameters(feature_dim=4)

        def forward(self, views, cond_flags):
            images = views["img"]
            assert cond_flags == [1, 0, 1]
            assert views["camera_poses"].shape == (1, 2, 4, 4)
            depth = torch.ones(1, 2, 14, 28, 1)
            predictions = {
                "depth": depth, "gs_depth": depth, "normals": depth.expand(-1, -1, -1, -1, 3),
                "camera_poses": views["camera_poses"], "camera_intrs": views["camera_intrs"],
            }
            predictions["splats"] = self.gs_renderer(torch.zeros(1, 2, 2, 14, 28), images, predictions)
            return predictions

    network = Network()
    patcher = SimpleNamespace(model=network, load_device=torch.device("cpu"))
    poses = torch.eye(4).repeat(2, 1, 1)
    intrinsics = torch.eye(3).repeat(2, 1, 1)
    outputs = mirror._WorldMirrorV2Inference().run_inference(
        patcher, torch.ones(2, 14, 28, 3), camera_poses=poses, camera_intrinsics=intrinsics,
        adaptive_target_size=True, voxel_prune_splats=False,
    )
    ply, depth, normals, camera_poses, camera_intrinsics, raw, points, splats = outputs
    assert len(outputs) == len(reconstruct.RETURN_TYPES)
    assert ply["splats"]["means"].shape == (1, 2 * 14 * 28, 3)
    assert raw["images"].shape == (1, 2, 3, 14, 28)
    assert depth.shape == normals.shape == points.shape == splats.shape == (2, 14, 28, 3)
    assert torch.equal(camera_poses, poses[None])
    assert torch.equal(camera_intrinsics, intrinsics[None])
    assert network.enable_gs and network.enable_pts and network.enable_norm


def test_manual_cameras_place_matching_pixels_at_the_same_world_point(monkeypatch):
    from nodes.cg_moge_multiview import triangulate_camera_tracks

    monkeypatch.setattr(comfy, "model_management", SimpleNamespace(
        load_models_gpu=lambda *_args, **_options: None,
        throw_exception_if_processing_interrupted=lambda: None,
    ), raising=False)
    texture = torch.rand(63, 126, 3, generator=torch.Generator().manual_seed(42))
    images = torch.stack([texture, texture.roll(-8, 1), texture.roll(6, 0)])
    poses = torch.eye(4).repeat(3, 1, 1)
    poses[1, 0, 3], poses[2, 1, 3] = 0.4, -0.3
    k = torch.tensor([[80., 0., 63.], [0., 80., 31.5], [0., 0., 1.]]).repeat(3, 1, 1)
    cameras = {"intrinsics": k.numpy(), "world_to_camera": torch.linalg.inv(poses).numpy()}
    tracks = triangulate_camera_tracks(images, cameras, {}, lambda: None)

    class Network(torch.nn.Module):
        enable_gs = True

        def forward(self, views, cond_flags):
            _, count, _, height, width = views["img"].shape
            depth = torch.tensor([2., 5., 8.]).view(1, count, 1, 1, 1).expand(1, count, height, width, 1)
            means = torch.zeros(1, count * height * width, 3)
            return {"depth": depth, "gs_depth": depth, "camera_poses": torch.eye(4).repeat(1, count, 1, 1),
                    "camera_intrs": views["camera_intrs"], "splats": {"means": means, "scales": torch.ones_like(means)}}

    model = SimpleNamespace(model=Network(), load_device=torch.device("cpu"))
    ply, *_ = mirror._WorldMirrorV2Inference().run_inference(
        model, images, target_size=252, camera_poses=poses, camera_intrinsics=k,
        camera_depth_tracks=tracks, voxel_prune_splats=False,
    )
    ids = torch.tensor([50 * 252 + 100, 126 * 252 + 50 * 252 + 84, 2 * 126 * 252 + 62 * 252 + 100])
    expected = torch.tensor([(100.5 - 126) / 160 * 4, (50.5 - 63) / 160 * 4, 4.])
    torch.testing.assert_close(ply["splats"]["means"][0, ids], expected.expand(3, 3), atol=.006, rtol=0)
    torch.testing.assert_close(ply["splats"]["scales"][0, ids, 0], torch.tensor([2., .8, .5]), atol=.002, rtol=0)


@pytest.mark.parametrize("scene_scale", [.25, 7.])
def test_camera_captures_fix_local_geometry_before_export(monkeypatch, scene_scale):
    import numpy as np
    monkeypatch.setattr(comfy, "model_management", SimpleNamespace(
        load_models_gpu=lambda *_args, **_options: None,
        throw_exception_if_processing_interrupted=lambda: None,
    ), raising=False)
    poses = torch.eye(4).repeat(2, 1, 1)
    poses[1, 0, 3] = scene_scale
    k = torch.tensor([[14., 0., 7.], [0., 14., 14.], [0., 0., 1.]]).repeat(2, 1, 1)
    capture = np.full((28, 14), 4 * scene_scale, np.float32)
    capture[6:18, 3:10] = 2 * scene_scale
    capture[2:4] = 0
    donor = capture.copy()
    donor[23, 4] = 0

    class Network(torch.nn.Module):
        enable_gs = True

        def forward(self, views, cond_flags):
            assert cond_flags == [1, 1, 1]
            assert views["depthmap"].shape == (1, 2, 252, 126)
            assert views["depthmap"][0, 0, 81, 36] == 2 * scene_scale
            assert views["depthmap"][0, 0, 18, 36] == 0
            depth = torch.ones(1, 2, 252, 126, 1)
            depth[:, :, 18:36] = 3.
            depth[:, 1, 210, 36] = .5  # In front of the visible wall.
            depth[:, 1, 210, 37] = 2.  # Behind it, hidden from the source.
            means = torch.zeros(1, depth.numel(), 3)
            return {"depth": depth, "gs_depth": depth, "camera_poses": poses[None],
                    "camera_intrs": views["camera_intrs"], "splats": {"means": means, "scales": torch.ones_like(means)}}

    model = SimpleNamespace(model=Network(), load_device=torch.device("cpu"))
    ply, *_ = mirror._WorldMirrorV2Inference().run_inference(
        model, torch.ones(2, 28, 14, 3), target_size=252, camera_poses=poses, camera_intrinsics=k,
        capture_depths={0: capture, 1: donor}, voxel_prune_splats=False, filter_splats=False)
    kept = ply["gs_filter_mask"].reshape(2, 252, 126)
    assert (~kept).sum() == 1
    assert not kept[1, 210, 36] and kept[1, 210, 37]
    xyz = torch.zeros(2, 252, 126, 3)
    xyz[kept] = ply["splats"]["means"][0]
    assert xyz[1, 210, 37, 2] == 8 * scene_scale
    torch.testing.assert_close(xyz[:, 81, 36, 2], torch.full((2,), 2 * scene_scale))
    assert xyz[1, 81, 36, 0] - xyz[0, 81, 36, 0] == pytest.approx(scene_scale)
    assert xyz[0, 18, 36, 2] == 12 * scene_scale
    assert ply["splats"]["scales"][0, 81 * 126 + 36, 0] == 2 * scene_scale


def test_compact_reconstruction_defaults_and_optional_upsampling(monkeypatch):
    node = mirror.VNCCS_WorldMirrorV2Reconstruction()
    optional = node.INPUT_TYPES()["optional"]
    assert "head_compute_mode" not in optional
    assert {key: optional[key][1]["default"] for key in (
        "target_size", "low_vram_mode", "apply_sky_mask", "enable_splat_upsample", "splat_camera_source",
    )} == {"target_size": 3430, "low_vram_mode": False, "apply_sky_mask": False,
          "enable_splat_upsample": False, "splat_camera_source": "predicted"}
    images = torch.ones(1, 14, 28, 3)
    depth = torch.ones(1, 1, 14, 28, 1)
    pose = torch.eye(4)[None]
    intrinsics = torch.eye(3)[None]
    native = ({"splats": "native"}, None, None, pose[None], intrinsics[None], {"gs_depth": depth}, None, None)

    def run_native(self, model, images, **kwargs):
        assert kwargs["head_compute_mode"] == "depth+gs"
        assert kwargs["splat_camera_source"] == "predicted"
        return native

    monkeypatch.setattr(mirror._WorldMirrorV2Inference, "run_inference", run_native)
    assert node.run_inference(None, images) is native
    result = node.run_inference(None, images, enable_splat_upsample=True,
        camera_poses=pose, camera_intrinsics=intrinsics,
        splat_upsample_voxel_prune=False, splat_upsample_max_points=40)
    splats = result[0]["splats"]
    assert splats is result[5]["splats"]
    assert all(value[0].shape[0] == 40 for value in splats.values())


def test_compact_reconstruction_limits_native_and_upsampled_splats(monkeypatch):
    node = mirror.VNCCS_WorldMirrorV2Reconstruction()
    limit = node.INPUT_TYPES()["optional"]["splat_upsample_max_points"][1]
    assert limit["max"] == limit["default"] == 2_000_000
    monkeypatch.setattr(mirror, "_MAX_SPLATS", 4)
    means = torch.arange(24, dtype=torch.float32).reshape(1, 8, 3)
    splats = {"means": [means[0]], "scales": [means[0] + 100], "residual_sh": [torch.zeros(9, 3)]}
    native = ({"splats": splats}, None, None, None, None, {"splats": splats}, None, None)
    monkeypatch.setattr(mirror._WorldMirrorV2Inference, "run_inference", lambda *_args, **_kwargs: native)

    def upsample(*args):
        assert args[-2] == 4
        return native

    monkeypatch.setattr(node, "_build_upsampled_splats", upsample)
    for options in ({}, {"enable_splat_upsample": True, "splat_upsample_max_points": 9_000_000},
                    {"enable_splat_upsample": True, "splat_upsample_max_points": 0}):
        result = node.run_inference(None, torch.ones(1, 14, 28, 3), **options)
        capped = result[0]["splats"]
        assert capped is result[5]["splats"]
        assert len(capped["means"][0]) == 4
        torch.testing.assert_close(capped["scales"][0], capped["means"][0] + 100)
        assert "residual_sh" not in capped
    result = node.run_inference(None, torch.ones(1, 14, 28, 3), splat_max_points=2)
    assert len(result[0]["splats"]["means"][0]) == 2
    result = node.run_inference(None, torch.ones(1, 14, 28, 3), splat_max_points=6)
    assert len(result[0]["splats"]["means"][0]) == 6
