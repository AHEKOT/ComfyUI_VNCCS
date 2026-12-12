"""Render, calibrate and merge camera references for MoGe reconstruction."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from .cg_camera_visibility import (capture_visibility_conflicts, project_pixels as _project_pixels,
                                   reference_depth_range as _reference_depth_range)


REFINED_MOGE_VIEWS = (("up", (0, -2, 0)), ("right", (1, 0, 0)), ("left", (-1, 0, 0)))
MOGE_CAPTURE_NAMES = (*(name for name, _ in REFINED_MOGE_VIEWS), "adaptive")
LEGACY_MOGE_VIEWS = (REFINED_MOGE_VIEWS[0], ("forward", (0, 0, 2)), *REFINED_MOGE_VIEWS[1:])


def require_colmap():
    try:
        import pycolmap
    except ImportError as error:
        raise RuntimeError('MoGe requires PyCOLMAP. Install "pycolmap>=4.1,<5" in the ComfyUI Python environment.') from error
    if getattr(pycolmap, "FeatureExtractionOptions", None) is None:
        raise RuntimeError("MoGe requires PyCOLMAP 4.1 or newer")
    return pycolmap


def _camera_coverage_probe(points, shape, calibration):
    import cv2

    height, width = shape
    probe_scale = 96 / max(height, width)
    probe_height = max(16, round(height * probe_scale))
    probe_width = max(16, round(width * probe_scale))
    probe_shape = (probe_height, probe_width)
    probe_calibration = calibration * np.array([[probe_width / width], [probe_height / height], [1.]])
    kernel = np.ones((3, 3), dtype=np.uint8)

    def probe(center, rotation):
        view = (points - center) @ rotation.T
        ids, y, x, _ = _project_pixels(view[view[:, 2] > 0.05], None, probe_shape, probe_calibration)
        occupied = np.zeros(probe_shape, dtype=np.uint8)
        occupied[y, x] = 1
        return cv2.morphologyEx(occupied, cv2.MORPH_CLOSE, kernel), len(ids) / len(points)

    return probe, probe_shape


def _fit_shifted_camera(points, center, rotation, shape, calibration, check_cancel):
    probe, (probe_height, probe_width) = _camera_coverage_probe(points, shape, calibration)
    upper_view = center[1] < 0
    sign = np.sign(center[0])
    rotation = rotation.astype(np.float32)
    edge_extent = probe_height if upper_view else probe_width
    # Distances are in units of the original view's lower-quartile depth.
    nearby = points[(points[:, 1] > center[1] - 0.08) & (points[:, 1] < 0.08) & (points[:, 2] < 0.5)]

    def measure(candidate):
        occupied, overlap = probe(candidate, rotation)
        if upper_view:
            edge = occupied[::-1, probe_width // 5:4 * probe_width // 5].T
        else:
            edge = occupied[probe_height // 5:4 * probe_height // 5]
            if sign < 0:
                edge = edge[:, ::-1]
        gaps = np.where(edge.any(axis=1), edge.argmax(axis=1), edge_extent)
        return np.quantile(gaps, 0.65) / edge_extent, occupied.mean(), overlap

    edge_margin = 1 / edge_extent
    initial_gap, initial_coverage, initial_overlap = measure(center.astype(np.float32))
    if initial_gap <= edge_margin and initial_coverage >= 0.9:
        return center
    best_score = initial_coverage - 1.2 * max(0., initial_gap - edge_margin)
    best_center = center
    side_steps = (0.,) if upper_view else (0.12, 0.18, 0.24, 0.30, 0.36, 0.42)
    # Advancing the elevated camera crops more of the original view vertically.
    min_overlap = (0.75 if upper_view else 0.95) * initial_overlap
    for side in side_steps:
        for forward in (0., 0.06, 0.12, 0.18, 0.24, 0.30, 0.36, 0.42):
            check_cancel()
            candidate = np.array([sign * side, center[1], forward], dtype=np.float32)
            if len(nearby):
                along = ((nearby @ candidate) / (candidate @ candidate)).clip(0, 1)
                if np.any(np.linalg.norm(nearby - along[:, None] * candidate, axis=1) < 0.08):
                    continue
            gap, coverage, overlap = measure(candidate)
            if coverage < initial_coverage or overlap < min_overlap:
                continue
            travel = math.hypot(side - abs(center[0]), forward)
            score = coverage - 1.2 * max(0., gap - edge_margin) - 0.4 * max(0., initial_overlap - overlap) - 0.14 * travel
            if score > best_score:
                best_score, best_center = score, candidate
    return best_center


def render_shifted_views(mesh, intrinsics, check_cancel, *, turn_camera=True, select_pose=None):
    import torch
    from torch.nn.functional import grid_sample
    from comfy.model_management import get_torch_device
    try:
        from comfy_extras.sam3d_body.rasterizer import _rasterize_person
    except ImportError as error:
        raise RuntimeError("Update ComfyUI to use MoGe Refine views with the native mesh rasterizer") from error

    device = get_torch_device()
    texture = mesh.texture[0].to(device=device, dtype=torch.float32)
    height, width, _ = texture.shape
    texture = texture.permute(2, 0, 1).unsqueeze(0).contiguous()
    vertices = mesh.vertices[0].to(device=device, dtype=torch.float32)
    vertices = vertices * vertices.new_tensor([1, -1, -1])
    faces = mesh.faces[0].to(device=device, dtype=torch.long)
    uvs = mesh.uvs[0].to(device=device, dtype=torch.float32)
    sample = vertices[::max(1, len(vertices) // 4096), 2]
    sample = sample[torch.isfinite(sample) & (sample > 0)]
    if not len(sample):
        raise ValueError("MoGe returned no visible geometry for the shifted views")
    depth_unit = float(torch.quantile(sample, 0.25))
    vertices = vertices / depth_unit
    fx, fy = float(intrinsics[0, 0]) * width, float(intrinsics[1, 1]) * height
    cx, cy = float(intrinsics[0, 2]) * width, float(intrinsics[1, 2]) * height
    if not all(math.isfinite(value) for value in (fx, fy, cx, cy)) or min(fx, fy) <= 0:
        raise ValueError("MoGe returned invalid camera intrinsics for the shifted views")
    # Each view starts at the source pose in OpenCV coordinates (+X right, +Y down).
    calibration = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    probe_points = None
    if turn_camera and len(vertices) >= 512:
        sample_ids = np.random.default_rng(0).choice(len(vertices), min(24_000, len(vertices)), replace=False)
        probe_points = vertices[torch.as_tensor(sample_ids, device=device)].cpu().numpy()
    def capture(view):
        z = view[:, 2]
        view[:, 0] += z * ((cx - width * 0.5) / fx)
        view[:, 1] = view[:, 1] * (fy / fx) + z * ((cy - height * 0.5) / fx)
        z_buffer = vertices.new_full((height * width,), float("inf"))
        colors = vertices.new_zeros((height * width, 3))
        visible = torch.zeros(height * width, device=device, dtype=torch.bool)

        def shade(face_ids, barycentric):
            if not len(face_ids):
                return colors[:0]
            corners = faces[face_ids]
            weights = barycentric / z[corners]
            uv = (uvs[corners] * weights.unsqueeze(-1)).sum(dim=1) / weights.sum(dim=1, keepdim=True)
            grid = (uv * 2 - 1).reshape(1, 1, -1, 2)
            return grid_sample(texture, grid, align_corners=True, padding_mode="border")[0, :, 0].T

        _rasterize_person(view, faces, fx, width, height, z_buffer, colors, visible, shade)
        if not visible.any():
            return None
        return (colors.reshape(1, height, width, 3).cpu(), (~visible.reshape(height, width)).cpu().numpy(),
                z_buffer.reshape(height, width).cpu().numpy() * depth_unit)

    directions = REFINED_MOGE_VIEWS if turn_camera else LEGACY_MOGE_VIEWS
    poses = np.repeat(np.eye(4)[None], 1 + len(directions), axis=0)
    views = []
    sine, cosine = math.sin(math.radians(20)), math.cos(math.radians(20))
    for index, (name, direction) in enumerate(directions, 1):
        check_cancel()
        center = 0.12 * np.asarray(direction)
        rotation = poses[index, :3, :3]
        if turn_camera and name == "up":
            rotation[:] = ((1, 0, 0), (0, cosine, -sine), (0, sine, cosine))
        elif turn_camera and name in ("right", "left"):
            yaw = sine if name == "right" else -sine
            rotation[:] = ((cosine, 0, yaw), (0, 1, 0), (-yaw, 0, cosine))
        if probe_points is not None and name in ("up", "right", "left"):
            center = _fit_shifted_camera(probe_points, center, rotation, (height, width), calibration, check_cancel)
        view = vertices - vertices.new_tensor(center)
        frame = capture(view @ vertices.new_tensor(rotation.T) if turn_camera else view)
        if frame is None:
            raise ValueError("MoGe produced an empty shifted camera view")
        views.append(frame)
        poses[index, :3, 3] = -depth_unit * (rotation @ center)
    if select_pose is not None:
        pose = select_pose(calibration, poses, {i: v[1] for i, v in enumerate(views, 1)})
        if pose is not None:
            check_cancel()
            pose = np.asarray(pose)
            view = vertices @ vertices.new_tensor(pose[:3, :3].T) + vertices.new_tensor(pose[:3, 3] / depth_unit)
            frame = capture(view)
            if frame is not None and frame[1].any():
                views.append(frame)
                poses = np.concatenate((poses, pose[None]))
    return views, calibration, poses


def register_views(images, check_cancel, *, focal_length=None, capture_holes=None):
    colmap = require_colmap()
    if len(images) == len(REFINED_MOGE_VIEWS) + 1 and focal_length is not None:
        labels = ["original", *(name for name, _ in REFINED_MOGE_VIEWS)]
        names = [f"{index:02}-{label}.png" for index, label in enumerate(labels)]
    else:
        names = [f"{index:02}.png" for index in range(len(images))]
    with TemporaryDirectory(prefix="vnccs-colmap-") as temporary:
        root = Path(temporary)
        image_dir = root / "views"
        image_dir.mkdir()
        for name, image in zip(names, images):
            check_cancel()
            rgb = (np.asarray(image) * 255).round().astype(np.uint8)
            Image.fromarray(rgb).save(image_dir / name)
        # The adapter translates one virtual camera without changing its lens.
        reader = colmap.ImageReaderOptions(camera_model="SIMPLE_PINHOLE")
        if focal_length is not None:
            height, width = images.shape[1:3]
            reader.camera_params = f"{focal_length},{width / 2},{height / 2}"
        extraction = colmap.FeatureExtractionOptions(num_threads=len(names), max_image_size=2048)
        matching = colmap.FeatureMatchingOptions(num_threads=len(names), guided_matching=True)
        # QI2 can redraw details and shift keypoints slightly between camera views.
        matching.sift.max_ratio = 0.88
        matching.sift.max_distance = 0.8
        verification = colmap.TwoViewGeometryOptions()
        verification.ransac.max_error = 6.0
        options = colmap.IncrementalPipelineOptions(min_model_size=len(names), multiple_models=False)
        if focal_length is not None:
            options.ba_refine_focal_length = False
            options.mapper.abs_pose_refine_focal_length = False
        options.mapper.init_min_num_inliers = 60
        options.mapper.init_max_error = verification.ransac.max_error
        options.mapper.init_min_tri_angle = 3.0
        options.mapper.abs_pose_min_num_inliers = 20
        options.mapper.abs_pose_min_inlier_ratio = 0.20
        options.mapper.filter_max_reproj_error = verification.ransac.max_error
        options.triangulation.ignore_two_view_tracks = False
        attempts = ("full", "masked") if capture_holes else ("full",)
        for attempt in attempts:
            if attempt == "masked":
                # Generated pixels in capture holes can dominate matching with no usable parallax.
                mask_dir = root / "masks"
                mask_dir.mkdir()
                for index, name in enumerate(names):
                    holes = capture_holes.get(index)
                    mask = np.full(images.shape[1:3], 255, dtype=np.uint8) if holes is None else (~holes).astype(np.uint8) * 255
                    Image.fromarray(mask).save(mask_dir / (name + ".png"))
                reader.mask_path = mask_dir
            database = root / f"{attempt}.db"
            check_cancel()
            colmap.extract_features(database, image_dir, camera_mode=colmap.CameraMode.SINGLE,
                                    reader_options=reader, extraction_options=extraction, device=colmap.Device.cpu)
            check_cancel()
            colmap.match_exhaustive(database, matching_options=matching, verification_options=verification, device=colmap.Device.cpu)
            check_cancel()
            reconstructions = colmap.incremental_mapping(database, image_dir, root / attempt, options=options)
            check_cancel()
            reconstruction = next((model for model in reconstructions.values() if model.num_reg_images() == len(names)), None)
            if reconstruction is not None:
                registered = {image.name: image for image in map(reconstruction.image, reconstruction.reg_image_ids())}
                break
        else:
            raise ValueError(f"COLMAP could not register all {len(names)} views in one scene. "
                             "The generated views must share consistent scene details.")

        calibration = registered[names[0]].camera.calibration_matrix()
        if not np.isfinite(calibration).all() or min(calibration[0, 0], calibration[1, 1]) <= 0:
            raise ValueError("COLMAP returned invalid camera intrinsics")
        poses, tracks = [], []
        for name in names:
            check_cancel()
            image = registered[name]
            pose = np.eye(4)
            pose[:3] = image.cam_from_world().matrix()
            if not np.isfinite(pose).all():
                raise ValueError("COLMAP returned an invalid camera pose")
            poses.append(pose)
            tracks.append(np.asarray([
                (*point.xy, pose[2, :3] @ reconstruction.point3D(point.point3D_id).xyz + pose[2, 3])
                for point in image.points2D if point.has_point3D()
            ], dtype=np.float64).reshape(-1, 3))
    return calibration, np.stack(poses), tracks


def depth_transform(depth, tracks):
    height, width = depth.shape
    x, y, observed = tracks.T
    valid = np.isfinite(tracks).all(axis=1) & (x >= 0) & (x < width) & (y >= 0) & (y < height) & (observed > 0)
    x, y, observed = x[valid].astype(np.intp), y[valid].astype(np.intp), observed[valid]
    predicted = depth[y, x]
    valid = np.isfinite(predicted) & (predicted > 0)
    predicted, observed = predicted[valid], observed[valid]
    ratios = observed / predicted
    if ratios.size < 8:
        raise ValueError("MoGe depths could not be aligned with the reference observations")
    median = np.median(ratios)
    robust = np.abs(ratios - median) <= 0.25 * median
    inliers = ratios[robust]
    if inliers.size < max(8, math.ceil(ratios.size / 2)):
        raise ValueError("MoGe depths could not be aligned with the reference observations")
    scale = float(np.median(inliers))
    # A shift is unstable when the shared observations are all at similar depths.
    if inliers.size < 12 or np.ptp(np.percentile(predicted[robust], [10, 90])) < 0.25 * np.median(predicted[robust]):
        return scale, 0.
    samples, target = predicted[robust], observed[robust]
    affine_scale, offset = np.linalg.lstsq(np.column_stack((samples, np.ones_like(samples))) / target[:, None],
                                          np.ones_like(target), rcond=None)[0]
    error = np.abs(scale * samples - target) / target
    affine_error = np.abs(affine_scale * samples + offset - target) / target
    if (0.5 * scale <= affine_scale <= 1.5 * scale and abs(offset) <= 0.35 * np.median(target)
            and np.percentile(affine_error, 75) < 0.8 * np.percentile(error, 75)):
        return float(affine_scale), float(offset)
    return scale, 0.


def triangulate_camera_tracks(images, cameras, capture_holes, check_cancel):
    """Measure depth in the supplied cameras' units from matching image features."""
    import cv2

    height, width = images.shape[1:3]
    scale = min(1., 1600 / max(width, height))
    size = (round(width * scale), round(height * scale))
    k = np.asarray(cameras["intrinsics"]) * np.array([size[0] / width, size[1] / height, 1.])[:, None]
    poses = np.asarray(cameras["world_to_camera"])
    projections = k @ poses[:, :3]
    centers = np.linalg.inv(poses)[:, :3, 3]
    sift = cv2.SIFT_create(nfeatures=4000)
    matcher = cv2.BFMatcher()
    tracks = [[] for _ in images]
    for i, image in enumerate(images):
        check_cancel()
        gray = cv2.cvtColor(image.detach().cpu().float().numpy(), cv2.COLOR_RGB2GRAY)
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        holes = capture_holes.get(i)
        mask = None if holes is None else cv2.resize((~holes).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
        keys, desc = sift.detectAndCompute((gray * 255).round().astype(np.uint8), mask)
        pixels = np.array([key.pt for key in keys]) + 0.5  # Capture K uses pixel-edge coordinates.
        if i == 0:
            source, source_desc = pixels, desc
            continue
        if source_desc is None or desc is None or min(len(desc), len(source_desc)) < 2:
            continue
        reverse = {m.queryIdx: m.trainIdx for m, n in matcher.knnMatch(desc, source_desc, k=2)
                   if m.distance < 0.75 * n.distance}
        pairs = [(m.queryIdx, m.trainIdx) for m, n in matcher.knnMatch(source_desc, desc, k=2)
                 if m.distance < 0.75 * n.distance and reverse.get(m.trainIdx) == m.queryIdx]
        if len(pairs) < 8:
            continue
        a, b = np.asarray(pairs).T
        uv0, uv1 = source[a], pixels[b]
        homogeneous = cv2.triangulatePoints(projections[0], projections[i], uv0.T, uv1.T).T
        finite = np.abs(homogeneous[:, 3]) > 1e-10
        world = homogeneous[finite, :3] / homogeneous[finite, 3:]
        # Nearly parallel rays cannot measure scale reliably.
        ray0, ray1 = world - centers[0], world - centers[i]
        cross = np.linalg.norm(np.cross(ray0, ray1), axis=1)
        valid = cross > math.sin(math.radians(2)) * np.linalg.norm(ray0, axis=1) * np.linalg.norm(ray1, axis=1)
        observations = []
        for index, uv in ((0, uv0[finite]), (i, uv1[finite])):
            projected = world @ projections[index, :, :3].T + projections[index, :, 3]
            z = projected[:, 2]
            residual = projected[:, :2] - uv * z[:, None]
            valid &= (z > 0) & (np.linalg.norm(residual, axis=1) <= 1.5 * z)
            observations.append(np.column_stack((uv / size, z)))
        tracks[0].append(observations[0][valid])
        tracks[i].append(observations[1][valid])
    return [np.concatenate(parts) if parts else np.empty((0, 3)) for parts in tracks]


def capture_depth_tracks(raw_rgb, generated, existing, anchors):
    import cv2

    height, width = existing.shape
    sift = cv2.SIFT_create(nfeatures=4000)
    mask = cv2.erode(anchors.astype(np.uint8), np.ones((5, 5), dtype=np.uint8))
    first, desc = sift.detectAndCompute(cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2GRAY), mask)
    second, candidate = sift.detectAndCompute(cv2.cvtColor(generated, cv2.COLOR_RGB2GRAY), mask)
    # The composite preserves pixels in reliable overlap, including areas without SIFT features.
    step = max(1, math.ceil(math.sqrt(height * width / 4096)))
    matching = np.abs(raw_rgb[::step, ::step].astype(np.int16) - generated[::step, ::step]).max(axis=-1) <= 8
    ys, xs = np.nonzero(anchors[::step, ::step] & matching)
    ys, xs = ys * step, xs * step
    tracks = np.column_stack((xs + 0.5, ys + 0.5, existing[ys, xs]))
    feature_tracks = []
    if desc is not None and candidate is not None and len(candidate) >= 2:
        for match, alternative in cv2.BFMatcher().knnMatch(desc, candidate, k=2):
            x, y = first[match.queryIdx].pt
            point = second[match.trainIdx].pt
            if match.distance < 0.78 * alternative.distance and math.dist((x, y), point) <= 0.01 * max(width, height):
                z = existing[int(y), int(x)]
                if np.isfinite(z):
                    feature_tracks.append((*point, z))
    return np.concatenate((tracks, np.asarray(feature_tracks, dtype=np.float64).reshape(-1, 3)))


def _read_moge_mesh(path):
    """Read the single indexed triangle primitive produced by MeshToFile3D."""
    import struct

    def natural(value):
        if type(value) is not int or value < 0:
            raise ValueError("Invalid MoGe mesh offset or count")
        return value

    try:
        with path.open("rb") as stream:
            magic, version, total, length, kind = struct.unpack("<4sIII4s", stream.read(20))
            if (magic != b"glTF" or version != 2 or kind != b"JSON" or length > 4 * 1024 * 1024
                    or total != path.stat().st_size):
                raise ValueError("Unsupported saved MoGe mesh")
            document = json.loads(stream.read(length))
            size, kind = struct.unpack("<I4s", stream.read(8))
            offset = stream.tell()
            if kind != b"BIN\x00" or not size or size != total - offset:
                raise ValueError("Invalid saved MoGe mesh buffer")
            data = np.memmap(stream, mode="r", dtype=np.uint8, offset=offset, shape=(size,))

        def accessor(index, channels):
            item = document["accessors"][natural(index)]
            view = document["bufferViews"][natural(item["bufferView"])]
            types = {5126: "<f4"} if channels == 3 else {5123: "<u2", 5125: "<u4"}
            if (view.get("buffer", 0) != 0 or "sparse" in item or item.get("normalized")
                    or item["type"] != ("VEC3" if channels == 3 else "SCALAR")):
                raise ValueError("Unsupported MoGe mesh accessor")
            dtype = np.dtype(types[item["componentType"]])
            width = channels * dtype.itemsize
            count, stride = natural(item["count"]), natural(view.get("byteStride", width))
            start = natural(view.get("byteOffset", 0))
            relative, length = natural(item.get("byteOffset", 0)), natural(view["byteLength"])
            if (not count or stride < width or stride % dtype.itemsize or (start + relative) % dtype.itemsize
                    or start + length > size or relative + (count - 1) * stride + width > length):
                raise ValueError("MoGe mesh accessor exceeds its buffer view")
            return np.ndarray((count, channels), dtype, data, start + relative, (stride, dtype.itemsize))

        mesh, = document["meshes"]
        primitive, = mesh["primitives"]
        if primitive.get("mode", 4) != 4:
            raise ValueError("MoGe mesh must use triangles")
        vertices = accessor(primitive["attributes"]["POSITION"], 3)
        faces = accessor(primitive["indices"], 1).reshape(-1, 3)
        if faces.max() >= len(vertices) or not np.isfinite(vertices).all():
            raise ValueError("Invalid MoGe mesh geometry")
        return vertices.copy(), faces.astype(np.int64)
    except (KeyError, IndexError, TypeError, OverflowError, struct.error, ValueError) as error:
        raise ValueError(f"Invalid saved MoGe mesh ({error})") from error


def rasterize_expansion_depth(path, camera, shape, focal, check_cancel):
    import torch
    from comfy.model_management import get_torch_device
    from comfy_extras.sam3d_body.rasterizer import _rasterize_person

    check_cancel()
    vertices, faces = map(torch.from_numpy, _read_moge_mesh(path))

    position = vertices.new_tensor(camera["position"])
    forward = torch.nn.functional.normalize(vertices.new_tensor(camera["target"]) - position, dim=0)
    right = torch.linalg.cross(forward, vertices.new_tensor(camera["up"]))
    if right.norm() < 1e-6:
        raise ValueError("The MoGe capture camera has an invalid up direction")
    right = torch.nn.functional.normalize(right, dim=0)
    basis = torch.stack((right, torch.linalg.cross(forward, right), forward), dim=1)
    view = (vertices - position) @ basis
    height, width = shape
    device = get_torch_device()
    check_cancel()
    z_buffer = torch.full((height * width,), float("inf"), device=device)
    visible = torch.zeros(height * width, dtype=torch.bool, device=device)
    dummy = torch.zeros((height * width, 3), device=device)
    # Normalize only for the rasterizer's fixed 0.05 near plane. Keep anchors in mesh units.
    positive = view[::max(1, len(view) // 4096), 2]
    positive = positive[positive > 0]
    if not len(positive):
        raise ValueError("The capture does not see the saved MoGe scene")
    unit = float(positive.median()) * 0.1
    _rasterize_person((view / unit).to(device), faces.to(device), focal, width, height, z_buffer, dummy, visible,
                      lambda ids, _weights: dummy.new_zeros((len(ids), 3)))
    existing = z_buffer.reshape(height, width).cpu().numpy() * unit
    pose = np.eye(4)
    flip = vertices.new_tensor([1, -1, -1])
    pose[:3, :3] = (basis.T * flip).numpy()
    pose[:3, 3] = (-basis.T @ position).numpy()
    return existing, pose


def align_expansion_depth(path, camera, raw, refined, depth, focal, check_cancel):
    height, width = depth.shape
    existing, pose = rasterize_expansion_depth(path, camera, depth.shape, focal, check_cancel)
    raw_rgb = np.asarray(raw.resize((width, height), Image.Resampling.LANCZOS))
    generated = (refined.numpy() * 255).round().astype(np.uint8)
    tracks = capture_depth_tracks(raw_rgb, generated, existing, depth_interior(existing))
    if len(tracks) < 12:
        raise ValueError("QI2 changed too much of the captured geometry to align the expanded MoGe view")
    try:
        scale, offset = depth_transform(depth.numpy(), tracks)
    except ValueError as error:
        raise ValueError("The expanded view's MoGe depth disagrees with the saved scene") from error
    return pose, scale, offset, existing


def depth_interior(depth):
    near, far = _reference_depth_range(depth)
    return (near > 0) & (far - near <= 0.04 * depth)


def anchor_camera_captures(images, source_depth, captures):
    """Pair each trusted depth with the actual pixel rendered at that depth."""
    import cv2
    import torch

    if len(captures) + 1 != len(images) or source_depth.shape != images.shape[1:3]:
        raise ValueError("Capture depths must match the reconstruction frames")
    source = source_depth.detach().cpu().numpy()
    depths = {0: np.where(np.isfinite(source) & (source > 0), source, 0).astype(np.float32)}
    for i, (raw, holes, depth) in enumerate(captures, 1):
        if raw.shape != images[i:i + 1].shape or depth.shape != source.shape or holes.shape != source.shape:
            raise ValueError("Capture colors, depths and masks must share the calibrated grid")
        difference = (raw[0] - images[i]).abs().mean(dim=-1).numpy()
        # A redrawn edge can move inside a locally similar patch. Require agreement at both scales.
        agrees = (difference <= 32 / 255) & (cv2.blur(difference, (5, 5)) <= 32 / 255)
        known = ~holes & np.isfinite(depth) & (depth > 0) & agrees
        depths[i] = np.where(known, depth, 0).astype(np.float32)
        images[i] = torch.where(torch.from_numpy(known)[..., None], raw[0], images[i])
    return depths


def composite_capture(raw, generated, depth):
    import cv2

    raw_rgb = np.asarray(raw.resize(generated.size, Image.Resampling.LANCZOS), dtype=np.float32)
    generated_rgb = np.asarray(generated, dtype=np.float32)
    agreement = cv2.blur(np.abs(raw_rgb - generated_rgb).mean(axis=-1), (5, 5)) <= 32
    reliable = depth_interior(depth) & agreement
    if reliable.all():
        return Image.fromarray(raw_rgb.astype(np.uint8))
    distance = cv2.distanceTransform(reliable.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_3)
    weight = (distance / 3).clip(0, 1)[..., None]
    pixels = generated_rgb + (raw_rgb - generated_rgb) * weight
    return Image.fromarray(pixels.round().astype(np.uint8))


def _surface_quality(depth, calibration):
    fx, fy, cx, cy = calibration[0, 0], calibration[1, 1], calibration[0, 2], calibration[1, 2]
    height, width = depth.shape
    valid = np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, 0)
    dy, dx = np.gradient(z)
    # The perspective surface normal is proportional to (-fx*dx, -fy*dy, z + (u-cx)*dx + (v-cy)*dy).
    u = np.arange(width, dtype=np.float32) + 0.5 - cx
    v = np.arange(height, dtype=np.float32)[:, None] + 0.5 - cy
    normal = np.sqrt((fx * dx) ** 2 + (fy * dy) ** 2 + (z + u * dx + v * dy) ** 2)
    ray = np.sqrt(1 + (u / fx) ** 2 + (v / fy) ** 2)
    quality = fx * fy / np.maximum(normal * ray * z, 1e-10)
    return np.where(valid, quality, 0)


def _consensus_depths(depths, calibrations, poses, check_cancel):
    import cv2

    height, width = depths.shape[1:]
    step = max(1, math.ceil(math.sqrt(height * width / 300_000)))
    y, x = np.mgrid[:height:step, :width:step]
    interiors = [depth_interior(depth) for depth in depths]
    camera_to_world = np.linalg.inv(poses)
    aligned = []
    for index, (depth, calibration) in enumerate(zip(depths, calibrations, strict=True)):
        check_cancel()
        grid = interiors[index][::step, ::step]
        ys, xs = y[grid], x[grid]
        values = depth[ys, xs]
        rays = np.column_stack(((xs + 0.5 - calibration[0, 2]) / calibration[0, 0],
                                (ys + 0.5 - calibration[1, 2]) / calibration[1, 1], np.ones_like(values)))
        points = rays * values[:, None]
        correction = np.zeros(len(points), dtype=np.float32)
        support = np.ones_like(correction)
        for other, target in enumerate(calibrations):
            if other == index:
                continue
            check_cancel()
            transform = poses[other] @ camera_to_world[index]
            ids, py, px, projected = _project_pixels(points, transform, (height, width), target)
            visible = interiors[other][py, px]
            ids, py, px, projected = ids[visible], py[visible], px[visible], projected[visible]
            slope = rays[ids] @ transform[2, :3]
            # Use only nearby surfaces that agree in the overlap. Never pull a point across an occlusion.
            error = depths[other, py, px] - projected
            delta = np.divide(error, slope, out=np.zeros_like(error), where=slope > 0.25)
            agrees = (slope > 0.25) & (np.abs(delta) <= 0.08 * np.minimum(values[ids], values[ids] + delta))
            ids, delta, slope = ids[agrees], delta[agrees], slope[agrees]
            refined = rays[ids] * (values[ids] + delta)[:, None]
            checked, py, px, projected = _project_pixels(refined, transform, (height, width), target)
            stable = interiors[other][py, px] & (np.abs(depths[other, py, px] - projected) <= 0.02 * projected)
            checked = checked[stable]
            # A grazing observation gives a weaker constraint along the current ray.
            weight = slope[checked].clip(max=1)
            correction[ids[checked]] += weight * delta[checked]
            support[ids[checked]] += weight
        field = np.zeros(grid.shape, dtype=np.float32)
        field[grid] = correction / support
        if step > 1:
            field = cv2.warpAffine(field, np.array([[step, 0, 0], [0, step, 0]], dtype=np.float32),
                                   (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        result = depth.copy()
        valid = interiors[index]
        bound = 0.08 * depth[valid]
        result[valid] += field[valid].clip(-bound, bound)
        aligned.append(result)
    return np.stack(aligned)


def _overlap_faces(vertices, triangles, index, depths, calibrations, poses, camera_to_world, qualities, interiors):
    shape = depths.shape[1:]
    indices, y, x, _ = _project_pixels(vertices, None, shape, calibrations[index])
    own_quality = np.zeros(len(vertices), dtype=np.float32)
    own_quality[indices] = qualities[index][y, x]
    covered = np.zeros(len(triangles), dtype=bool)
    corroborated = np.zeros(len(vertices), dtype=bool)
    contradicted = np.zeros(len(vertices), dtype=bool)
    for other, calibration in enumerate(calibrations):
        if other == index:
            continue
        ids, y, x, z = _project_pixels(vertices, poses[other] @ camera_to_world[index], shape, calibration)
        interior = interiors[other][y, x]
        ids, y, x, z = ids[interior], y[interior], x[interior], z[interior]
        observed = depths[other, y, x]
        competing, own = qualities[other][y, x], own_quality[ids]
        comparable = np.abs(z - observed) <= 0.06 * z
        # Pairwise quality tolerances let three views reject the same surface in a cycle.
        wins = (competing > own) | ((other < index) & (competing == own))
        corroborated[ids[comparable]] = True
        contradicted[ids[(competing > 1.2 * own) & (z < 0.82 * observed)]] = True
        # Drop only faces fully covered by one observation. Different winners at the
        # three corners do not establish coverage and used to cut cracks in the mesh.
        view_coverage = np.zeros(len(vertices), dtype=bool)
        view_coverage[ids[comparable & wins]] = True
        covered |= view_coverage[triangles].all(axis=1)
    return covered | (contradicted & ~corroborated)[triangles].all(axis=1)


def _restore_reference_coverage(surfaces, shape, calibration, check_cancel, *,
                                reference_to_camera=None, source_index=None):
    import torch
    from comfy_extras.sam3d_body.rasterizer import _rasterize_person

    height, width = shape
    # Sample between source pixels, where the viewport can expose narrow seams.
    sampling = min(2., max(1., math.sqrt(8_000_000 / (height * width))))
    height, width = round(height * sampling), round(width * sampling)
    z_buffer = torch.full((height * width,), torch.inf)
    visible = torch.zeros(height * width, dtype=torch.bool)
    owners = torch.full((height * width, 3), -1.)
    reference = surfaces[0][0]
    sample = reference[::max(1, len(reference) // 4096), 2]
    unit = max(float(sample.median()) * 0.001, 1e-8) if len(sample) else 1.
    scale = reference.new_tensor([calibration[0, 0] * width / shape[1], calibration[1, 1] * height / shape[0]])
    shift = reference.new_tensor([(calibration[0, 2] / shape[1] - 0.5) * width,
                                  (calibration[1, 2] / shape[0] - 0.5) * height])

    # A replacement must cover the same pixels after meshing and culling.
    for recover in (False, True):
        for index, (vertices, faces, dropped, _) in enumerate(surfaces):
            if recover and source_index is not None and index != source_index:
                continue
            selected = torch.where(dropped == recover)[0]
            if not len(selected):
                continue
            if reference_to_camera is None:
                view = vertices / unit
            else:
                view = (vertices @ reference_to_camera[:3, :3].T + reference_to_camera[:3, 3]) / unit
            view[:, :2] = view[:, :2] * scale + view[:, 2:] * shift

            def shade(ids, _weights):
                colors = owners.new_zeros((len(ids), 3))
                if recover:
                    colors[:, 0] = chunk[ids]
                    colors[:, 1] = index
                return colors

            for chunk in selected.split(250_000):
                check_cancel()
                _rasterize_person(view, faces[chunk], 1., width, height, z_buffer, owners, visible, shade)
        if not recover:
            if visible.all():
                return
            z_buffer[visible] = 0
            owners.fill_(-1)

    for index, (vertices, faces, dropped, _) in enumerate(surfaces):
        recovered = owners[owners[:, 1] == index, 0].long()
        if len(recovered):
            # Keep one ring of existing triangles around each repair for subpixel cracks.
            boundary = torch.zeros(len(vertices), dtype=torch.bool)
            boundary[faces[recovered].flatten()] = True
            dropped &= ~boundary[faces].any(dim=1)


def _repair_capture_visibility(depth, image, holes, raw, observed, depth_range, reference_image,
                               calibration, reference_calibration, to_reference):
    """Remove invented foreground in known empty space and interpolate supported background."""
    y, x, target, tolerance, uncertainty = capture_visibility_conflicts(
        depth, holes, observed, depth_range, calibration, reference_calibration, to_reference)
    if not len(y):
        return holes, None
    eligible = holes.copy()
    eligible[y, x] = False

    # Bridge a narrow disocclusion only when opposite capture pixels saw the rear surface.
    # Interpolate inverse depth (linear on a projected plane) and its original captured color.
    height, width = holes.shape
    radius = min(32, max(2, round(min(calibration[0, 0], calibration[1, 1]) * math.tan(math.radians(2)))))
    best = np.full(len(x), np.inf)
    background = np.zeros(len(x), dtype=np.float32)
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        sides = []
        for sign in (-1, 1):
            distance = np.zeros(len(x), dtype=np.intp)
            for step in range(1, radius + 1):
                sx, sy = x + sign * dx * step, y + sign * dy * step
                inside = (sx >= 0) & (sx < width) & (sy >= 0) & (sy < height) & (distance == 0)
                k = np.flatnonzero(inside)
                sample = observed[sy[k], sx[k]]
                ok = ~holes[sy[k], sx[k]] & (np.abs(sample - target[k]) <= tolerance[k]) & (sample > 0)
                distance[k[ok]] = step
            sides.append(distance)
        left, right = sides
        span = (left + right) * math.hypot(dx, dy)
        k = np.flatnonzero((left > 0) & (right > 0) & (span < best))
        if len(k):
            best[k] = span[k]
            a = y[k] - dy * left[k], x[k] - dx * left[k]
            b = y[k] + dy * right[k], x[k] + dx * right[k]
            t = left[k] / (left[k] + right[k])
            background[k] = 1 / ((1 - t) / observed[a] + t / observed[b])
            image[y[k], x[k]] = raw[a] * (1 - t[:, None]) + raw[b] * t[:, None]
    # A rear point can also be directly visible in the original image, particularly
    # at gaps left by capture meshing. Sample it only if the changed ray still hits that surface.
    pending = np.flatnonzero(background == 0)
    rays = np.column_stack(((x[pending] + .5 - calibration[0, 2]) / calibration[0, 0],
                            (y[pending] + .5 - calibration[1, 2]) / calibration[1, 1], np.ones(len(pending))))
    match, v, u, z = _project_pixels(rays * target[pending, None], to_reference, holes.shape, reference_calibration)
    near, far = (limit[v, u] for limit in depth_range)
    ray_z = rays[match] @ to_reference[2, :3]
    bound = tolerance[pending[match]] * ray_z
    hit = (near > 0) & (np.abs(z - near) <= bound) & (np.abs(z - far) <= bound)
    k = pending[match[hit]]
    background[k] = target[k] + (far[hit] - z[hit]) / ray_z[hit]
    image[y[k], x[k]] = reference_image[v[hit], u[hit]]
    filled = background > 0
    if not filled.any():
        return eligible, None
    patch = _capture_background_mesh(y[filled], x[filled], background[filled], holes, observed,
                                     calibration, reference_calibration, to_reference, depth_range, uncertainty)
    return eligible, patch


def _capture_background_mesh(y, x, depth, holes, observed, calibration, reference_calibration,
                             to_reference, depth_range, uncertainty):
    import cv2
    import torch

    # A separate rear layer can extend under the silhouette. Stitching the two depths
    # into a single grid instead cuts a slit wherever the mesh rejects a steep triangle.
    height, width = holes.shape
    missing = np.ones(holes.shape, dtype=np.uint8)
    missing[y, x] = 0
    distance, labels = cv2.distanceTransformWithLabels(missing, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    py, px = np.nonzero(distance <= 2)
    index = np.empty(len(depth) + 1, dtype=np.intp)
    index[labels[y, x]] = np.arange(len(depth))
    sample = index[labels[py, px]]
    z = depth[sample]
    rays = np.column_stack(((px + .5 - calibration[0, 2]) / calibration[0, 0],
                            (py + .5 - calibration[1, 2]) / calibration[1, 1], np.ones(len(px))))
    vertices = (rays * z[:, None]).astype(np.float32)
    ids, v, u, projected = _project_pixels(vertices, to_reference, holes.shape, reference_calibration)
    near, far = (limit[v, u] for limit in depth_range)
    keep = holes[py, px] | (z >= observed[py, px])
    keep[ids] &= projected >= near - np.maximum(near * uncertainty, far - near)
    grid = np.full(holes.shape, -1, dtype=np.int32)
    grid[py[keep], px[keep]] = np.flatnonzero(keep)
    a, b, c, d = grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]
    quads = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
    a, b, c, d = (corner[quads] for corner in (a, b, c, d))
    faces = np.concatenate((np.column_stack((a, c, b)), np.column_stack((a, d, c))))
    corners = z[faces]
    faces = faces[np.ptp(corners, axis=1) <= .04 * corners.min(axis=1)]
    if not len(faces):
        return None
    uv = np.column_stack((x[sample] / max(1, width - 1), y[sample] / max(1, height - 1)))
    return torch.from_numpy(vertices), torch.from_numpy(faces).long(), torch.from_numpy(uv.astype(np.float32))


def fuse_moge_views(depth, images, cameras, call_node, check_cancel, *, capture_holes=None, capture_samples=None):
    calibration = np.asarray(cameras["intrinsics"], dtype=np.float64)
    poses = np.asarray(cameras["world_to_camera"], dtype=np.float64)
    scales = np.asarray(cameras["depth_scales"], dtype=np.float32)
    count = len(images)
    offsets = np.asarray(cameras.get("depth_offsets", np.zeros(count)), dtype=np.float32)
    if (tuple(depth.shape) != tuple(images.shape[:3]) or calibration.shape != (count, 3, 3)
            or poses.shape != (count, 4, 4) or scales.shape != (count,) or offsets.shape != (count,)
            or not np.isfinite(calibration).all() or not np.isfinite(poses).all() or not np.isfinite(scales).all()
            or not np.isfinite(offsets).all()
            or np.any(scales <= 0) or np.any(calibration[:, (0, 1), (0, 1)] <= 0)):
        raise ValueError("Saved camera calibration does not match the reconstruction frames")
    if capture_holes is not None and (not set(capture_holes).issubset(range(1, count))
            or any(mask.shape != tuple(depth.shape[1:]) or mask.dtype != np.bool_ for mask in capture_holes.values())):
        raise ValueError("Capture masks do not match the reconstruction frames")
    if capture_samples is not None and (not capture_samples.keys() <= (capture_holes or {}).keys()
            or any(rgb.shape != tuple(images.shape[1:]) or z.shape != tuple(depth.shape[1:])
                   for rgb, z in capture_samples.values())):
        raise ValueError("Capture samples do not match the reconstruction frames")
    import torch

    valid = torch.isfinite(depth) & (depth > 0)
    aligned = depth * torch.as_tensor(scales)[:, None, None] + torch.as_tensor(offsets)[:, None, None]
    backgrounds = {}
    if capture_samples:
        images = images.clone()
        capture_holes = capture_holes.copy()
        depth_range = _reference_depth_range(aligned[0].masked_fill(~valid[0], 0).numpy())
        # Outside the outer ring of mesh vertices the original depth map provides
        # no triangle behind a projected sample, especially for decimated grids.
        near = depth_range[0]
        stride = max(1, math.ceil(max(near.shape) / 2048))
        near[:stride] = near[-stride:] = 0
        near[:, :stride] = near[:, -stride:] = 0
        for index, (raw, observed) in capture_samples.items():
            check_cancel()
            capture_holes[index], backgrounds[index] = _repair_capture_visibility(
                aligned[index].numpy(), images[index].numpy(), capture_holes[index] & valid[index].numpy(),
                raw, observed, depth_range, images[0].numpy(), calibration[index], calibration[0],
                poses[0] @ np.linalg.inv(poses[index]))
    return _mesh_moge_surfaces(aligned.masked_fill(~valid, torch.inf), images, calibration, poses, call_node,
                               check_cancel, capture_holes=capture_holes, backgrounds=backgrounds)


def _mesh_moge_surfaces(depth, images, calibrations, poses, call_node, check_cancel, *, capture_holes=None,
                        backgrounds=None):
    import cv2
    import torch

    depth = depth.masked_fill(~torch.isfinite(depth) | (depth <= 0), torch.inf)
    # Shifted captures already render the source surface in their observed pixels.
    # Re-estimated depths from those pixels must not move or replace that surface.
    depth_maps = (depth.numpy() if capture_holes is not None
                  else _consensus_depths(depth.numpy(), calibrations, poses, check_cancel))
    depth = torch.from_numpy(depth_maps)
    qualities = [_surface_quality(view, calibration) for view, calibration in zip(depth_maps, calibrations, strict=True)]
    # Keep both surfaces across a small band at image and occlusion edges.
    interiors = [cv2.erode(depth_interior(view).astype(np.uint8), np.ones((3, 3), dtype=np.uint8),
                           borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool) for view in depth_maps]
    for index, holes in (capture_holes or {}).items():
        interiors[index] &= holes
    camera_to_world = np.linalg.inv(poses)
    count, height, width, _ = images.shape
    flip_yz = torch.tensor([1., -1., -1.])
    rows = math.ceil(count / 2)
    tile_height = min(height, 8192 // rows)
    if tile_height < height:
        images = torch.nn.functional.interpolate(images.movedim(-1, 1), size=(tile_height, width),
                                                 mode="bilinear", align_corners=False, antialias=True).movedim(1, -1)
    source_pixels = torch.tensor([width - 1, tile_height - 1])
    texture_size = torch.tensor([2 * width, rows * tile_height])
    texture = images.new_zeros((rows * tile_height, 2 * width, 3))
    vertices, faces, uvs = [], [], []
    surfaces = []
    stride = max(1, math.ceil(max(width, height) / 2048))
    for index, (view_depth, calibration) in enumerate(zip(depth, calibrations, strict=True)):
        check_cancel()
        fx, fy, cx, cy = calibration[0, 0], calibration[1, 1], calibration[0, 2], calibration[1, 2]
        x = (torch.arange(width, dtype=torch.float32) + 0.5 - cx) / fx
        y = (torch.arange(height, dtype=torch.float32) + 0.5 - cy) / fy
        points = torch.stack((view_depth * x, view_depth * y[:, None], view_depth), dim=-1)
        view = {"points": points.unsqueeze(0), "depth": view_depth.unsqueeze(0), "intrinsics": calibration}
        mesh, = call_node("MoGePointMapToMesh", moge_geometry=view, batch_index=0, texture=False,
                          decimation=stride, discontinuity_threshold=0.)
        verts, triangles = mesh.vertices[0] * flip_yz, mesh.faces[0].long()
        # Reject triangles across depth jumps without cutting a strip along either surface.
        corner_depths = verts[:, 2][triangles]
        near = corner_depths.amin(dim=1)
        triangles = triangles[(corner_depths.amax(dim=1) - near) <= 0.04 * near]
        if capture_holes is not None and index == 0:
            covered = np.zeros(len(triangles), dtype=bool)
        else:
            if capture_holes is not None and index in capture_holes:
                ids, y, x, _ = _project_pixels(np.asarray(verts), None, (height, width), calibration)
                new = np.zeros(len(verts), dtype=bool)
                new[ids] = capture_holes[index][y, x]
                # Exclude these faces before coverage repair so it cannot bring the copies back.
                triangles = triangles[new[triangles.numpy()].all(axis=1)]
            covered = _overlap_faces(np.asarray(verts), triangles.numpy(), index, depth_maps, calibrations, poses,
                                     camera_to_world, qualities, interiors)
        transform = torch.from_numpy(poses[0] @ camera_to_world[index]).float()
        uv = mesh.uvs[0]
        background = backgrounds.get(index) if backgrounds else None
        if background is not None:
            patch, faces_bg, uv_bg = background
            triangles = torch.cat((triangles, faces_bg + len(verts)))
            verts, uv = torch.cat((verts, patch)), torch.cat((uv, uv_bg))
            covered = np.pad(covered, (0, len(faces_bg)))
        surfaces.append((verts @ transform[:3, :3].T + transform[:3, 3], triangles, torch.from_numpy(covered), uv))

    if any(dropped.any() for _, _, dropped, _ in surfaces):
        _restore_reference_coverage(surfaces, (height, width), calibrations[0], check_cancel)
        # Bound the coverage checks as saved scenes accumulate more views.
        for index in range(1, min(count, 6)):
            if surfaces[index][2].any():
                transform = torch.from_numpy(poses[index] @ camera_to_world[0]).float()
                _restore_reference_coverage(surfaces, (height, width), calibrations[index], check_cancel,
                                            reference_to_camera=transform, source_index=index)

    offset = 0
    for index, (verts, triangles, dropped, uv) in enumerate(surfaces):
        triangles = triangles[~dropped]
        if not len(triangles):
            continue
        used = torch.zeros(len(verts), dtype=torch.bool)
        used[triangles.flatten()] = True
        vertices.append(verts[used])
        faces.append((used.cumsum(0) - 1)[triangles] + offset)
        offset += len(vertices[-1])
        top, left = index // 2 * tile_height, index % 2 * width
        texture[top:top + tile_height, left:left + width] = images[index]
        tile = torch.tensor([left + 0.5, top + 0.5])
        uvs.append((uv[used] * source_pixels + tile) / texture_size)

    if not faces:
        raise ValueError("MoGe found no consistent surfaces across the reconstruction views")
    return type(mesh)(vertices=(torch.cat(vertices) * flip_yz)[None], faces=torch.cat(faces)[None],
                      uvs=torch.cat(uvs)[None], texture=texture[None], unlit=True)
