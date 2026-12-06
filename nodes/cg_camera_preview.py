"""Preview a fifth capture from a bounded CPU sample of the existing MoGe surface."""

import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .cg_moge_multiview import _project_pixels


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def _direction_support(dot):
    # Independent observations accumulate up to a 15-degree triangulation angle.
    return np.clip((1 - dot) / (1 - math.cos(math.radians(15))), 0, 1)


def _hole_targets(mask, observed, k, rotation, center):
    """Bound missing pixels by the nearest measured surface on either side of the gap."""
    h, w = mask.shape
    measured = (mask < .25) & np.isfinite(observed) & (observed > 0)
    ys, xs = np.indices((h, w))
    left = np.maximum.accumulate(np.where(measured, xs, -w), axis=1)
    right = np.minimum.accumulate(np.where(measured, xs, 2 * w)[:, ::-1], axis=1)[:, ::-1]
    top = np.maximum.accumulate(np.where(measured, ys, -h), axis=0)
    bottom = np.minimum.accumulate(np.where(measured, ys, 2 * h)[::-1], axis=0)[::-1]
    across = (left >= 0) & (right < w) & (right - left <= w * .30)
    down = (top >= 0) & (bottom < h) & (bottom - top <= h * .30)
    y, x = np.where((mask >= .25) & (across | down))
    # Use the shorter supported span at a concavity. Empty exterior has no opposing samples.
    use_x = across[y, x] & (~down[y, x] | (right[y, x] - left[y, x] <= bottom[y, x] - top[y, x]))
    first = np.where(use_x, observed[y, left[y, x].clip(0, w - 1)], observed[top[y, x].clip(0, h - 1), x])
    last = np.where(use_x, observed[y, right[y, x].clip(0, w - 1)], observed[bottom[y, x].clip(0, h - 1), x])
    rays = np.column_stack(((x + .5 - k[0, 2]) / k[0, 0], (y + .5 - k[1, 2]) / k[1, 1], np.ones(len(x))))
    rays = (rays @ rotation).astype(np.float32)
    # Probe two plausible depths. The true surface of a hole is unknown.
    near, far = np.minimum(first, last), np.maximum(first, last)
    targets = []
    for z in ((near + far) * .5, far):
        points = (center + rays * z[:, None]).astype(np.float32)
        observed_ray = _unit(center - points)
        opening = _unit(observed_ray - _unit(-points))
        targets.append((points, observed_ray, opening, mask[y, x]))
    return targets


_CANDIDATE_BUDGET_SECONDS = 1.0


def _search(image, depth, k, poses, holes, check_cancel):
    deadline = time.monotonic() + _CANDIDATE_BUDGET_SECONDS
    height, width = depth.shape
    # Two source samples per probe pixel on each axis, independent of input resolution.
    scale = min(1., 112 / max(height, width))
    h, w = max(1, round(height * scale)), max(1, round(width * scale))
    sy = np.minimum(((np.arange(2 * h) + .5) * height / (2 * h)).astype(int), height - 1)
    sx = np.minimum(((np.arange(2 * w) + .5) * width / (2 * w)).astype(int), width - 1)
    z = np.asarray(depth)[np.ix_(sy, sx)].astype(np.float32)
    rgb = np.asarray(image)[np.ix_(sy, sx)]
    if np.issubdtype(rgb.dtype, np.floating):
        rgb = (rgb * 255).round().clip(0, 255).astype(np.uint8)
    reference = Image.fromarray(rgb)
    valid = np.isfinite(z) & (z > 0)
    if valid.sum() < 64 or min(h, w) < 4:
        return reference, [], 0, "insufficient_geometry"
    unit = float(np.quantile(z[valid], .25))
    z = np.where(valid, z / unit, 0)
    xyz = np.stack((z * ((sx + .5 - k[0, 2]) / k[0, 0]), z * ((sy[:, None] + .5 - k[1, 2]) / k[1, 1]), z), axis=-1).astype(np.float32)
    dy, dx = np.gradient(xyz, axis=(0, 1))
    normals = _unit(np.cross(dy, dx))
    # Silhouette samples may occlude other surfaces, but cannot establish their incidence angle.
    normals[(np.maximum(abs(dx[..., 2]), abs(dy[..., 2])) > .05 * z) | ~valid] = 0
    points, normals, colors = xyz[valid], normals[valid], rgb[valid]
    camera_k = k * np.array([[w / width], [h / height], [1.]])

    def project(center, rotation, hole_mask=None):
        delta = points - center
        view = np.einsum("ij,kj->ik", delta, rotation)
        ids, y, x, distance = _project_pixels(view, None, (h, w), camera_k)
        cell = y * w + x
        nearest = np.full(h * w, np.inf, distance.dtype)
        np.minimum.at(nearest, cell, distance)
        visible = distance <= nearest[cell] * 1.02
        if hole_mask is not None:
            # Look up the actual capture mask at the projected source sample.
            xy = view[ids, :2] / distance[:, None] * [k[0, 0], k[1, 1]] + k[:2, 2]
            ij = np.clip(xy.astype(int), [0, 0], [width - 1, height - 1])
            visible &= ~hole_mask[ij[:, 1], ij[:, 0]]
        ray = _unit(-delta)
        q = np.zeros(len(points), np.float32)
        # Foreshortening and distance reduce useful detail on a surface.
        q[ids[visible]] = (np.einsum("ij,ij->i", normals, ray).clip(0, 1)
                           / np.maximum(1., np.einsum("ij,ij->i", delta, delta)))[ids[visible]]
        front = distance == nearest[cell]
        owner = np.full(h * w, -1, np.int32)
        owner[cell[front]] = ids[front]
        return ray, q, owner.reshape(h, w)

    defects = []
    prior = []
    best = np.zeros(len(points), np.float32)
    pair = np.zeros_like(best)
    for index, pose in enumerate(poses):
        check_cancel()
        rot = pose[:3, :3]
        center = -rot.T @ pose[:3, 3] / unit
        mask = holes.get(index)
        ray, q, owner = project(center, rot, mask)
        if mask is not None:
            fraction = mask[np.ix_(sy, sx)].reshape(h, 2, w, 2).mean(axis=(1, 3))
            occupied = owner >= 0
            observed = np.zeros((h, w), np.float32)
            observed[occupied] = (points[owner[occupied]] - center) @ rot[2]
            defects.extend(_hole_targets(fraction, observed, camera_k, rot, center))
        for old_ray, old_q in prior:
            cosine = np.einsum("ij,ij->i", old_ray, ray)
            pair = np.maximum(pair, np.minimum(q, old_q) * _direction_support(cosine))
        prior.append((ray, q))
        best = np.maximum(best, q)

    # Aim toward source surfaces that could benefit from a second observation.
    weights = np.maximum(best - pair, 0)
    target = np.median(points, axis=0)
    if weights.sum() > 0:
        target = .5 * (target + np.average(points, axis=0, weights=weights))
    if defects:
        mass = sum(weight.sum() for _, _, _, weight in defects)
        if mass:
            gap_center = sum(weight @ samples for samples, _, _, weight in defects) / mass
            target = .5 * (target + gap_center)
    candidates = []
    count = 0
    offsets = [(.20, .04), (.32, .12), (.44, .20), (.65, .16)]
    if any(weight.size for _, _, _, weight in defects):
        # Orbit at the estimated scene depth to expose surfaces beyond the base cameras
        # without advancing through the subject or merely turning in place.
        for tilt in (40, 55):
            theta = math.radians(tilt)
            offsets.append((target[2] * math.sin(theta), target[2] * (1 - math.cos(theta))))
    for azimuth in range(0, 360, 30):
        angle = math.radians(azimuth)
        for radius, advance in offsets:
            check_cancel()
            if time.monotonic() >= deadline:
                return reference, [], count, "time_budget"
            count += 1
            center = np.array([radius * math.cos(angle), radius * math.sin(angle), advance], np.float32)
            nearby = points[points[:, 2] < advance + .08]
            along = ((nearby @ center) / (center @ center)).clip(0, 1)
            if np.any(np.linalg.norm(nearby - along[:, None] * center, axis=1) < .08):
                continue
            forward = _unit(target - center)
            if forward[2] <= 0:
                continue
            right = _unit(np.cross([0., 1., 0.], forward))
            rotation = np.stack((right, np.cross(forward, right), forward)).astype(np.float32)
            ray, q, owner = project(center, rotation)
            occupied = owner >= 0
            overlap = float(occupied.mean())
            if overlap < .55 or any(tile.mean() < .25 for row in np.array_split(occupied, 2)
                                    for tile in np.array_split(row, 2, axis=1)):
                continue
            support = np.zeros_like(q)
            closest = np.full_like(q, -1)
            for old_ray, old_q in prior:
                cosine = np.einsum("ij,ij->i", ray, old_ray)
                support = np.maximum(support, np.minimum(q, old_q) * _direction_support(cosine))
                closest = np.maximum(closest, np.where(old_q > 0, cosine, -1))
            ids = owner[occupied]
            shared = ids[(q[ids] > 0) & (best[ids] > 0)]
            if len(shared) < .35 * h * w:
                continue
            novelty = float(np.degrees(np.arccos(np.clip(np.median(closest[shared]), -1, 1))))
            gain = np.maximum(q - best, support - pair).clip(0, 1)
            # Ignore tiny changes from coarse visibility and normal estimates.
            useful = gain[ids] >= .08
            score = float(gain[ids][useful].sum() / (h * w))
            if novelty < 4:
                continue
            # Project evidenced gaps into the candidate. A known foreground surface
            # blocks the target ray. Empty pixels beyond the scene earn nothing.
            supported_gaps = np.zeros(h * w, np.float32)
            candidate_z = np.full(h * w, np.inf, np.float32)
            candidate_z[occupied.ravel()] = (points[ids] - center) @ rotation[2]
            for samples, observed_ray, opening, weight in defects:
                view = (samples - center) @ rotation.T
                keep, y, x, z_view = _project_pixels(view, None, (h, w), camera_k)
                cell = y * w + x
                # Reward parallax beyond the capture that already exposed this gap.
                shift = _unit(center - samples[keep]) - observed_ray[keep]
                parallax = np.einsum("ij,ij->i", opening[keep], shift)
                visible = (z_view <= candidate_z[cell] * 1.02) & (parallax > 0)
                evidence = weight[keep[visible]] * np.clip(parallax[visible] / .25, 0., 1.)
                np.maximum.at(supported_gaps, cell[visible], evidence)
            gap_fraction = float(supported_gaps.sum() / (h * w))
            if score < .015 and gap_fraction < .005:
                continue
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = rotation, -(rotation @ center) * unit
            preview = np.full((h, w, 3), (35, 39, 44), np.uint8)
            preview[occupied] = colors[ids]
            highlighted = np.zeros((h, w), bool)
            highlighted[occupied] = useful
            preview[highlighted] = .5 * preview[highlighted] + [18, 119, 99]
            preview[supported_gaps.reshape(h, w) > 0] = [247, 146, 55]
            info = dict(azimuth=azimuth, defect_fraction=gap_fraction, gain=score, overlap=overlap, nearest_angle_deg=novelty,
                        useful_fraction=float(useful.sum() / (h * w)), capture_world_to_camera=pose.tolist())
            candidates.append((info, Image.fromarray(preview)))
    return reference, candidates, count, "selected" if candidates else "insufficient_gain"


def write_camera_preview(directory, image, depth, calibration, poses, holes, check_cancel):
    """Write a review sheet and the winning pose in the original capture coordinate system."""
    reference, candidates, count, status = _search(image, depth, np.asarray(calibration), np.asarray(poses), holes, check_cancel)
    shortlist = []
    while candidates and len(shortlist) < 3:
        peak_gap = max(info["defect_fraction"] for info, _ in candidates)
        if peak_gap >= .005:
            # Differences below one probe pixel cannot resolve a better defect view.
            tolerance = 4 / (reference.width * reference.height)
            pool = [c for c in candidates if c[0]["defect_fraction"] >= peak_gap - tolerance]
        else:
            peak = max(info["gain"] for info, _ in candidates)
            pool = [c for c in candidates if c[0]["gain"] >= .95 * peak]
        winner = max(pool, key=lambda c: c[0]["nearest_angle_deg"])
        shortlist.append(winner)
        candidates = [c for c in candidates if c[0]["azimuth"] != winner[0]["azimuth"]]
    directions = ("Right", "Lower right", "Lower right", "Below", "Lower left", "Lower left",
                  "Left", "Upper left", "Upper left", "Above", "Upper right", "Upper right")
    tiles = [("Original", reference, "")] + [
        (f"{i}. Camera: {directions[info['azimuth'] // 30]} ({info['azimuth']} deg)", im,
         f"Target gaps {info['defect_fraction']:.1%}   Overlap {info['overlap']:.0%}   Angle {info['nearest_angle_deg']:.0f} deg")
        for i, (info, im) in enumerate(shortlist, 1)]
    tw = 330
    th = max(1, min(280, round(tw * reference.height / reference.width)))
    sheet = Image.new("RGB", (2 * (tw + 12) + 12, 52 + 2 * (th + 48)), "#191c20")
    draw = ImageDraw.Draw(sheet)
    title = {"selected": "Fifth camera: best candidates", "time_budget": "Keep four views: search time limit",
             "insufficient_gain": "Keep four views: no qualifying candidate",
             "insufficient_geometry": "Keep four views: insufficient capture geometry"}[status]
    draw.text((12, 7), title, fill="white")
    draw.text((12, 24), "Orange: projected capture gaps. Teal: improved views of known surfaces.", fill="#afbbbf")
    for i, (label, im, caption) in enumerate(tiles):
        x, y = 12 + (i % 2) * (tw + 12), 52 + (i // 2) * (th + 48)
        draw.text((x, y), label, fill="white")
        scale = min(tw / im.width, th / im.height)
        im = im.resize((max(1, round(scale * im.width)), max(1, round(scale * im.height))), Image.Resampling.NEAREST)
        sheet.paste(im, (x, y + 16))
        draw.text((x, y + 18 + th), caption, fill="#d4dfe1")
    report = {"status": status, "candidates_checked": count, "selected": shortlist[0][0] if shortlist else None,
              "intrinsics": np.asarray(calibration).tolist(), "size": [depth.shape[1], depth.shape[0]]}
    directory = Path(directory)
    directory.mkdir(exist_ok=True)
    sheet.save(directory / "camera-candidates.jpg", quality=91)
    (directory / "camera-candidates.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    return report
