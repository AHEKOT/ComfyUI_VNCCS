"""Visibility of generated camera samples against the original capture depth."""

import numpy as np


def reference_depth_range(depth):
    import cv2

    finite = np.where(np.isfinite(depth) & (depth > 0), depth, 0).astype(np.float32)
    kernel = np.ones((3, 3), dtype=np.uint8)
    return cv2.erode(finite, kernel), cv2.dilate(finite, kernel)


def project_pixels(vertices, transform, shape, calibration):
    fx, fy, cx, cy = calibration[0, 0], calibration[1, 1], calibration[0, 2], calibration[1, 2]
    height, width = shape
    projected = vertices if transform is None else vertices @ transform[:3, :3].T + transform[:3, 3]
    indices = np.flatnonzero(projected[:, 2] > 1e-6)
    x, y, z = projected[indices].T
    u, v = fx * x / z + cx, fy * y / z + cy
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return indices[inside], v[inside].astype(np.intp), u[inside].astype(np.intp), z[inside]


def capture_visibility_conflicts(depth, holes, observed, depth_range, calibration, reference_calibration, to_reference):
    """Return donor pixels in known free space and the rear surface depth along their rays."""
    y, x = np.nonzero(holes & np.isfinite(depth) & (depth > 0))
    rays = np.column_stack(((x + .5 - calibration[0, 2]) / calibration[0, 0],
                            (y + .5 - calibration[1, 2]) / calibration[1, 1], np.ones(len(x))))
    ray_z = rays @ to_reference[2, :3]
    ids, v, u, z = project_pixels(rays * depth[y, x, None], to_reference, depth.shape, reference_calibration)
    near, far = (limit[v, u] for limit in depth_range)
    # Allow both the local depth variation and the typical alignment error of this particular view.
    measured, predicted = observed[::8, ::8], depth[::8, ::8]
    overlap = np.isfinite(measured) & (measured > 0) & np.isfinite(predicted) & (predicted > 0)
    uncertainty = np.median(np.abs(predicted[overlap] / measured[overlap] - 1)) if overlap.any() else 0.
    uncertainty = max(uncertainty, 2 / min(reference_calibration[0, 0], reference_calibration[1, 1]))
    margin = np.maximum(near * uncertainty, far - near)
    conflict = (z < near - margin) & (ray_z[ids] > 0)
    ids = ids[conflict]
    target = (near[conflict] - to_reference[2, 3]) / ray_z[ids]
    tolerance = margin[conflict] / ray_z[ids]
    return y[ids], x[ids], target, tolerance, uncertainty
