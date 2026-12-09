"""Sobel/NMS and diagonal-seeded PCA, adapted from Andris/tracking."""

import cv2
import numpy as np


def sobel_nms(gray, ksize=3, blur_sigma=1.0):
    """Return gradient magnitude and non-maximum-suppressed magnitude."""
    gray = gray.astype(np.float32)
    if blur_sigma > 0:
        gray = cv2.GaussianBlur(gray, (0, 0), blur_sigma)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=ksize)
    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    bins = (((angle % 180 + 22.5) // 45).astype(np.int32)) % 4
    height, width = gray.shape
    padded = np.pad(magnitude, 1)
    keep = np.zeros_like(magnitude, dtype=bool)
    for bin_id, (dy, dx) in enumerate(((0, 1), (1, 1), (1, 0), (-1, 1))):
        before = padded[1+dy:1+dy+height, 1+dx:1+dx+width]
        after = padded[1-dy:1-dy+height, 1-dx:1-dx+width]
        keep |= (bins == bin_id) & (magnitude >= before) & (magnitude >= after)
    return magnitude, np.where(keep, magnitude, 0)


def fit_diagonals(nms, tol=10.0, thresh_ratio=0.05):
    """Fit the first principal component of edge pixels near each ROI diagonal."""
    if tol <= 0 or not 0 <= thresh_ratio < 1:
        raise ValueError("Use tol > 0 and 0 <= thresh_ratio < 1.")
    height, width = nms.shape
    ys, xs = np.nonzero(nms > thresh_ratio * nms.max())
    points = np.column_stack((xs, ys)).astype(np.float64)
    seeds = {
        "\\": (np.array([0., 0.]), np.array([width, height], dtype=float)),
        "/": (np.array([0., height]), np.array([width, -height], dtype=float)),
    }
    fits = {}
    for name, (origin, direction) in seeds.items():
        direction /= np.linalg.norm(direction)
        offset = points - origin
        distance = np.abs(offset[:, 0] * direction[1] - offset[:, 1] * direction[0])
        inliers = points[distance < tol]
        line = None
        if len(inliers) >= 2:
            centre = inliers.mean(axis=0)
            _, singular_values, vt = np.linalg.svd(inliers - centre, full_matrices=False)
            if singular_values[0] > 1e-8:
                line = (centre, vt[0])
        fits[name] = (line, inliers)
    return fits


def sample_line(fits, image_shape, k=12, frac=0.9):
    """Sample the strongest PCA fit, retaining the rightmost frac of its span.

    Projection along the principal axis handles vertical blades without dividing
    by the x component. Intersect the span with the ROI before sampling so all
    queries remain inside the image. Samples lie on a fitted line, not edge pixels.
    """
    if not isinstance(k, int) or k < 2 or not 0 < frac <= 1:
        raise ValueError("Require integer k >= 2 and 0 < frac <= 1.")
    valid = [(name, line, inliers) for name, (line, inliers) in fits.items() if line is not None]
    if not valid:
        raise RuntimeError("No PCA fit has two usable edge pixels. Adjust PCA_SETTINGS or the selected ROI.")
    name, (centre, direction), inliers = max(valid, key=lambda fit: len(fit[2]))
    direction = direction.copy()
    if direction[0] < -1e-8 or (abs(direction[0]) <= 1e-8 and direction[1] < 0):
        direction *= -1
    projection = (inliers - centre) @ direction
    low, high = float(projection.min()), float(projection.max())
    height, width = image_shape[:2]
    for axis, bound in enumerate((width - 1, height - 1)):
        if abs(direction[axis]) > 1e-8:
            limits = sorted(((0 - centre[axis]) / direction[axis],
                             (bound - centre[axis]) / direction[axis]))
            low, high = max(low, limits[0]), min(high, limits[1])
        elif not 0 <= centre[axis] <= bound:
            raise RuntimeError("PCA line lies outside the ROI.")
    if high - low <= 1e-6:
        raise RuntimeError("PCA fit has no usable span inside the ROI.")
    low = high - frac * (high - low)
    samples = centre + np.linspace(low, high, k)[:, None] * direction
    samples = np.clip(samples, [0, 0], [width - 1, height - 1])
    return samples.astype(np.float32), name


def blade_pca(rgb, selection, *, num_points=12, sample_fraction=0.9,
              ksize=3, blur_sigma=1.0, tol=10.0, thresh_ratio=0.05):
    """Extract a clipped ROI, fit both diagonals and return global query points."""
    height, width = rgb.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in selection["bbox_xyxy"])
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        raise ValueError(f"{selection['side']}: blade ROI must be at least 2 × 2 pixels.")
    crop = rgb[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    magnitude, nms = sobel_nms(gray, ksize, blur_sigma)
    fits = fit_diagonals(nms, tol, thresh_ratio)
    try:
        local_points, diagonal = sample_line(fits, crop.shape, num_points, sample_fraction)
    except RuntimeError as error:
        raise RuntimeError(f"{selection['side']} at source frame {selection['source_frame']}: {error}") from error
    return {"crop_xyxy": [x1, y1, x2, y2], "gray": gray, "magnitude": magnitude,
            "nms": nms, "fits": fits, "diagonal": diagonal,
            "points_xy": local_points + np.array([x1, y1], dtype=np.float32)}


def build_queries(selected_boxes, pca_results):
    """Build [source frame, x, y] queries and preserve left/right group order."""
    groups, counts = [], []
    for selection in selected_boxes:
        xy = pca_results[selection["side"]]["points_xy"]
        groups.append(np.column_stack((np.full(len(xy), selection["query_frame"]), xy)))
        counts.append(len(xy))
    return (np.concatenate(groups).astype(np.float32),
            np.repeat(np.arange(len(groups)), counts), counts)
