"""Sobel/NMS and diagonal-seeded PCA."""

import cv2
import numpy as np


def sobel_nms(gray, ksize=3, blur_sigma=1.0, thresh_ratio=0.05, use_nms=True):
    """Return gradient magnitude and non-maximum-suppressed magnitude.

    With use_nms=False the thinning step is skipped: the second output is the
    gradient magnitude with the same threshold (thresh_ratio * max) applied, so
    every above-threshold pixel counts as an edge pixel.
    """
    gray = gray.astype(np.float32)
    if blur_sigma > 0:
        gray = cv2.GaussianBlur(gray, (0, 0), blur_sigma)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=ksize)
    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    if not use_nms:
        return magnitude, np.where(magnitude > thresh_ratio * magnitude.max(), magnitude, 0)
    bins = (((angle % 180 + 22.5) // 45).astype(np.int32)) % 4
    height, width = gray.shape
    padded = np.pad(magnitude, 1)
    keep = np.zeros_like(magnitude, dtype=bool)
    for bin_id, (dy, dx) in enumerate(((0, 1), (1, 1), (1, 0), (-1, 1))):
        before = padded[1+dy:1+dy+height, 1+dx:1+dx+width]
        after = padded[1-dy:1-dy+height, 1-dx:1-dx+width]
        keep |= (bins == bin_id) & (magnitude >= before) & (magnitude >= after) & (magnitude > thresh_ratio * magnitude.max())
    return magnitude, np.where(keep, magnitude, 0)


def diagonal_seeds(height, width):
    """Origin and direction of each ROI diagonal ("\\" and "/")."""
    return {
        "\\": (np.array([0., 0.]), np.array([width, height], dtype=float)),
        "/": (np.array([0., height]), np.array([width, -height], dtype=float)),
    }


def fit_diagonals(nms, tol=10.0, n_iter=2, diagonals=None):
    """Iteratively fit edge pixels near each ROI diagonal with PCA.

    diagonals optionally restricts the fit to some of the diagonals ("\\", "/");
    by default both are fitted.

    With n_iter=0 no fitting is done: each line is the geometric ROI diagonal
    itself (through the ROI centre) and the inliers are the edge pixels within
    tol of it, i.e. exactly what the first PCA iteration would start from.
    """
    if not isinstance(n_iter, (int, np.integer)) or n_iter < 0:
        raise ValueError("n_iter must be a non-negative integer.")
    height, width = nms.shape
    ys, xs = np.nonzero(nms)
    points = np.column_stack((xs, ys)).astype(np.float64)
    seeds = diagonal_seeds(height, width)
    if diagonals is not None:
        unknown = set(diagonals) - set(seeds)
        if unknown or not len(diagonals):
            raise ValueError(f"diagonals must be a non-empty subset of {list(seeds)}.")
        seeds = {name: seeds[name] for name in diagonals}
    fits = {}
    for name, (origin, direction) in seeds.items():
        if n_iter == 0:
            direction = direction / np.linalg.norm(direction)
            offset = points - origin
            distance = np.abs(offset[:, 0] * direction[1] - offset[:, 1] * direction[0])
            centre = origin + direction * (np.hypot(width, height) / 2)
            fits[name] = ((centre, direction), points[distance < tol])
            continue
        line = None
        inliers = points
        for _ in range(n_iter):
            direction = direction / np.linalg.norm(direction)
            offset = points - origin
            distance = np.abs(offset[:, 0] * direction[1] - offset[:, 1] * direction[0])
            inliers = points[distance < tol]
            if len(inliers) < 2:
                break
            centre = inliers.mean(axis=0)
            _, singular_values, vt = np.linalg.svd(inliers - centre, full_matrices=False)
            if singular_values[0] <= 1e-8:
                break
            line = (centre, vt[0])
            origin, direction = line
        fits[name] = (line, inliers)
    return fits


def choose_diagonal(fits, nms, image_shape, guard_tip_centres=None):
    """Choose the guard-tip diagonal, or the valid fit with strongest NMS response.

    With guard_tip_centres the choice depends only on the geometry, so fits may
    be None and the diagonal can be chosen before any fitting is done.
    """
    height, width = image_shape[:2]
    if guard_tip_centres is not None:
        errors = {}
        for name, (origin, direction) in diagonal_seeds(height, width).items():
            direction = direction / np.linalg.norm(direction)
            offsets = np.asarray(guard_tip_centres, dtype=float) - origin
            distances = np.abs(offsets[:, 0] * direction[1] - offsets[:, 1] * direction[0])
            errors[name] = float(distances.sum())
        return min(errors, key=errors.get)

    valid = [name for name, (line, inliers) in fits.items() if line is not None]
    if not valid:
        raise RuntimeError("No PCA fit has two usable edge pixels. Adjust PCA_SETTINGS or the selected ROI.")
    return max(valid, key=lambda name: float(
        nms[inliers[:, 1].astype(int), inliers[:, 0].astype(int)].sum()
    ) if (inliers := fits[name][1]).size else 0.0)


def sample_line(fits, image_shape, side, k=12, sample_length_fraction=0.9,
                tip_pct=98, diagonal=None):
    """Sample the selected PCA fit from its tip percentile toward the other end.

    Projection along the principal axis handles vertical blades without dividing
    by the x component. Intersect the span with the ROI before sampling so all
    queries remain inside the image. Samples lie on a fitted line, not edge pixels.
    """
    if (side not in ("left", "right") or not isinstance(k, int) or k < 2
            or not 0 < sample_length_fraction <= 1 or not 50 < tip_pct <= 100):
        raise ValueError("Require side left/right, integer k >= 2, 0 < sample_length_fraction <= 1 and 50 < tip_pct <= 100.")
    valid = [(name, line, inliers) for name, (line, inliers) in fits.items() if line is not None]
    if not valid:
        raise RuntimeError("No PCA fit has two usable edge pixels. Adjust PCA_SETTINGS or the selected ROI.")
    if diagonal is not None:
        selected = fits.get(diagonal)
        if selected is None or selected[0] is None:
            raise RuntimeError(f"The selected {diagonal} diagonal has no usable PCA fit.")
        name, (centre, direction), inliers = diagonal, *selected
    else:
        name, (centre, direction), inliers = max(valid, key=lambda fit: len(fit[2]))
    direction = direction.copy()
    if direction[0] < -1e-8 or (abs(direction[0]) <= 1e-8 and direction[1] < 0):
        direction *= -1
    height, width = image_shape[:2]
    if len(inliers):
        projection = (inliers - centre) @ direction
    else:  # no edge pixels near the line (PCA off): use the ROI span of the line
        extents = []
        for axis, bound in enumerate((width - 1, height - 1)):
            if abs(direction[axis]) > 1e-8:
                extents += [(0 - centre[axis]) / direction[axis],
                            (bound - centre[axis]) / direction[axis]]
        projection = np.array([min(extents), max(extents)]) if extents else np.zeros(1)
    low, high = float(projection.min()), float(projection.max())
    for axis, bound in enumerate((width - 1, height - 1)):
        if abs(direction[axis]) > 1e-8:
            limits = sorted(((0 - centre[axis]) / direction[axis],
                             (bound - centre[axis]) / direction[axis]))
            low, high = max(low, limits[0]), min(high, limits[1])
        elif not 0 <= centre[axis] <= bound:
            raise RuntimeError("PCA line lies outside the ROI.")
    if high - low <= 1e-6:
        raise RuntimeError("PCA fit has no usable span inside the ROI.")
    tip = float(np.percentile(projection, tip_pct if side == "left" else 100 - tip_pct))
    other = float(projection.min() if side == "left" else projection.max())
    far = tip + sample_length_fraction * (other - tip)
    samples = centre + np.linspace(far, tip, k)[:, None] * direction
    samples = np.clip(samples, [0, 0], [width - 1, height - 1])
    return samples.astype(np.float32), name


def blend_line_samples_with_nms(line_points, nms, *, max_distance=5.0,
                                nms_weight=0.5,
                                return_means=False):
    """Blend line samples toward nearby NMS means by nms_weight in [0, 1].

    With return_means=True also return the NMS mean of every sample (NaN where
    no edge pixel lies within max_distance).
    """
    if max_distance < 0 or not 0 <= nms_weight <= 1:
        raise ValueError("Require max_distance >= 0 and 0 <= nms_weight <= 1.")

    line_points = np.asarray(line_points, dtype=np.float32)
    ys, xs = np.nonzero(nms)
    edge_points = np.column_stack((xs, ys)).astype(np.float32)
    blended = line_points.copy()
    means = np.full_like(line_points, np.nan)
    for index, line_point in enumerate(line_points):
        if not len(edge_points):
            break
        nearby = edge_points[np.linalg.norm(edge_points - line_point, axis=1) <= max_distance]
        if len(nearby):
            edge_mean = nearby.mean(axis=0)
            means[index] = edge_mean
            blended[index] = (1 - nms_weight) * line_point + nms_weight * edge_mean
    return (blended, means) if return_means else blended


def blade_pca(rgb, selection, *, num_points=12, sample_length_fraction=0.9,
              tip_percentile=98, ksize=3, blur_sigma=1.0, tol=10.0,
              thresh_ratio=0.05, n_iter=2, nms_max_distance=5.0,
              nms_point_weight=0.5,
              use_nms=True, use_nms_averaging=True):
    """Extract a clipped ROI, fit both diagonals and return global query points.

    Ablation switches (all default to the full pipeline):
      use_nms: False replaces non-maximum suppression by the thresholded
          gradient magnitude (no edge thinning).
      n_iter=0 (existing argument) skips the PCA refinement; points are
          sampled along the raw ROI diagonal (chosen from guard/tip, else by
          edge response).
      use_nms_averaging: False keeps the line samples as final points instead
          of blending them toward nearby edge-pixel means.
    """
    height, width = rgb.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in selection["bbox_xyxy"])
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        raise ValueError(f"{selection['side']}: blade ROI must be at least 2 × 2 pixels.")
    crop = rgb[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    magnitude, nms = sobel_nms(gray, ksize, blur_sigma, thresh_ratio, use_nms)
    fit_nms = nms.copy()
    guard = selection.get("guard_bbox_xyxy")
    if selection["side"] == "left":
        fit_start = (guard[2] - x1) if guard is not None else 0.1 * (x2 - x1)
        fit_nms[:, :int(np.ceil(np.clip(fit_start, 0, x2 - x1)))] = 0
    else:
        fit_end = (guard[0] - x1) if guard is not None else 0.9 * (x2 - x1)
        fit_nms[:, int(np.floor(np.clip(fit_end, 0, x2 - x1))):] = 0
    guard_box, tip_box = guard, selection.get("tip_bbox_xyxy")
    guard_tip_centres = None
    if guard_box is not None and tip_box is not None:
        guard_tip_centres = [
            np.array([(box[0] + box[2]) / 2 - x1, (box[1] + box[3]) / 2 - y1])
            for box in (guard_box, tip_box)
        ]
    if guard_tip_centres is not None:
        # Guard and tip define the diagonal: fit only that one.
        diagonal = choose_diagonal(None, fit_nms, crop.shape, guard_tip_centres)
        fits = fit_diagonals(fit_nms, tol, n_iter, diagonals=[diagonal])
        diagonal_basis = "guard_tip"
    else:
        fits = fit_diagonals(fit_nms, tol, n_iter)
        diagonal = choose_diagonal(fits, fit_nms, crop.shape)
        diagonal_basis = "nms_response"
    try:
        line_points, diagonal = sample_line(
            fits, crop.shape, selection["side"], num_points, sample_length_fraction,
            tip_percentile, diagonal,
        )
        if use_nms_averaging:
            local_points, local_means = blend_line_samples_with_nms(
                line_points, fit_nms, max_distance=nms_max_distance,
                nms_weight=nms_point_weight,
                return_means=True,
            )
        else:
            local_points = line_points.copy()
            local_means = np.full_like(line_points, np.nan)
    except RuntimeError as error:
        raise RuntimeError(f"{selection['side']} at source frame {selection['source_frame']}: {error}") from error
    return {"crop_xyxy": [x1, y1, x2, y2], "gray": gray, "magnitude": magnitude,
            "nms": nms, "fits": fits, "diagonal": diagonal,
            "diagonal_basis": diagonal_basis,
            "fit_nms": fit_nms, "nms_max_distance": nms_max_distance,
            "nms_point_weight": nms_point_weight if use_nms_averaging else 0.0,
            "ablation": {"use_nms": use_nms, "n_iter": n_iter,
                         "use_nms_averaging": use_nms_averaging},
            "line_points_xy": line_points + np.array([x1, y1], dtype=np.float32),
            "nms_means_xy": local_means + np.array([x1, y1], dtype=np.float32),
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
