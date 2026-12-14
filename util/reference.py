"""SIFT reference features from the central region between selected blades."""

import cv2
import numpy as np


def build_sift_reference_queries(frames, selected_boxes, *, strength_percentile=75,
                                 max_points=32):
    """Detect strong SIFT features in the central gap on the first query frame."""
    if len(selected_boxes) != 2 or {box["side"] for box in selected_boxes} != {"left", "right"}:
        raise ValueError("Reference region requires one selected left and right blade box.")
    if not 0 <= strength_percentile <= 100:
        raise ValueError("strength_percentile must be between 0 and 100.")
    if not isinstance(max_points, int) or max_points < 1:
        raise ValueError("max_points must be a positive integer.")

    height, width = frames.shape[1:3]
    left = next(box for box in selected_boxes if box["side"] == "left")
    right = next(box for box in selected_boxes if box["side"] == "right")
    gap_left = float(left["bbox_xyxy"][2])
    gap_right = float(right["bbox_xyxy"][0])
    gap_width = gap_right - gap_left
    if gap_width <= 0:
        raise ValueError("Selected blade boxes overlap; cannot form a reference region between them.")

    x1 = int(np.floor(gap_left + 0.05 * gap_width))
    x2 = int(np.ceil(gap_left + 0.95 * gap_width))
    y1 = int(np.floor(0.25 * height))
    y2 = int(np.floor(0.75 * height))
    x1, x2 = (int(value) for value in np.clip([x1, x2], 0, width))
    y1, y2 = (int(value) for value in np.clip([y1, y2], 0, height))
    if x2 - x1 < 2 or y2 - y1 < 2:
        raise ValueError("Computed SIFT reference region is smaller than 2 × 2 pixels.")

    first_selection = selected_boxes[0]
    query_frame = int(first_selection.get("query_frame", first_selection["source_frame"]))
    if not 0 <= query_frame < len(frames):
        raise ValueError("First selected blade query frame is outside the loaded video.")
    roi_xyxy = [x1, y1, x2, y2]
    crop = frames[query_frame, y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    keypoints, _ = cv2.SIFT_create().detectAndCompute(gray, None)
    if not keypoints:
        raise RuntimeError("SIFT found no features in the computed reference region.")

    responses = np.asarray([keypoint.response for keypoint in keypoints], dtype=np.float32)
    threshold = float(np.percentile(responses, strength_percentile))
    strong_ids = np.flatnonzero(responses >= threshold)
    strong_ids = strong_ids[np.argsort(responses[strong_ids])[::-1][:max_points]]
    points_xy = np.asarray([keypoints[index].pt for index in strong_ids], dtype=np.float32)
    points_xy += np.array([x1, y1], dtype=np.float32)
    responses = responses[strong_ids]
    query_array = np.column_stack((
        np.full(len(points_xy), query_frame, dtype=np.float32), points_xy
    ))
    return {"roi_xyxy": roi_xyxy, "query_frame": query_frame,
            "points_xy": points_xy, "responses": responses,
            "strength_percentile": strength_percentile,
            "max_points": max_points, "query_array": query_array}