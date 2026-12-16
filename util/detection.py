"""Blade detection and per-side blade selection."""

import numpy as np

BLADE, GUARD, TIP = "fencing-blade", "blade-guard", "blade-tip"
SIDES = ("left", "right")


def center_inside(inner, outer):
    """Whether the centre of an inner box is inside an outer box."""
    cx, cy = (inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def results_to_detections(result, source_frame, image_shape, min_confidence=0.25):
    """Convert one Ultralytics result to JSON-safe records in image coordinates."""
    height, width = image_shape[:2]
    detections = []
    if result.boxes is None:
        return detections
    boxes = result.boxes.xyxy.detach().cpu().numpy()
    scores = result.boxes.conf.detach().cpu().numpy()
    classes = result.boxes.cls.detach().cpu().numpy()
    for index, (box, score, class_id) in enumerate(zip(boxes, scores, classes)):
        if not np.isfinite(score) or score < min_confidence or not np.isfinite(box).all():
            continue
        box = box.copy()
        box[[0, 2]] = np.clip(box[[0, 2]], 0, width - 1)
        box[[1, 3]] = np.clip(box[[1, 3]], 0, height - 1)
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        detections.append({
            "source_frame": int(source_frame), "query_frame": int(source_frame),
            "detection_index": index, "confidence": float(score),
            "class_id": int(class_id), "class_name": result.names[int(class_id)],
            "bbox_xyxy": box.tolist(),
            "side": "left" if (box[0] + box[2]) / 2 < width / 2 else "right",
        })
    return detections


def find_guard_and_tip(blade, detections):
    """Return the highest-confidence guard and tip contained in this blade."""
    contained = [
        item for item in detections
        if item["source_frame"] == blade["source_frame"]
        and center_inside(item["bbox_xyxy"], blade["bbox_xyxy"])
    ]
    best = lambda class_name: max(
        (item for item in contained if item["class_name"] == class_name),
        key=lambda item: item["confidence"], default=None,
    )
    return best(GUARD), best(TIP)


def has_guard_and_tip(blade, detections):
    """Whether this blade contains both a guard and a tip in this frame."""
    guard, tip = find_guard_and_tip(blade, detections)
    return guard is not None and tip is not None


def select_blades(candidates):
    """Prefer completeness, then confidence, independently for each image half.

    Exact ties keep the earliest source frame, then the earliest detection.
    Incomplete blades are a fallback only when a side has no complete candidate.
    """
    selected = {}
    for side in SIDES:
        options = [c for c in candidates if c["side"] == side]
        if options:
            selected[side] = min(options, key=lambda c: (
                not c["complete"], -c["confidence"], c["source_frame"], c["detection_index"]
            ))
    return selected


def detect_blade_candidates(detector, source_frame, rgb, *, min_confidence=0.25,
                            image_size=1280, device="cpu"):
    """Shared single-frame YOLO/part association used by search and evaluation."""
    result = detector.predict(
        source=rgb[..., ::-1].copy(), conf=min_confidence,
        imgsz=image_size, device=device, verbose=False,
    )[0]
    detections = results_to_detections(result, source_frame, rgb.shape, min_confidence)
    blades = [d for d in detections if d["class_name"] == BLADE]
    for blade in blades:
        guard, tip = find_guard_and_tip(blade, detections)
        blade["guard_bbox_xyxy"] = guard["bbox_xyxy"] if guard is not None else None
        blade["tip_bbox_xyxy"] = tip["bbox_xyxy"] if tip is not None else None
        blade["complete"] = guard is not None and tip is not None
    return blades


def search_blades(detector, indexed_rgb_frames, *, max_frames=30, stop_confidence=0.8,
                  min_confidence=0.25, image_size=1280, device="cpu"):
    """Search at most max_frames, stopping when both preferred blades exceed 80%.

    Input is an iterable of (absolute source index, RGB frame). All classes are
    inferred so guard/tip evidence is available. Query frames may differ. The
    caller owns the iterable and must close video readers on early termination.
    """
    if not isinstance(max_frames, int) or max_frames < 1:
        raise ValueError("max_frames must be a positive integer.")
    if not 0 <= min_confidence <= stop_confidence < 1:
        raise ValueError("Require 0 <= min_confidence <= stop_confidence < 1.")
    names = detector.names.values() if isinstance(detector.names, dict) else detector.names
    if BLADE not in names:
        raise ValueError(f"YOLO weights do not contain the {BLADE!r} class.")
    candidates, history = [], []
    selected = {}
    iterator = iter(indexed_rgb_frames)
    stop_reason = "frame_limit"
    for _ in range(max_frames):
        item = next(iterator, None)
        if item is None:
            stop_reason = "end_of_video"
            break
        source_frame, rgb = item
        blades = detect_blade_candidates(
            detector, source_frame, rgb, min_confidence=min_confidence,
            image_size=image_size, device=device)
        candidates.extend(blades)
        selected = select_blades(candidates)
        history.append({
            "source_frame": int(source_frame), "blade_count": len(blades),
            "best": {side: {key: c[key] for key in ("confidence", "complete", "source_frame")}
                     for side, c in selected.items()},
        })
        # Compare at the detector's float32 precision: float32(0.8), when converted
        # to a Python float, is slightly above 0.8 but is still exactly the threshold.
        if len(selected) == 2 and all(
            np.float32(c["confidence"]) > np.float32(stop_confidence) for c in selected.values()
        ):
            stop_reason = "confidence"
            break
    missing = [side for side in SIDES if side not in selected]
    if missing:
        raise RuntimeError(
            f"After {len(history)} frames, no {'/'.join(missing)} blade was detected "
            f"at confidence >= {min_confidence:g}. Adjust the video, START_FRAME or "
            "YOLO_MIN_CONF. Left/right are determined by the image midpoint."
        )
    return {"selected_boxes": [dict(selected[side]) for side in SIDES],
            "candidates": candidates, "history": history, "stop_reason": stop_reason}
