"""Video IO, memory-conscious CoTracker inputs and reproducible exports."""

from contextlib import closing
import json
from pathlib import Path

import cv2
import numpy as np

from .detection import search_blades
from .overlay import LINE_THICKNESS, POINT_INNER_RADIUS, POINT_OUTER_RADIUS
from .traces import visible_trace_segments


def iter_video(path, start_frame=0, max_width=None):
    """Yield absolute source indices and RGB frames; caller must close the iterator."""
    if start_frame < 0 or int(start_frame) != start_frame:
        raise ValueError("start_frame must be a nonnegative integer.")
    if max_width is not None and (max_width < 32 or int(max_width) != max_width):
        raise ValueError("max_width must be None or an integer >= 32.")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {path}")
        # Decode skipped frames as well, preserving exact frame indices across codecs.
        index = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if index >= start_frame:
                height, width = bgr.shape[:2]
                if max_width is not None and width > max_width:
                    bgr = cv2.resize(bgr, (max_width, round(height * max_width / width)),
                                     interpolation=cv2.INTER_AREA)
                yield index, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            index += 1
    finally:
        cap.release()


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if not np.isfinite(fps) or fps <= 0 or min(size) < 2:
            raise RuntimeError(f"Invalid FPS or dimensions for {path}.")
        return fps, size
    finally:
        cap.release()


def search_video(detector, path, *, start_frame=0, max_width=None, **search_settings):
    """Close the video reader even when confidence ends the search early."""
    with closing(iter_video(path, start_frame, max_width)) as indexed_frames:
        return search_blades(detector, indexed_frames, **search_settings)


def load_video(path, max_width=None, max_frames=None):
    """Load all source frames, or the first max_frames, at the original FPS."""
    if max_frames is not None and (
        not isinstance(max_frames, (int, np.integer)) or isinstance(max_frames, bool) or max_frames < 2
    ):
        raise ValueError("max_frames must be None or an integer >= 2.")
    fps, original_size = video_info(path)
    with closing(iter_video(path, max_width=max_width)) as indexed_frames:
        if max_frames is not None:
            frames = []
            for _, rgb in indexed_frames:
                frames.append(rgb)
                if len(frames) >= max_frames:
                    break
        else:
            frames = [rgb for _, rgb in indexed_frames]
    if len(frames) < 2:
        raise RuntimeError("CoTracker needs at least two readable video frames.")
    return np.stack(frames), fps, original_size


def load_tracker(cotracker_dir, checkpoint, device):
    """Use local CoTracker3 code and a local checkpoint or the Hub weight cache."""
    import torch
    from cotracker.predictor import CoTrackerPredictor

    if Path(checkpoint).is_file():
        tracker = CoTrackerPredictor(checkpoint=str(checkpoint), offline=True, v2=False, window_len=60)
    else:
        tracker = torch.hub.load(str(cotracker_dir), "cotracker3_offline", source="local")
    return tracker.to(device).eval()


def make_tracker_video(rgb_frames, interp_shape, batch_size=8):
    """Resize on CPU in batches before transferring the compact video to the device."""
    import torch
    import torch.nn.functional as F

    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    total = len(rgb_frames)
    target_h, target_w = map(int, interp_shape)
    prepared = torch.empty((1, total, 3, target_h, target_w), dtype=torch.float32)
    for start in range(0, total, batch_size):
        stop = min(start + batch_size, total)
        batch = torch.from_numpy(rgb_frames[start:stop]).permute(0, 3, 1, 2).float()
        prepared[0, start:stop] = F.interpolate(
            batch, size=(target_h, target_w), mode="bilinear", align_corners=True
        )
    return prepared


def track_video(tracker, frames, query_array, device, batch_size=8):
    """Track mixed query times forwards/backwards and return loaded-image pixels."""
    import torch

    total, height, width, _ = frames.shape
    queries_np = np.asarray(query_array, dtype=np.float32)
    if queries_np.ndim != 2 or queries_np.shape[1] != 3 or len(queries_np) == 0:
        raise ValueError("Queries must have shape (N, 3), N > 0.")
    times, xy = queries_np[:, 0], queries_np[:, 1:]
    if (not np.isfinite(queries_np).all() or np.any(times != np.floor(times))
            or np.any(times < 0) or np.any(times >= total)
            or np.any(xy < 0) or np.any(xy > [width - 1, height - 1])):
        raise ValueError("Query frames and coordinates must lie inside the loaded video.")
    model_h, model_w = map(int, tracker.interp_shape)
    if min(height, width, model_h, model_w) <= 1:
        raise ValueError("Video and model dimensions must be larger than one pixel.")
    scale_xy = np.array([(model_w - 1) / (width - 1), (model_h - 1) / (height - 1)], dtype=np.float32)
    model_queries = queries_np.copy()
    model_queries[:, 1:] *= scale_xy
    backward = bool(np.any(times > 0))
    print(f"Tracking {total} frames at {model_w} × {model_h}; "
          f"query frames {np.unique(times).astype(int).tolist()}; backward={backward}.", flush=True)
    video = make_tracker_video(frames, tracker.interp_shape, batch_size).to(device)
    queries = torch.from_numpy(model_queries)[None].to(device)
    with torch.inference_mode():
        predicted, visibility = tracker(video, queries=queries, backward_tracking=backward)
    tracks = predicted[0].detach().cpu().numpy() / scale_xy
    visible = visibility[0].detach().cpu().numpy().astype(bool)
    if visible.ndim == 3:
        visible = visible[..., 0]
    if tracks.shape != (total, len(queries_np), 2) or visible.shape != (total, len(queries_np)):
        raise RuntimeError("CoTracker returned unexpected track/visibility shapes.")
    del video, queries, predicted, visibility
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return tracks, visible


def export_video(path, frames, tracks_xy, visible, point_colors, fps, source_indices,
                 point_group_ids=None, blade_group_count=2, tip_query_frames=None,
                 trace_tracks_xy=None, reference_mean_xy=None,
                 trace_requires_visibility=True, draw_inferred=False):
    """Export blade samples and persistent last-point traces with frame labels.

    draw_inferred: also draw invisible (inferred) points as hollow rings and
    connect them in the blade polylines. Combine with
    trace_requires_visibility=False for a gap-free tip trace.
    """
    import imageio.v2 as imageio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames.shape[1:3]
    colors = (point_colors[:, :3] * 255).astype(np.uint8)
    trace_tracks_xy = tracks_xy if trace_tracks_xy is None else trace_tracks_xy
    if point_group_ids is None:
        tip_point_ids = []
    else:
        point_group_ids = np.asarray(point_group_ids)
        tip_point_ids = [np.flatnonzero(point_group_ids == group_id)[-1]
                         for group_id in range(blade_group_count)
                         if np.any(point_group_ids == group_id)]
    if tip_query_frames is None:
        tip_query_frames = [0] * len(tip_point_ids)
    if len(tip_query_frames) != len(tip_point_ids):
        raise ValueError("tip_query_frames must match the number of blade groups.")
    with imageio.get_writer(str(path), fps=fps, codec="libx264",
                           pixelformat="yuv420p", macro_block_size=1) as writer:
        for t, frame in enumerate(frames):
            annotated = frame.copy()
            for tip_id, query_frame in zip(tip_point_ids, tip_query_frames):
                for first, second in visible_trace_segments(
                    trace_tracks_xy, visible, tip_id, t, query_frame,
                    reference_mean_xy, require_visible=trace_requires_visibility):
                    if (np.all(first >= 0) and np.all(first <= [width - 1, height - 1])
                            and np.all(second >= 0) and np.all(second <= [width - 1, height - 1])):
                        start = tuple(int(round(value)) for value in first)
                        end = tuple(int(round(value)) for value in second)
                        cv2.line(annotated, start, end,
                                 tuple(int(c) for c in colors[tip_id]), LINE_THICKNESS, cv2.LINE_AA)
            if point_group_ids is not None:
                for group_id in range(blade_group_count):
                    group_points = np.flatnonzero(np.asarray(point_group_ids) == group_id)
                    for first_id, second_id in zip(group_points[:-1], group_points[1:]):
                        first = tracks_xy[t, first_id]
                        second = tracks_xy[t, second_id]
                        if ((draw_inferred or (visible[t, first_id] and visible[t, second_id]))
                                and np.isfinite(first).all() and np.isfinite(second).all()
                                and np.all(first >= 0) and np.all(first <= [width - 1, height - 1])
                                and np.all(second >= 0) and np.all(second <= [width - 1, height - 1])):
                            start = tuple(int(round(value)) for value in first)
                            end = tuple(int(round(value)) for value in second)
                            cv2.line(annotated, start, end,
                                     tuple(int(c) for c in colors[first_id]), LINE_THICKNESS, cv2.LINE_AA)
            for i, (x, y) in enumerate(tracks_xy[t]):
                if not (np.isfinite([x, y]).all() and 0 <= x < width and 0 <= y < height):
                    continue
                centre = (int(round(x)), int(round(y)))
                if visible[t, i]:
                    cv2.circle(annotated, centre, POINT_OUTER_RADIUS, (0, 0, 0), -1)
                    cv2.circle(annotated, centre, POINT_INNER_RADIUS,
                               tuple(int(c) for c in colors[i]), -1)
                elif draw_inferred:  # inferred position: hollow ring
                    cv2.circle(annotated, centre, POINT_OUTER_RADIUS,
                               tuple(int(c) for c in colors[i]), 1, cv2.LINE_AA)
            cv2.putText(annotated, f"Source frame {source_indices[t]}", (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            annotated = cv2.copyMakeBorder(annotated, 0, height % 2, 0, width % 2,
                                           cv2.BORDER_CONSTANT, value=(0, 0, 0))
            writer.append_data(annotated)
    return path


def save_results(output_dir, *, query_array, selected_boxes, point_group_ids, tracks_xy,
                 visible, source_indices, frames_shape, original_size, pca_results, metadata,
                 group_names=("left", "right"), trace_tracks_xy=None,
                 reference_mean_xy=None, inferred_tracks_xy=None):
    """Save trajectories, query times, PCA evidence and JSON experiment settings."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    height, width = frames_shape[1:3]
    scale = np.array([original_size[0] / width, original_size[1] / height])
    evidence = {}
    for selection in selected_boxes:
        side = selection["side"]
        result = pca_results[side]
        line, inliers = result["fits"][result["diagonal"]]
        evidence.update({f"nms_{side}": result["nms"], f"pca_inliers_{side}": inliers,
                         f"pca_line_{side}": np.array(line)})
    trace_data = {}
    if trace_tracks_xy is not None:
        trace_data["trace_tracks_xy"] = trace_tracks_xy
        trace_data["trace_tracks_original_xy"] = trace_tracks_xy * scale
    if reference_mean_xy is not None:
        trace_data["reference_mean_xy"] = reference_mean_xy
        trace_data["reference_mean_original_xy"] = (reference_mean_xy + 0.5) * scale - 0.5
    if inferred_tracks_xy is not None:
        trace_data["tracks_inferred_xy"] = inferred_tracks_xy
        trace_data["tracks_inferred_original_xy"] = (inferred_tracks_xy + 0.5) * scale - 0.5
    np.savez_compressed(
        output_dir / "blade_tracks.npz", queries=query_array,
        bbox_xyxy=np.array([c["bbox_xyxy"] for c in selected_boxes]),
        point_group_ids=point_group_ids, group_names=np.asarray(group_names),
        tracks_xy=tracks_xy, tracks_original_xy=(tracks_xy + 0.5) * scale - 0.5,
        visibility=visible, source_frame_indices=source_indices,
        pca_crop_xyxy=np.array([pca_results[c["side"]]["crop_xyxy"] for c in selected_boxes]),
        **trace_data,
        **evidence,
    )
    (output_dir / "settings.json").write_text(json.dumps(metadata, indent=2) + "\n")
