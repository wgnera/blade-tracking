"""Helpers for rendering query-point trajectory traces."""

import numpy as np


def smooth_reference_means(reference_means, window_size=5):
    """Interpolate missing centroids and apply a centered moving average."""
    means = np.asarray(reference_means, dtype=np.float32)
    if means.ndim != 2 or means.shape[1] != 2 or len(means) == 0:
        raise ValueError("reference_means must have shape (T, 2), T > 0.")
    if not isinstance(window_size, (int, np.integer)) or isinstance(window_size, bool):
        raise ValueError("window_size must be a positive odd integer.")
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer.")

    valid = np.isfinite(means).all(axis=1)
    if not np.any(valid):
        raise ValueError("No valid reference centroids are available to smooth.")
    frame_indices = np.arange(len(means))
    filled = np.column_stack([
        np.interp(frame_indices, frame_indices[valid], means[valid, axis])
        for axis in range(2)
    ]).astype(np.float32)
    if window_size == 1:
        return filled
    radius = window_size // 2
    padded = np.pad(filled, ((radius, radius), (0, 0)), mode="edge")
    kernel = np.full(window_size, 1.0 / window_size, dtype=np.float32)
    return np.column_stack([
        np.convolve(padded[:, axis], kernel, mode="valid") for axis in range(2)
    ]).astype(np.float32)


def reference_relative_trace_tracks(tracks_xy, visible, point_group_ids,
                                   reference_group_id, reference_frame,
                                   smoothing_window=5):
    """Express blade traces relative to the reference centroid at each frame."""
    tracks = np.asarray(tracks_xy, dtype=np.float32)
    visible = np.asarray(visible, dtype=bool)
    groups = np.asarray(point_group_ids)
    if tracks.ndim != 3 or tracks.shape[2] != 2 or visible.shape != tracks.shape[:2]:
        raise ValueError("tracks_xy and visible must have shapes (T, N, 2) and (T, N).")
    if groups.shape != (tracks.shape[1],):
        raise ValueError("point_group_ids must have one group id per tracked point.")
    if not 0 <= reference_frame < tracks.shape[0]:
        raise ValueError("reference_frame must be inside the tracked video.")

    reference_ids = np.flatnonzero(groups == reference_group_id)
    if len(reference_ids) == 0:
        raise ValueError("No points belong to the reference group.")
    reference_xy = tracks[:, reference_ids]
    reference_visible = visible[:, reference_ids] & np.isfinite(reference_xy).all(axis=2)
    counts = reference_visible.sum(axis=1)
    reference_means = np.full((len(tracks), 2), np.nan, dtype=np.float32)
    valid_frames = counts > 0
    reference_means[valid_frames] = (
        np.where(reference_visible[..., None], reference_xy, 0).sum(axis=1)[valid_frames]
        / counts[valid_frames, None]
    )
    if not np.isfinite(reference_means[reference_frame]).all():
        raise ValueError("No visible reference points at the reference query frame.")
    reference_means = smooth_reference_means(reference_means, smoothing_window)

    trace_tracks = tracks.copy()
    blade_ids = np.flatnonzero(groups != reference_group_id)
    trace_tracks[:, blade_ids] -= reference_means[:, None, :]
    return trace_tracks, reference_means


def visible_trace_segments(tracks_xy, visible, point_id, frame_index, query_frame,
                           reference_mean_xy=None, require_visible=True):
    """Return relative path segments re-anchored at the current reference."""
    frame_index = int(frame_index)
    if frame_index <= int(query_frame):
        return []
    anchor = None
    if reference_mean_xy is not None:
        anchor = np.asarray(reference_mean_xy[frame_index], dtype=np.float32)
        if not np.isfinite(anchor).all():
            return []
    segments = []
    for first_frame in range(frame_index):
        second_frame = first_frame + 1
        first = tracks_xy[first_frame, point_id]
        second = tracks_xy[second_frame, point_id]
        is_visible = visible[first_frame, point_id] and visible[second_frame, point_id]
        if ((is_visible or not require_visible)
            and np.isfinite(first).all() and np.isfinite(second).all()):
            if anchor is not None:
                first = first + anchor
                second = second + anchor
            segments.append((first, second))
    return segments
