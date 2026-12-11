"""Helpers for rendering query-point trajectory traces."""

import numpy as np


def reference_relative_trace_tracks(tracks_xy, visible, point_group_ids,
                                   reference_group_id, reference_frame):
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

    trace_tracks = tracks.copy()
    blade_ids = np.flatnonzero(groups != reference_group_id)
    for frame_index in np.flatnonzero(valid_frames):
        trace_tracks[frame_index, blade_ids] -= reference_means[frame_index]
    trace_tracks[np.flatnonzero(~valid_frames)[:, None], blade_ids] = np.nan
    return trace_tracks, reference_means


def visible_trace_segments(tracks_xy, visible, point_id, frame_index, query_frame,
                           reference_mean_xy=None):
    """Return visible relative path segments re-anchored at the current reference."""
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
        if (visible[first_frame, point_id] and visible[second_frame, point_id]
                and np.isfinite(first).all() and np.isfinite(second).all()):
            if anchor is not None:
                first = first + anchor
                second = second + anchor
            segments.append((first, second))
    return segments
