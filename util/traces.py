"""Helpers for rendering query-point trajectory traces."""

import numpy as np


def visible_trace_segments(tracks_xy, visible, point_id, frame_index, query_frame):
    """Return a persistent visible path after query time, from frame zero to now."""
    frame_index = int(frame_index)
    if frame_index <= int(query_frame):
        return []
    segments = []
    for first_frame in range(frame_index):
        second_frame = first_frame + 1
        first = tracks_xy[first_frame, point_id]
        second = tracks_xy[second_frame, point_id]
        if (visible[first_frame, point_id] and visible[second_frame, point_id]
                and np.isfinite(first).all() and np.isfinite(second).all()):
            segments.append((first, second))
    return segments
