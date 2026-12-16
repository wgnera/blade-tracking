"""Parametric cubic curves and symmetric arc-length sampled curve distance."""
import numpy as np
from scipy.interpolate import splprep, splev
from scipy.spatial import cKDTree

def curve(points, samples=1000):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Expected finite Nx2 points")
    points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-6]]
    if len(points) < 4:
        raise ValueError("At least four distinct ordered points required")
    tck, _ = splprep(points.T, s=0, k=3)
    dense = np.array(splev(np.linspace(0, 1, 10000), tck)).T
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
    return np.column_stack([np.interp(np.linspace(0, distance[-1], samples), distance, dense[:,i]) for i in range(2)])

def compare(manual, automatic):
    a, b = curve(manual["points"]), curve(automatic["points"])
    mean = (cKDTree(a).query(b)[0].mean() + cKDTree(b).query(a)[0].mean()) / 2
    tip = np.linalg.norm(np.asarray(manual["points"][-1]) - automatic["tip"]) if manual["tip_visible"] else None
    return dict(mean_curve_distance_px=float(mean), tip_position_error_px=float(tip) if tip is not None else None)
