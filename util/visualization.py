"""Emma's diagnostic plots, adapted for independent query frames and PCA."""

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

SIDE_COLORS = {"left": "deepskyblue", "right": "orange"}


def point_colors_for_groups(point_group_ids):
    palette = np.array([plt.get_cmap("Blues")(0.65), plt.get_cmap("Oranges")(0.65)])
    return palette[point_group_ids]


def show_roi(ax, frames, selection, title, zoom=False):
    x1, y1, x2, y2 = selection["bbox_xyxy"]
    height, width = frames.shape[1:3]
    ax.imshow(frames[selection["query_frame"]])
    ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False,
                           edgecolor=SIDE_COLORS[selection["side"]], linewidth=2))
    if zoom:
        pad = max(15, 0.1 * max(x2-x1, y2-y1))
        ax.set_xlim(max(0, x1-pad), min(width-1, x2+pad))
        ax.set_ylim(min(height-1, y2+pad), max(0, y1-pad))
    ax.set(title=title, xlabel="x (pixels)", ylabel="y (pixels)")


def plot_search(search, stop_confidence):
    fig, ax = plt.subplots(figsize=(12, 4))
    for side in SIDE_COLORS:
        history = search["history"]
        ax.plot([h["source_frame"] for h in history],
                [h["best"].get(side, {}).get("confidence", np.nan) for h in history],
                marker=".", color=SIDE_COLORS[side], label=side)
    ax.axhline(stop_confidence, color="green", linestyle="--", label="early-stop threshold")
    ax.set(xlabel="Source frame searched", ylabel="Preferred blade confidence", ylim=(0, 1.02),
           title=f"Search: {len(search['history'])} frames; stopped by {search['stop_reason']}")
    ax.legend()
    plt.tight_layout()
    plt.show()


def plot_selections(frames, selected_boxes):
    fig, axes = plt.subplots(len(selected_boxes), 2, figsize=(16, 5*len(selected_boxes)), squeeze=False)
    for row, selection in enumerate(selected_boxes):
        label = (f"{selection['side'].title()} — source {selection['source_frame']}, "
                 f"confidence {selection['confidence']:.3f}, guard + tip: {selection['complete']}")
        show_roi(axes[row, 0], frames, selection, label)
        show_roi(axes[row, 1], frames, selection, f"{selection['side'].title()} box — detail", zoom=True)
    plt.tight_layout()
    plt.show()


def plot_pca(frames, selected_boxes, pca_results):
    """Show gray/magnitude/NMS, then both diagonal fits with their inliers."""
    for selection in selected_boxes:
        result = pca_results[selection["side"]]
        fig, axes = plt.subplots(1, 3, figsize=(16, 4))
        for ax, key, title in zip(axes, ("gray", "magnitude", "nms"),
                                  ("Gray ROI", "Sobel magnitude", "After NMS")):
            ax.imshow(result[key], cmap="gray")
            ax.set_title(f"{selection['side'].title()}: {title}")
            ax.axis("off")
        plt.tight_layout()
        plt.show()
        x1, y1, x2, y2 = result["crop_xyxy"]
        crop = frames[selection["query_frame"], y1:y2, x1:x2]
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for ax, (diagonal, (line, inliers)) in zip(axes, result["fits"].items()):
            ax.imshow(crop)
            ax.scatter(inliers[:, 0], inliers[:, 1], s=6, c="yellow")
            if line is not None:
                centre, direction = line
                ends = centre + np.array([-1, 1])[:, None] * np.hypot(*crop.shape[:2]) * direction
                ax.plot(ends[:, 0], ends[:, 1], color="cyan", linewidth=2)
            chosen = " — selected" if diagonal == result["diagonal"] else ""
            ax.set(xlim=(0, crop.shape[1]-1), ylim=(crop.shape[0]-1, 0),
                   title=f"{selection['side'].title()}: diagonal {diagonal}, {len(inliers)} inliers{chosen}")
        plt.tight_layout()
        plt.show()


def plot_queries(frames, selected_boxes, pca_results, query_array, point_group_ids, point_colors):
    fig, axes = plt.subplots(len(selected_boxes), 3, figsize=(18, 5*len(selected_boxes)), squeeze=False)
    for group_id, selection in enumerate(selected_boxes):
        ids = np.flatnonzero(point_group_ids == group_id)
        xy = query_array[ids, 1:]
        result = pca_results[selection["side"]]
        for col, ax in enumerate(axes[group_id]):
            show_roi(ax, frames, selection,
                     f"{selection['side'].title()}: {len(ids)} PCA points — source {selection['source_frame']}",
                     zoom=(col > 0))
            if col == 2:
                x1, y1, x2, y2 = result["crop_xyxy"]
                ax.imshow(result["nms"], cmap="gray", interpolation="nearest",
                          extent=(x1-0.5, x2-0.5, y2-0.5, y1-0.5), origin="upper")
                ax.set_title(f"{selection['side'].title()}: fitted points over NMS edges")
            ax.scatter(xy[:, 0], xy[:, 1], facecolors="none", edgecolors=point_colors[ids], s=45)
            for point_id, point in zip(ids, xy):
                ax.annotate(str(point_id), point, xytext=(3, 5), textcoords="offset points", color="yellow", fontsize=9)
    plt.tight_layout()
    plt.show()


def plot_tracking(frames, tracks_xy, visible, point_colors, point_group_ids,
                  selected_boxes, source_indices, inspect_frame):
    if not 0 <= inspect_frame < len(frames):
        raise ValueError("INSPECT_FRAME must be inside the loaded video.")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    ax = axes[0]
    ax.imshow(frames[inspect_frame])
    xy = tracks_xy[inspect_frame]
    finite = np.isfinite(xy).all(axis=1)
    valid, hidden = visible[inspect_frame] & finite, ~visible[inspect_frame] & finite
    ax.scatter(xy[valid, 0], xy[valid, 1], c=point_colors[valid], s=40, edgecolors="black", linewidths=0.5)
    ax.scatter(xy[hidden, 0], xy[hidden, 1], c="red", marker="x", s=40)
    ax.set(xlim=(0, frames.shape[2]-1), ylim=(frames.shape[1]-1, 0),
           title=f"Tracking: source frame {source_indices[inspect_frame]}")
    max_count = 0
    for group_id, selection in enumerate(selected_boxes):
        mask = point_group_ids == group_id
        color = point_colors[np.flatnonzero(mask)[0]]
        max_count = max(max_count, int(mask.sum()))
        axes[1].plot(source_indices, visible[:, mask].sum(axis=1), color=color, label=selection["side"])
        axes[1].axvline(selection["query_frame"], color=color, linestyle=":", label=f"{selection['side']} query")
    axes[1].axvline(source_indices[inspect_frame], color="red", linestyle="--")
    axes[1].set(xlabel="Source frame", ylabel="Visible query points", ylim=(0, max_count+1), title="Tracking visibility")
    axes[1].legend()
    plt.tight_layout()
    plt.show()
