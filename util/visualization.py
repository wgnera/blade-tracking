"""Diagnostic and explanatory plots."""

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import Circle, Rectangle
import numpy as np

from .overlay_sizes import LINE_THICKNESS, POINT_INNER_RADIUS, POINT_OUTER_RADIUS
from .traces import visible_trace_segments

SIDE_COLORS = {"left": "deepskyblue", "right": "orange"}


def _hide_image_scale(ax):
    ax.set_xticks([])
    ax.set_yticks([])


def _plot_source_pixel_line(ax, first, second, color):
    line, = ax.plot([first[0], second[0]], [first[1], second[1]], color=color,
                    linewidth=1, solid_capstyle="round")
    return line


def _match_source_pixel_line_width(ax, line):
    transform = ax.transData.get_affine().get_matrix()
    pixels_per_data_unit = (np.linalg.norm(transform[:2, 0])
                            + np.linalg.norm(transform[:2, 1])) / 2
    line.set_linewidth(LINE_THICKNESS * pixels_per_data_unit * 72 / ax.figure.dpi)


def _plot_video_style_point(ax, xy, color):
    ax.add_patch(Circle(xy, POINT_OUTER_RADIUS, facecolor="black", edgecolor="none"))
    ax.add_patch(Circle(xy, POINT_INNER_RADIUS, facecolor=color, edgecolor="none"))


def point_colors_for_groups(point_group_ids):
    palette = np.array([plt.get_cmap("Blues")(0.65), plt.get_cmap("Oranges")(0.65),
                        plt.get_cmap("Greens")(0.65)])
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
    ax.set_title(title)
    _hide_image_scale(ax)


def plot_search(search, stop_confidence):
    fig, ax = plt.subplots(figsize=(12, 4))
    frame_numbers = np.asarray([h["source_frame"] + 1 for h in search["history"]], dtype=int)
    for side in SIDE_COLORS:
        history = search["history"]
        confidences = np.asarray([
            h["best"].get(side, {}).get("confidence", np.nan) for h in history
        ], dtype=float)
        complete = np.asarray([
            h["best"].get(side, {}).get("complete", False) for h in history
        ], dtype=bool)
        ax.plot(frame_numbers,
                confidences, color=SIDE_COLORS[side], linewidth=1.2, alpha=0.8,
                label=f"{side} confidence")
        for is_complete, marker, label in (
                (False, "x", f"{side}: no guard + tip"),
                (True, "o", f"{side}: guard + tip")):
            mask = np.isfinite(confidences) & (complete == is_complete)
            if np.any(mask):
                ax.scatter(frame_numbers[mask], confidences[mask], marker=marker,
                           color=SIDE_COLORS[side], s=48, linewidths=1.5,
                           label=label, zorder=3)
    if len(frame_numbers):
        lower = max(0.5, frame_numbers.min() - 0.5)
        upper = frame_numbers.max() + 0.5
        ax.set_xlim(lower, upper)
        locator = MaxNLocator(integer=True, min_n_ticks=1, nbins=10)
        ticks = locator.tick_values(lower, upper)
        ticks = ticks[(ticks >= max(1, np.ceil(lower))) & (ticks <= np.floor(upper))]
        ax.set_xticks(ticks)
    ax.axhline(stop_confidence, color="green", linestyle="--", label="early-stop threshold")
    ax.set(xlabel="Source frame number (1-based)", ylabel="Preferred blade confidence", ylim=(0, 1.02),
           title=f"Search: {len(search['history'])} frames; stopped by {search['stop_reason']}")
    ax.legend()
    plt.tight_layout()
    plt.show()


def plot_selections(frames, selected_boxes):
    for selection in selected_boxes:
        label = (f"{selection['side'].title()} — source {selection['source_frame']}, "
                 f"confidence {selection['confidence']:.3f}, guard + tip: {selection['complete']}")
        fig, ax = plt.subplots(figsize=(8, 5))
        show_roi(ax, frames, selection, label)
        plt.tight_layout()
        plt.show()

        fig, ax = plt.subplots(figsize=(8, 5))
        show_roi(ax, frames, selection, f"{selection['side'].title()} box", zoom=True)
        plt.tight_layout()
        plt.show()


DIAGONAL_BASIS = {"guard_tip": "guard + tip", "nms_response": "strongest NMS response"}


def plot_blade_sampling(frames, selected_boxes, pca_results):
    """Show the sampling pipeline of each blade, one plot after another.

    1. gray ROI, Sobel magnitude and NMS
    2. the fitted diagonal(s) with their inliers
    3. line samples, the disc searched for NMS points, their mean and the final point
    """
    for selection in selected_boxes:
        side = selection["side"]
        name = side.title()
        result = pca_results[side]
        basis = DIAGONAL_BASIS[result["diagonal_basis"]]
        x1, y1, x2, y2 = result["crop_xyxy"]
        crop = frames[selection["query_frame"], y1:y2, x1:x2]

        for key, title in (("gray", "Gray ROI"),
                           ("magnitude", "Sobel magnitude"),
                           ("nms", "After NMS")):
            fig, ax = plt.subplots(figsize=(5.3, 4))
            ax.imshow(result[key], cmap="gray")
            ax.set_title(f"{name}: {title}")
            ax.axis("off")
            plt.tight_layout()
            plt.show()

        fits = result["fits"]
        for diagonal, (line, inliers) in fits.items():
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.imshow(crop)
            ax.scatter(inliers[:, 0], inliers[:, 1], s=6, c="yellow")
            if line is not None:
                centre, direction = line
                ends = centre + np.array([-1, 1])[:, None] * np.hypot(*crop.shape[:2]) * direction
                ax.plot(ends[:, 0], ends[:, 1], color="cyan", linewidth=2)
            chosen = f", selected ({basis})" if diagonal == result["diagonal"] else ""
            ax.set(xlim=(0, crop.shape[1]-1), ylim=(crop.shape[0]-1, 0),
                   title=f"{name}: diagonal {diagonal}, {len(inliers)} inliers{chosen}")
            _hide_image_scale(ax)
            plt.tight_layout()
            plt.show()

        extent = (x1-0.5, x2-0.5, y2-0.5, y1-0.5)
        radius, weight = result["nms_max_distance"], result["nms_point_weight"]
        samples, means, finals = (result["line_points_xy"], result["nms_means_xy"],
                                  result["points_xy"])
        has_mean = np.isfinite(means).all(axis=1)
        centre, direction = result["fits"][result["diagonal"]][0]
        line_ends = (centre + np.array([x1, y1])
                     + np.array([-1, 1])[:, None] * np.hypot(*crop.shape[:2]) * direction)
        for idx, (background, cmap, kind) in enumerate((
                (result["fit_nms"], "gray", "NMS edges"), (crop, None, "image"))):
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.imshow(background, cmap=cmap, interpolation="nearest", extent=extent)
            for sample in samples:
                ax.add_patch(Circle(sample, radius, facecolor="yellow",
                                    edgecolor="none", alpha=0.5))
            ax.plot(line_ends[:, 0], line_ends[:, 1], color="cyan", linewidth=1,
                    label="fit line", zorder=2)
            ax.scatter(samples[:, 0], samples[:, 1], marker="o", s=20, c="cyan",
                       edgecolors="black", linewidths=0.6, label="line sample", zorder=3)
            ax.scatter(means[has_mean, 0], means[has_mean, 1], marker="o", s=20, c="yellow",
                       edgecolors="black", linewidths=0.6,
                       label="mean of NMS points in disc", zorder=4)
            ax.scatter(finals[:, 0], finals[:, 1], marker="+", s=50, c="lime",
                       linewidths=1.2, label=f"final point (NMS weight {weight:g})", zorder=5)
            ax.set(xlim=(x1-0.5, x2-0.5), ylim=(y2-0.5, y1-0.5),
                   title=(f"{name}: NMS blending ({kind}), disc radius {radius:g} px, "
                          f"diagonal {result['diagonal']}"))
            _hide_image_scale(ax)
            #if idx == 0:
            #    ax.legend(loc="upper right", fontsize=8)
            plt.tight_layout()
            plt.show()


def plot_queries(frames, selected_boxes, pca_results, query_array, point_group_ids, point_colors):
    for group_id, selection in enumerate(selected_boxes):
        ids = np.flatnonzero(point_group_ids == group_id)
        xy = query_array[ids, 1:]
        result = pca_results[selection["side"]]
        for col in range(3):
            fig, ax = plt.subplots(figsize=(6, 5))
            show_roi(ax, frames, selection,
                     f"{selection['side'].title()}: {len(ids)} PCA points, frame {selection['source_frame']}",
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


def plot_reference_queries(frames, reference_result):
    """Show only the reference frame, its ROI and its SIFT feature points."""
    query_frame = reference_result["query_frame"]
    x1, y1, x2, y2 = reference_result["roi_xyxy"]
    points_xy = reference_result["points_xy"]
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(frames[query_frame])
    ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False,
                           edgecolor="lime", linewidth=2))
    ax.scatter(points_xy[:, 0], points_xy[:, 1], facecolors="none",
               edgecolors="lime", marker="o", s=45, linewidths=1.5)
    ax.set_title(f"Reference region and queries, frame {query_frame}")
    _hide_image_scale(ax)
    plt.tight_layout()
    plt.show()


def plot_tracking(frames, tracks_xy, visible, point_colors, point_group_ids,
                  selected_boxes, source_indices, inspect_frame, group_names=None,
                  group_query_frames=None, trace_tracks_xy=None,
                  reference_mean_xy=None, trace_requires_visibility=True,
                  draw_inferred=False):
    if not 0 <= inspect_frame < len(frames):
        raise ValueError("INSPECT_FRAME must be inside the loaded video.")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(frames[inspect_frame])
    xy = tracks_xy[inspect_frame]
    trace_tracks_xy = tracks_xy if trace_tracks_xy is None else trace_tracks_xy
    finite = np.isfinite(xy).all(axis=1)
    in_frame = ((xy >= 0) & (xy <= [frames.shape[2] - 1, frames.shape[1] - 1])).all(axis=1)
    observed = visible[inspect_frame] & finite & in_frame
    hidden = ~visible[inspect_frame] & finite & in_frame
    valid = (observed | hidden) if draw_inferred else observed
    source_pixel_lines = []
    for group_id, selection in enumerate(selected_boxes):
        group_point_ids = np.flatnonzero(point_group_ids == group_id)
        if len(group_point_ids):
            tip_id = group_point_ids[-1]
            for first, second in visible_trace_segments(
                    trace_tracks_xy, visible, tip_id, inspect_frame,
                    selection["query_frame"], reference_mean_xy,
                    require_visible=trace_requires_visibility):
                source_pixel_lines.append(
                    _plot_source_pixel_line(ax, first, second, point_colors[tip_id])
                )
        for first_id, second_id in zip(group_point_ids[:-1], group_point_ids[1:]):
            if valid[first_id] and valid[second_id]:
                source_pixel_lines.append(
                    _plot_source_pixel_line(ax, xy[first_id], xy[second_id], point_colors[first_id])
                )
    for point_id in np.flatnonzero(observed):
        _plot_video_style_point(ax, xy[point_id], point_colors[point_id])
    if draw_inferred:  # inferred positions: hollow rings in the point's own colour
        ax.scatter(xy[hidden, 0], xy[hidden, 1], facecolors="none",
                   edgecolors=point_colors[hidden], marker="o", s=45, linewidths=1.5)
    else:
        ax.scatter(xy[hidden, 0], xy[hidden, 1], c="red", marker="x", s=40)
    ax.set(xlim=(0, frames.shape[2]-1), ylim=(frames.shape[1]-1, 0),
            title=(f"Tracking: source frame {source_indices[inspect_frame]}"
                if trace_requires_visibility else
                f"Inferred tip traces (visibility ignored): frame {source_indices[inspect_frame]}"))
    _hide_image_scale(ax)
    plt.tight_layout()
    fig.canvas.draw()
    for line in source_pixel_lines:
        _match_source_pixel_line_width(ax, line)
    fig.canvas.draw()
    plt.show()

    fig_vis, ax_vis = plt.subplots(figsize=(8, 6))
    group_ids = np.unique(point_group_ids)
    if group_names is None:
        group_names = [selection["side"] for selection in selected_boxes]
    if group_query_frames is None:
        group_query_frames = {group_id: selection["query_frame"]
                              for group_id, selection in enumerate(selected_boxes)}
    max_count = 0
    for group_id in group_ids:
        mask = point_group_ids == group_id
        color = point_colors[np.flatnonzero(mask)[0]]
        max_count = max(max_count, int(mask.sum()))
        name = group_names[group_id]
        ax_vis.plot(source_indices, visible[:, mask].sum(axis=1), color=color, label=name)
        ax_vis.axvline(group_query_frames[group_id], color=color, linestyle=":",
                       label=f"{name} query")
    ax_vis.axvline(source_indices[inspect_frame], color="red", linestyle="--")
    ax_vis.set(xlabel="Source frame", ylabel="Visible query points", ylim=(0, max_count+1), title="Tracking visibility")
    ax_vis.legend()
    plt.tight_layout()
    plt.show()