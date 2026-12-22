"""Generate report and two visualisation plots"""
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from .common import OUTPUTS, read_json, write_json, sha256
from .metrics import compare


def selection_success(rows):
    """Query-generation success across all manually annotated blade instances."""
    rows = [row for row in rows if row["manual_status"] == "annotated"]
    succeeded = sum(row['automatic_status'] == 'ok' for row in rows)
    failed = sum(row['automatic_status'] == 'failed' for row in rows)
    attempted = succeeded + failed
    return dict(total_instances=len(rows), attempted=attempted, succeeded=succeeded,
                failed=failed, pending=len(rows)-attempted,
                success_rate=succeeded/len(rows) if rows else None,
                success_rate_percent=100*succeeded/len(rows) if rows else None)


def error_histogram(values, preferred_upper=None):
    """Ten bins with round boundaries; expand the range to include future outliers."""
    maximum = max(values) if values else 0
    if preferred_upper is not None:
        upper = preferred_upper * max(1, int(np.ceil(maximum / preferred_upper)))
    else:
        upper = max(1, float(np.ceil(maximum)))
    counts, edges = np.histogram(values, bins=10, range=(0, upper))
    return dict(bin_count=10, bin_edges_px=edges.tolist(), frequencies=counts.tolist())


def ablation_config(auto):
    """Pipeline components used by the automatic run, read from its saved settings.

    Missing keys (runs made before the flags existed) fall back to blade_pca's
    defaults: 2 PCA iterations, NMS on, NMS point blending on.
    """
    if not auto:
        return None
    pca = auto["settings"]["PCA_SETTINGS"]
    sampling = auto["settings"]["SAMPLING_SETTINGS"]
    n_iter = pca.get("n_iter", 2)
    use_nms = pca.get("use_nms", True)
    blending = sampling.get("use_nms_averaging", True)
    return dict(pca_iterations=n_iter, pca_used=n_iter > 0, nms_used=use_nms,
                nms_point_blending_used=blending,
                nms_point_weight=sampling.get("nms_point_weight", 0.5) if blending else 0.0)


def weight_label(weight):
    """Folder label for the NMS point weight: 0 -> 0, 1 -> 1, 0.75 -> 75 (percent)."""
    if weight in (0, 1):
        return str(int(weight))
    return f"{100 * weight:g}".replace(".", "_")


def run_name(config):
    if config is None:
        return "no_automatic"
    return (f"pca{config['pca_iterations']}_nms{int(config['nms_used'])}"
            f"_blend{weight_label(config['nms_point_weight'])}")


def report():
    manifest = read_json(OUTPUTS / "manifest.json")
    auto_path = OUTPUTS / "automatic.json"
    auto = read_json(auto_path) if auto_path.exists() else None
    if auto and auto["manifest_sha256"] != sha256(OUTPUTS / "manifest.json"):
        raise ValueError("Automatic predictions use a different manifest")
    predictions = {f["frame_id"]:f for f in auto["frames"]} if auto else {}
    config = ablation_config(auto)
    rows = []
    for frame in manifest["frames"]:
        path = OUTPUTS / "annotations" / (frame["id"] + ".json")
        annotation = read_json(path) if path.exists() else None
        if annotation and annotation.get("manifest_sha256") != sha256(OUTPUTS / "manifest.json"):
            raise ValueError(f"Annotation manifest mismatch: {path}")
        for side in ("left", "right"):
            row = dict(frame_id=frame["id"], video=frame["video"], side=side,
                       mean_curve_distance_px=None, tip_position_error_px=None)
            manual = annotation["blades"][side] if annotation else None
            automatic = predictions.get(frame["id"], {}).get("blades", {}).get(side)
            row["automatic_status"] = automatic["status"] if automatic else "pending"
            row["manual_status"] = manual["status"] if manual else "pending"
            if automatic and automatic["status"] == "failed":
                row["automatic_failure_reason"] = automatic.get("reason", "Unspecified failure")
            if not manual:
                row["status"] = "pending_annotation"
            elif manual["status"] != "annotated":
                row["status"] = "excluded_unobservable"
            elif not automatic:
                row["status"] = "pending_automatic"
            elif automatic["status"] != "ok":
                row.update(status="automatic_failed", reason=automatic["reason"])
            else:
                try:
                    row.update(compare(manual, automatic), status="evaluated")
                except ValueError as error:
                    row.update(status="curve_failed", reason=str(error))
            rows.append(row)
    success = selection_success(rows)
    summaries = {}
    output = OUTPUTS / "results" / run_name(config)  # one folder per configuration
    output.mkdir(parents=True, exist_ok=True)
    if auto:  # keep the predictions that produced these results next to them
        shutil.copy2(auto_path, output / "automatic.json")
    for metric, title in [("mean_curve_distance_px", "Mean curve distance"), ("tip_position_error_px", "Tip position error")]:
        valid = [r for r in rows if r[metric] is not None]
        values = [r[metric] for r in valid]
        summaries[metric] = dict(n=len(values), mean=float(np.mean(values)) if values else None,
            median=float(np.median(values)) if values else None,
            p95=float(np.percentile(values,95)) if values else None)
        histogram = error_histogram(values, preferred_upper=6 if metric == 'mean_curve_distance_px' else 25)
        summaries[metric]['histogram'] = histogram
        fig, ax = plt.subplots(figsize=(9,5))
        if values:
            ax.hist(values, bins=histogram['bin_edges_px'], color="#2878b5",
                    edgecolor="white", linewidth=1)
            ax.margins(y=0.15)
        else:
            ax.text(.5,.5,"No evaluable error measurements", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(f"{title}: automatic vs manual reference (n={len(values)})")
        ax.set_xlabel(f"{title} (pixels)")
        ax.set_ylabel("Frequency")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlim(histogram['bin_edges_px'][0], histogram['bin_edges_px'][-1])
        ax.set_ylim(bottom=0)
        edges = histogram['bin_edges_px']
        ax.set_xticks(edges, [f"{edge:g}" for edge in edges])
        fig.tight_layout()
        fig.savefig(output / (metric.removesuffix("_px") + ".png"), dpi=160)
        plt.close(fig)
    counts = {s:sum(r["status"]==s for r in rows) for s in sorted({r["status"] for r in rows})}
    write_json(output / "results.json", dict(schema_version=2, ablation=config, run_name=run_name(config),
        status="complete" if not success['pending'] and not any(r["status"].startswith("pending") for r in rows) else "incomplete",
        manifest_sha256=sha256(OUTPUTS/"manifest.json"),
        automatic_sha256=sha256(auto_path) if auto else None,
        annotation_sha256={p.name:sha256(p) for p in (OUTPUTS/"annotations").glob("*.json")},
        metric_protocol="Cubic interpolating parametric spline (s=0); 1000 uniform arc-length samples; symmetric mean nearest-sample distance; endpoint Euclidean error; no temporal tracking",
        counts=counts, automatic_failure_count=success['failed'],
        automatic_success=dict(
            definition="Successful automatic point generation (status ok) divided by the total manually annotated blades. Manually unobservable or unannotated blades are excluded. Pending attempts remain in the denominator and are counted separately. This is not a geometric-accuracy threshold.",
            **success),
        summary=summaries, instances=rows))
    print(output / "results.json", counts)
