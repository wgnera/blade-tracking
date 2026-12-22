#!/usr/bin/env python3
"""Collect every results/<run_name>/results.json into one ablation CSV.

Columns: PCA (iterations), NMS (1/0), Blending (the NMS point weight actually
used, 0 when blending is off), then mean / median / p95
of the mean curve distance (cd) and the tip position error (td), in pixels.
Rows are sorted so the full pipeline (pca2, nms1, blend1) comes last.
"""
import argparse
import csv
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from util.evals.common import OUTPUTS, read_json

HEADER = ["PCA", "NMS", "Blending", "cd mean", "cd median", "cd p95",
          "td mean", "td median", "td p95"]


def row_for(path):
    result = read_json(path)
    ablation = result.get("ablation")
    if not ablation:
        raise ValueError(f"{path}: no ablation settings (run without automatic.json?)")
    cd = result["summary"]["mean_curve_distance_px"]
    td = result["summary"]["tip_position_error_px"]
    value = lambda x: "" if x is None else round(x, 3)
    weight = ablation.get("nms_point_weight")
    if weight is None:  # blending on but weight not in the saved settings: blade_pca default
        weight = 0.5 if ablation["nms_point_blending_used"] else 0.0
    return (ablation["pca_iterations"], int(ablation["nms_used"]), weight,
            value(cd["mean"]), value(cd["median"]), value(cd["p95"]),
            value(td["mean"]), value(td["median"]), value(td["p95"]))


def collect(results_dir, output):
    rows = sorted(row_for(p) for p in Path(results_dir).glob("*/results.json"))
    if not rows:
        raise SystemExit(f"No results.json files found under {results_dir}/*/")
    with open(output, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        writer.writerows(rows)
    print(f"Wrote {len(rows)} configurations to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default=str(OUTPUTS / "results"))
    parser.add_argument("--output", default=str(OUTPUTS / "results" / "ablation_summary.csv"))
    args = parser.parse_args()
    collect(args.results_dir, args.output)
