"""Reuse the notebook implementation, restricting detection search to each eval frame."""
import os
import cv2
import numpy as np
from .common import ROOT, EVAL, OUTPUTS, read_json, write_json, notebook_settings, sha256

def run(device="cpu"):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(EVAL / ".cache"))
    import ultralytics
    from ultralytics import YOLO
    from util.detection import detect_blade_candidates, select_blades
    from util.points import blade_pca
    settings = notebook_settings()
    weights = ROOT / "model/weights/best.pt"
    detector = YOLO(str(weights))
    records = []
    for frame in read_json(OUTPUTS / "manifest.json")["frames"]:
        rgb = cv2.cvtColor(cv2.imread(str(EVAL / frame["image"])), cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        if settings["MAX_WIDTH"] is not None and w > settings["MAX_WIDTH"]:
            rgb = cv2.resize(rgb, (settings["MAX_WIDTH"], round(h * settings["MAX_WIDTH"] / w)), interpolation=cv2.INTER_AREA)
        scale = np.array([w / rgb.shape[1], h / rgb.shape[0]])
        candidates = detect_blade_candidates(detector, frame["source_frame"], rgb,
            min_confidence=settings["YOLO_MIN_CONF"], image_size=settings["YOLO_IMAGE_SIZE"], device=device)
        selections = select_blades(candidates)
        record = dict(frame_id=frame["id"], blades={})
        for side in ("left", "right"):
            if side not in selections:
                record["blades"][side] = dict(status="failed", reason="No blade detection in this image half")
                continue
            try:
                selection = selections[side]
                sampled = blade_pca(rgb, selection, num_points=settings["NUM_POINTS_PER_BOX"],
                    **settings["PCA_SETTINGS"], **settings["SAMPLING_SETTINGS"])
                points = sampled["points_xy"] * scale
                record["blades"][side] = dict(status="ok", points=points.tolist(), tip=points[-1].tolist(),
                    selection=selection, diagonal=sampled["diagonal"])
            except (ValueError, RuntimeError) as error:
                record["blades"][side] = dict(status="failed", reason=str(error))
        records.append(record)
        print(frame["id"], {k:v["status"] for k,v in record["blades"].items()}, flush=True)
    write_json(OUTPUTS / "automatic.json", dict(schema_version=1, coordinate_system="original source pixels",
        ultralytics_version=ultralytics.__version__, settings=settings, weights_sha256=sha256(weights), notebook_sha256=sha256(ROOT / "blade_tracking.ipynb"),
        source_hashes={p:sha256(ROOT/p) for p in ["util/detection.py", "util/points.py"]},
        manifest_sha256=sha256(OUTPUTS/"manifest.json"), frame_search="one exact evaluation frame", frames=records))
    from .overlays import export_overlays
    export_overlays()
