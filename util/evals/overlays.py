"""Render manual and automatic query points on the original evaluation frames."""
import cv2
import numpy as np

from .common import EVAL, OUTPUTS, read_json, sha256


def export_overlays():
    manifest_path = OUTPUTS / "manifest.json"
    manifest = read_json(manifest_path)
    predictions = read_json(OUTPUTS / "automatic.json")
    digest = sha256(manifest_path)
    if predictions["manifest_sha256"] != digest:
        raise ValueError("Automatic predictions use a different manifest")
    records = {record["frame_id"]: record for record in predictions["frames"]}
    output = OUTPUTS / "annotations" / "frames"
    output.mkdir(parents=True, exist_ok=True)
    for frame in manifest["frames"]:
        source = cv2.imread(str(EVAL / frame["image"]))
        if source is None:
            raise ValueError(f"Cannot read {frame['image']}")
        path = OUTPUTS / "annotations" / f"{frame['id']}.json"
        manual = read_json(path) if path.exists() else None
        if manual and manual.get("manifest_sha256") != digest:
            raise ValueError(f"Annotation manifest mismatch: {path}")
        auto = records.get(frame["id"], {}).get("blades", {})
        scale = max(0.5, frame["width"] / 1920)
        header = round(140 * scale)
        image = cv2.copyMakeBorder(source, header, 0, 0, 0, cv2.BORDER_CONSTANT,
                                   value=(28, 24, 20))
        cyan, orange = (255, 230, 50), (30, 150, 255)

        def text(value, xy, color=(240, 240, 240), small=False):
            font_scale = (0.48 if small else 0.65) * scale
            thickness = max(1, round(scale))
            cv2.putText(image, value, xy, cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                        (0, 0, 0), thickness + 2, cv2.LINE_AA)
            cv2.putText(image, value, xy, cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                        color, thickness, cv2.LINE_AA)

        text(frame["id"], (round(14*scale), round(25*scale)))
        text("Manual: cyan circles", (round(14*scale), round(53*scale)), cyan)
        text("Automatic: orange crosses | L/R = image half; number = point order",
             (round(330*scale), round(53*scale)), orange)
        for side_index, side in enumerate(("left", "right")):
            annotation = manual["blades"].get(side) if manual else None
            predicted = auto.get(side)
            manual_status = annotation["status"] if annotation else "not annotated"
            auto_status = predicted["status"] if predicted else "not available"
            text(f"{side.title()}: manual {manual_status}; automatic {auto_status}",
                 (round(14*scale), round((84+27*side_index)*scale)))
            for record, is_manual in ((annotation, True), (predicted, False)):
                if not record or record["status"] != ("annotated" if is_manual else "ok"):
                    continue
                color = cyan if is_manual else orange
                for index, point in enumerate(record["points"]):
                    x, y = np.rint(point).astype(int)
                    y += header
                    radius = max(3, round(6*scale))
                    if is_manual:
                        cv2.circle(image, (x, y), radius, (0, 0, 0), 4, cv2.LINE_AA)
                        cv2.circle(image, (x, y), radius, color, 2, cv2.LINE_AA)
                    else:
                        cv2.drawMarker(image, (x, y), (0, 0, 0), cv2.MARKER_TILTED_CROSS,
                                       radius*2+3, 4, cv2.LINE_AA)
                        cv2.drawMarker(image, (x, y), color, cv2.MARKER_TILTED_CROSS,
                                       radius*2+3, 2, cv2.LINE_AA)
                    label = f"{side[0].upper()}{index+1}"
                    if index == len(record["points"])-1 and (not is_manual or record["tip_visible"]):
                        label += " tip"
                    offset = -round(12*scale) if is_manual else round(19*scale)
                    text(label, (min(x+radius+2, image.shape[1]-round(70*scale)),
                                 max(header+12, min(y+offset, image.shape[0]-5))), color, small=True)
        target = output / f"{frame['id']}.png"
        if not cv2.imwrite(str(target), image):
            raise IOError(f"Could not write {target}")
    print(f"Saved {len(manifest['frames'])} point-overlay frames to {output}")
