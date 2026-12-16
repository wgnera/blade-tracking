"""Shared paths, atomic JSON storage and notebook configuration extraction."""
import ast
import hashlib
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "evaluation"
OUTPUTS = EVAL / "outputs"

def read_json(path):
    return json.loads(Path(path).read_text())

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
        name = handle.name
    os.replace(name, path)

def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def notebook_settings():
    names = {"YOLO_MIN_CONF", "EARLY_STOP_CONF", "YOLO_IMAGE_SIZE", "MAX_WIDTH",
             "NUM_POINTS_PER_BOX", "PCA_SETTINGS", "SAMPLING_SETTINGS"}
    result = {}
    for cell in read_json(ROOT / "blade_tracking.ipynb")["cells"]:
        if cell["cell_type"] != "code":
            continue
        try:
            tree = ast.parse("".join(cell["source"]))
        except SyntaxError:
            continue
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    value = node.value
                    if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "dict":
                        result[target.id] = {k.arg: ast.literal_eval(k.value) for k in value.keywords}
                    else:
                        result[target.id] = ast.literal_eval(value)
    if names != result.keys():
        raise ValueError(f"Cannot extract notebook settings: {names - result.keys()}")
    return result
