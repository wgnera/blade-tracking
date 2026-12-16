"""Sample up to four frames from the first second of every epee video."""
import math

import cv2
import numpy as np

from .common import ROOT, EVAL, OUTPUTS, write_json, sha256

VIDEO_EXTENSIONS = {'.mp4', '.mov', '.mkv', '.avi', '.webm', '.m4v', '.mpg', '.mpeg', '.mts', '.m2ts'}
OPENING_SECONDS = 1.0
FRAMES_PER_VIDEO = 4


def prepare():
    manifest_path = OUTPUTS / 'manifest.json'
    if manifest_path.exists():
        raise SystemExit('Manifest already exists; keeping the annotation frame IDs unchanged.')
    videos = sorted(
        (path for path in (ROOT / 'assets').iterdir()
         if path.is_file() and 'epee' in path.name.casefold()
         and path.suffix.casefold() in VIDEO_EXTENSIONS),
        key=lambda path: path.name,
    )
    if not videos:
        raise ValueError('No supported videos with "epee" in their filename found in assets.')
    if len({path.stem for path in videos}) != len(videos):
        raise ValueError('Matching videos must have unique stems to avoid duplicate frame IDs.')
    (EVAL / 'frames').mkdir(parents=True, exist_ok=True)
    frames = []
    for path in videos:
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise ValueError(f'Cannot open video: {path}')
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError(f'Invalid FPS for {path}: {fps}')
            # Count only decodable opening frames; container frame counts can be wrong.
            # Source index / FPS must be strictly less than one second.
            total = 0
            for _ in range(math.ceil(OPENING_SECONDS * fps)):
                ok, _ = cap.read()
                if not ok:
                    break
                total += 1
        finally:
            cap.release()
        if total == 0:
            raise ValueError(f'No decodable opening frames in {path}')
        count = min(FRAMES_PER_VIDEO, total)
        indices = np.rint(np.linspace(0, total - 1, count)).astype(int)
        selected = set(indices.tolist())
        video_hash = sha256(path)
        cap = cv2.VideoCapture(str(path))
        try:
            for index in range(int(indices[-1]) + 1):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f'Cannot decode {path} at {index}')
                if index not in selected:
                    continue
                frame_id = f'{path.stem}_{index:06d}'
                relative = f'frames/{frame_id}.png'
                if not cv2.imwrite(str(EVAL / relative), frame):
                    raise IOError(relative)
                height, width = frame.shape[:2]
                frames.append(dict(id=frame_id, video=str(path.relative_to(ROOT)),
                    video_sha256=video_hash, source_frame=index, timestamp_seconds=index/fps,
                    width=width, height=height, image=relative))
        finally:
            cap.release()
    write_json(manifest_path, dict(schema_version=1,
        sampling='All supported asset videos containing epee in the filename (case-insensitive); up to four evenly spaced decodable frames in the first second, including frame zero; selected without model results',
        criteria=dict(filename_contains='epee', case_sensitive=False,
                      video_extensions=sorted(VIDEO_EXTENSIONS), opening_seconds=OPENING_SECONDS,
                      frames_per_video=FRAMES_PER_VIDEO, short_video_policy='use all available opening frames if fewer than four'),
        frames=frames))
    print(f'Prepared {len(frames)} frames from {len(videos)} videos in {EVAL / "frames"}')
