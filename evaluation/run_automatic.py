#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from util.evals.automatic import run
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--overlays-only", action="store_true",
                        help="Refresh overlays from saved predictions and current manual annotations")
    args = parser.parse_args()
    if args.overlays_only:
        from util.evals.overlays import export_overlays
        export_overlays()
    else:
        run(args.device)
