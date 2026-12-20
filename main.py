"""SignMirror application entry point.

Usage:
    python main.py                  # Launch desktop GUI with webcam (auto-fallback to demo mode)
    python main.py --demo           # Launch desktop GUI directly in synthetic demo mode
    python main.py --camera 1       # Use secondary webcam index
    python main.py --evaluate       # Run Section 10 ablation evaluation benchmark & generate plots
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SignMirror — Real-Time Sign Language Learning & Accuracy Analysis")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument("--demo", action="store_true", help="Start directly in synthetic demo mode")
    parser.add_argument(
        "--motion-demo", nargs=3, type=Path, metavar=("NORMAL", "SLOW", "OUTPUT"),
        help="Align two hand-sign recordings with DTW and export an overlay MP4",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run Section 10 ablation benchmark and write reports/plots into results/",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.motion_demo:
        from modules.motion_demo import export_motion_demo

        try:
            output = export_motion_demo(*args.motion_demo)
        except (ValueError, OSError, RuntimeError) as exc:
            print(f"Hareket demosu: {exc}", file=sys.stderr)
            return 1
        print(f"Hareket demosu kaydedildi: {output}")
        return 0

    if args.evaluate:
        from modules.evaluation import run_ablation_benchmark

        summary = run_ablation_benchmark(
            dataset_root=PROJECT_ROOT / "dataset",
            results_dir=PROJECT_ROOT / "results",
        )
        print("\n=== SignMirror Ablation Benchmark Summary ===")
        print(summary.to_string(index=False))
        return 0

    from PyQt6.QtWidgets import QApplication
    from ui.main_window import SignMirrorMainWindow

    app = QApplication(sys.argv)
    window = SignMirrorMainWindow(
        project_root=PROJECT_ROOT,
        camera_index=args.camera,
        start_in_demo=args.demo,
    )
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
