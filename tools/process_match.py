"""Process a full match video on the laptop (detection is the slow part), then open it in the Team Match Lab.

Example (calibration.json is downloaded from the Team Match Lab after marking the pitch points):

    python tools/process_match.py --video D:/matches/2026-12-14.mp4 --calibration calibration.json \
        --name "U17 v City 14 Dec" --fps 5 --imgsz 1280

Rough CPU times for 90 minutes at 5 frames per second: 2-4 hours with yolo11n at 1280 px; with an NVIDIA GPU about
15-30 minutes. The video is processed in 5-minute chunks that are saved as they finish: if the run stops, run the same
command again and it continues. Separate files (two halves, or 15-minute parts) are added to the same match with
--part "2nd half"; each part is placed after the previous one on the match clock unless --offset (minutes) is given.
The app (Team Match Lab, step 3) starts this tool in the background and shows its progress.

Licence note: ultralytics and its YOLO weights are AGPL-3.0. Internal club use is fine; a product sold or served to
others needs an Ultralytics enterprise licence or an Apache-2.0 detector (see docs/TEAM_ANALYSIS.md).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    from computer_vision.model_loader import load_model
    from computer_vision.video_io import video_info
    from match_analysis import store
    from match_analysis.jobs import process_video
    from match_analysis.pipeline import MatchConfig

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--video", required=True)
    ap.add_argument("--calibration", required=True, help="calibration.json from the Team Match Lab")
    ap.add_argument("--name", required=True, help="match name (folder under matches/)")
    ap.add_argument("--part", default=None, help='label of this file, e.g. "1st half" (default: Part N)')
    ap.add_argument("--offset", type=float, default=None, help="match minute at which this file's --start begins")
    ap.add_argument("--weights", default=None, help="detector weights (default yolo11n.pt)")
    ap.add_argument("--fps", type=float, default=5.0, help="analysis frames per second")
    ap.add_argument("--imgsz", type=int, default=1280, help="detector input size in px")
    ap.add_argument("--conf", type=float, default=0.20)
    ap.add_argument("--start", type=float, default=0.0, help="start minute in this file")
    ap.add_argument("--end", type=float, default=None, help="end minute in this file")
    ap.add_argument("--chunk", type=float, default=5.0, help="chunk length in minutes (saved as it finishes)")
    ap.add_argument("--no-ball", action="store_true", help="detect players only")
    ap.add_argument("--root", default=str(store.DEFAULT_ROOT))
    a = ap.parse_args(argv)

    cal, cd = store.calibration_from_json(Path(a.calibration).read_text(encoding="utf-8"))
    info = video_info(a.video)
    if cd.get("frame_size") and tuple(cd["frame_size"]) != (info.width, info.height):
        print(f"Calibration was marked on a {cd['frame_size']} frame but the video is {info.width}x{info.height}. "
              "Mark the points again on this video.", file=sys.stderr)
        return 2
    cfg = MatchConfig(start_s=a.start * 60, end_s=a.end * 60 if a.end is not None else None, analysis_fps=a.fps,
                      imgsz=a.imgsz, conf=a.conf, ball_class=None if a.no_ball else 32)
    model = load_model(a.weights)
    t0 = time.time()

    def progress(f, msg):
        el = time.time() - t0
        print(f"\r{msg}  {f:5.1%}  elapsed {el / 60:5.1f} min", end="", flush=True)
    p = process_video(a.video, cal, a.name, model, cfg, Path(a.root), a.part,
                      a.offset * 60 if a.offset is not None else None, a.chunk, (info.width, info.height), progress)
    print(f"\nSaved to {p}. Open the Team Match Lab and choose 'Open a processed match'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
