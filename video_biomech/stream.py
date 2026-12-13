"""Grab a short clip from a live camera feed (RTSP IP camera, MediaMTX relay of an action camera's RTMP output,
IP-camera phone app, HLS or HTTP video URL) so it can be analysed like an uploaded video.

The feed is read with OpenCV's FFmpeg backend. Nothing is sent anywhere; the clip is written to a temporary file."""
from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import cv2


class StreamUnavailable(RuntimeError):
    """The stream could not be opened or delivered no frames."""


def capture_clip(url: str, seconds: float, *, tcp: bool = True, long_side: int = 960,
                 open_timeout_s: float = 10.0, out_dir: str | None = None) -> tuple[Path, float, int]:
    """Read about `seconds` of video from `url` and save it as an mp4. Returns (path, fps, frames)."""
    if not url or not url.strip():
        raise StreamUnavailable("No stream URL given.")
    if tcp:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
    else:
        os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
    cap = cv2.VideoCapture(url.strip(), cv2.CAP_FFMPEG)
    try:
        if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, open_timeout_s * 1000)
        if not cap.isOpened():
            raise StreamUnavailable(f"Could not open {url}. Check the address, the network and RTSP over TCP.")
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        fps = src_fps if 1 <= src_fps <= 240 else 25.0
        want = max(1, int(round(seconds * fps)))
        path = Path(out_dir or tempfile.gettempdir()) / f"stream_{int(time.time() * 1000)}.mp4"
        writer = None
        n = 0
        t_end = time.monotonic() + seconds + open_timeout_s
        while n < want and time.monotonic() < t_end:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            s = min(1.0, long_side / max(h, w))
            if s < 1.0:
                frame = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            if writer is None:
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                         (frame.shape[1], frame.shape[0]))
            writer.write(frame)
            n += 1
        if writer is not None:
            writer.release()
        if n == 0:
            raise StreamUnavailable(f"The stream at {url} opened but delivered no frames.")
        return path, fps, n
    finally:
        cap.release()
