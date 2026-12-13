"""Stream capture: any URL OpenCV's FFmpeg backend can open (RTSP, HLS, HTTP, or a file path in tests)."""
import cv2
import numpy as np
import pytest

from video_biomech import stream as smod


def _make_video(path, n=60, fps=30):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    for i in range(n):
        img = np.zeros((240, 320, 3), np.uint8)
        cv2.circle(img, (20 + i * 4, 120), 15, (255, 255, 255), -1)
        w.write(img)
    w.release()


def test_capture_takes_requested_seconds(tmp_path):
    src = tmp_path / "feed.mp4"
    _make_video(src)
    path, fps, n = smod.capture_clip(str(src), 1.0, out_dir=str(tmp_path))
    assert path.exists() and abs(fps - 30) < 1 and n == 30
    cap = cv2.VideoCapture(str(path))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 30
    cap.release()


def test_bad_url_raises_clear_error(tmp_path):
    with pytest.raises(smod.StreamUnavailable):
        smod.capture_clip(str(tmp_path / "missing.mp4"), 1.0, open_timeout_s=1)
    with pytest.raises(smod.StreamUnavailable):
        smod.capture_clip("  ", 1.0)


def test_page_shows_stream_inputs():
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=180)
    at.session_state["vb_src"] = "Live camera stream (RTSP / HTTP URL)"
    at.switch_page("dashboard/12_video_biomechanics_lab.py")
    at.run()
    assert not at.exception, at.exception
    assert any(t.key == "vb_url" for t in at.text_input)
    assert any(b.label == "Capture and analyse" for b in at.button)
    assert not at.metric
