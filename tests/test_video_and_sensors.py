"""Video Biomechanics Lab and Sensor Hub: protocol parsers, placeholder connectors, mappings, 2D kinematics,
movement analyses on demo poses, pose extraction with a mocked model, and the two pages."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from connectors import base as B
from connectors import protocols as P
from connectors import registry as R
from core.schema import TABLE_SPECS
from video_biomech import analysis as A
from video_biomech import kinematics as K
from video_biomech import pose as PM
from video_biomech.demo_motion import as_result

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")


# ---------------------------------------------------------------- protocols
def test_nmea_known_sentence():
    s = "$GPRMC,123519,A,4807.038,N,01131.000,E,022.4,084.4,230394,003.1,W*6A"
    assert P.nmea_checksum_ok(s)
    r = P.parse_nmea(s)
    assert r["valid"] and abs(r["lat"] - 48.1173) < 1e-4 and abs(r["lon"] - 11.516667) < 1e-4
    assert abs(r["speed_ms"] - 22.4 * 0.514444) < 1e-6
    assert P.parse_nmea(s[:-2] + "00") is None  # bad checksum rejected


def test_nmea_gga_and_roundtrip():
    g = P.parse_nmea(P.make_nmea("GNGGA,092750.000,5321.6802,N,00630.3372,W,1,8,1.03,61.7,M,55.2,M,,"))
    assert g["fix"] == 1 and g["sats"] == 8 and g["lon"] < 0


def test_heart_rate_decoding():
    r = P.parse_heart_rate(bytes([0x16, 72, 0x00, 0x04]))  # uint8 HR, contact ok, one RR of 1024/1024 s
    assert r["hr_bpm"] == 72 and r["contact"] is True and r["rr_ms"] == [1000.0]
    r16 = P.parse_heart_rate(bytes([0x01, 0x2C, 0x01]))
    assert r16["hr_bpm"] == 300 and r16["rr_ms"] == []


def test_imu_packet_roundtrip_is_20_bytes():
    pkt = P.pack_imu(1234, (0.5, -1.0, 9.9), (100.0, -2000.0, 0.3), 70000)
    assert len(pkt) == 20 == P.IMU_LEN
    r = P.parse_imu(pkt)
    assert r["t_ms"] == 1234 and r["ay"] == -1.0 and r["gy"] == -2000.0 and r["seq"] == 70000 & 0xFFFF
    with pytest.raises(ValueError):
        P.parse_imu(pkt[:18])


def test_log_csv_and_thermal_matrix():
    log = P.read_log_csv("t_ms,lat,lon,speed_kmh,ax\n0,22.5,88.3,10,0.1\n100,22.5001,88.3,11,0.2\n")
    assert list(log.columns) == P.LOG_COLUMNS and log["gx"].isna().all()
    m = P.read_thermal_matrix("\n".join(";".join(["31,5"] * 8) for _ in range(6)))
    assert m.shape == (6, 8) and abs(P.thermal_stats(m).mean_c - 31.5) < 1e-9


# ---------------------------------------------------------------- connectors and mappings
@pytest.mark.parametrize("slot", R.SLOTS, ids=lambda s: s.key)
def test_placeholder_connector_maps_to_schema(slot):
    recs = slot.connector(B.ConnectorConfig(seed=3)).read(6.0)
    assert recs
    tables = R.map_records(slot.key, recs, "placeholder")
    assert tables
    for name, df in tables.items():
        if name in TABLE_SPECS:
            assert list(df.columns) == list(TABLE_SPECS[name]), name
        if "provenance" in df:
            assert set(df["provenance"]) == {"simulated"}


def test_device_mode_without_settings_is_a_clear_error():
    for slot in R.SLOTS:
        c = slot.connector(B.ConnectorConfig(mode="device"))
        with pytest.raises(B.DeviceUnavailable):
            c.read(0.1)


# ---------------------------------------------------------------- kinematics
def test_joint_angle_and_rotation_basics():
    a, b, c = np.array([[0.0, 0.0]]), np.array([[1.0, 0.0]]), np.array([[2.0, 0.0]])
    assert K.joint_angle(a, b, c)[0] == pytest.approx(180.0)
    assert K.joint_angle(a, b, np.array([[1.0, 1.0]]))[0] == pytest.approx(90.0)
    assert K.asymmetry_pct(50, 50) == 0.0


@pytest.mark.parametrize("key", list(A.MOVEMENTS))
def test_demo_good_is_in_band_and_needs_work_is_flagged(key):
    mv = A.MOVEMENTS[key]
    res = {}
    for q in ("good", "needs_work"):
        tab = mv.demo(q, 30.0)
        kin = K.compute(tab, 30.0, 1.75)
        f, ev = mv.analyze(tab, kin, "right")
        assert f and ev
        res[q] = f
    assert not any(x.needs_work for x in res["good"]), [(x.metric, x.value) for x in res["good"]]
    assert sum(x.needs_work for x in res["needs_work"]) >= 2


def test_rules_have_cues_for_every_band_side():
    for r in A.RULES.values():
        if r.low is not None:
            assert r.cue_low and r.drill_low, r.metric
        if r.high is not None:
            assert r.cue_high, r.metric


# ---------------------------------------------------------------- pose extraction with a mocked model
class _Arr:
    def __init__(self, a):
        self.a = np.asarray(a, dtype=float)

    def cpu(self):
        return self.a

    def __len__(self):
        return len(self.a)

    def __array__(self, dtype=None, copy=None):
        return self.a


class _MockPose:
    """Returns the demo serve keypoints frame by frame, plus a small second person that must be ignored."""

    def __init__(self, table, scale):
        self.table, self.i, self.scale = table, 0, scale

    def __call__(self, frame, conf=0.3, verbose=False):
        row = self.table.iloc[min(self.i, len(self.table) - 1)]
        self.i += 1
        xy = np.array([[row[f"{k}_x"], row[f"{k}_y"]] for k in PM.KEYPOINTS]) * self.scale
        other = xy * 0.2 + 5
        kp = type("KP", (), {"xy": _Arr([xy, other]), "conf": _Arr(np.full((2, 17), 0.9))})()
        box = lambda p: [p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()]  # noqa: E731
        boxes = type("BX", (), {"xyxy": _Arr([box(xy), box(other)])})()
        return [type("R", (), {"keypoints": kp, "boxes": boxes})()]


def test_extract_from_video_with_mocked_model(tmp_path):
    import cv2
    demo = A.MOVEMENTS[list(A.MOVEMENTS)[0]].demo("good", 30.0)
    path = tmp_path / "clip.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1280, 720))
    for _ in range(len(demo)):
        w.write(np.zeros((720, 1280, 3), np.uint8))
    w.release()
    res = PM.extract_from_video(path, _MockPose(demo, 960 / 1280), long_side=960, max_frames=500)
    assert res.frames_processed == len(demo) and res.detection_rate == 1.0
    assert np.allclose(res.table["nose_x"].to_numpy(), demo["nose_x"].to_numpy(), atol=1e-6)


# ---------------------------------------------------------------- pages
def _page(page: str, **state) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    for k, v in state.items():
        at.session_state[k] = v
    at.switch_page(f"dashboard/{page}")
    at.run()
    return at


@pytest.mark.parametrize("key", list(A.MOVEMENTS))
@pytest.mark.parametrize("src", ["Demo: good technique (simulated)", "Demo: needs work (simulated)"])
def test_video_lab_demo(key, src):
    at = _page("12_video_biomechanics_lab.py", vb_move=key, vb_src=src)
    assert not at.exception, at.exception
    assert any("Metrics in band" in m.label for m in at.metric)
    text = " ".join(m.value for m in at.markdown)
    assert "Simulated" in text


def test_video_lab_upload_prompt_without_file():
    at = _page("12_video_biomechanics_lab.py", vb_src="Upload a video")
    assert not at.exception and not at.metric


def test_sensor_hub_renders():
    at = _page("13_sensor_hub.py")
    assert not at.exception, at.exception
    df = at.dataframe[0].value
    assert set(df["Slot"]) == {s.key for s in R.SLOTS}
