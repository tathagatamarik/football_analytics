"""Video Biomechanics Lab: upload a phone video (or run a simulated demo) and get 2D joint angles, key frames,
metrics against coaching reference bands, and coaching recommendations. Needs no wearable sensors.

This page is also what the Android app opens (app URL with ?mode=mobile), so the layout is a single column that works on
a phone screen."""
from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import state
from video_biomech import analysis as sport
from video_biomech import kinematics as kmod
from video_biomech import pose as pmod
from video_biomech import stream as smod
from video_biomech.demo_motion import as_result
from video_biomech.findings import VIDEO_DISCLAIMER, confidence_label, overall_score, to_frame
from video_biomech.render import draw_skeleton
from visualizations.theme import style

FPS_DEMO = 30.0
MAX_CLIP_S = 60.0          # one movement per clip; whole matches go to the match pages
COLORS = {"within": "#3FB8AF", "below": "#E69F00", "above": "#E69F00", "info": "#56B4E9", "not measured": "#8B949E"}
WORDS = {"within": "In band", "below": "Below band", "above": "Above band", "info": "Report only",
         "not measured": "Not measured"}
SOURCES = ["Demo: good technique (simulated)", "Demo: needs work (simulated)", "Upload a video",
           "Live camera stream (RTSP / HTTP URL)"]


@st.cache_resource(show_spinner="Loading pose model (first run downloads about 6 MB)...")
def _pose_model():
    return pmod.load_pose_model()


@st.cache_data(show_spinner="Estimating pose frame by frame...", max_entries=4)
def _pose_from_video(data: bytes, suffix: str, start_s: float, end_s: float):
    path = Path(tempfile.gettempdir()) / f"vb_{hashlib.sha1(data).hexdigest()[:12]}{suffix}"
    if not path.exists():
        path.write_bytes(data)
    res = pmod.extract_from_video(path, _pose_model(), start_s, end_s, stride=1, long_side=640,
                                  max_frames=int(MAX_CLIP_S * 60))
    return res, str(path)


def _duration(up) -> float:
    """Length in seconds of an uploaded video (written once to a temporary file)."""
    import cv2
    data = up.getvalue()
    path = Path(tempfile.gettempdir()) / f"vb_{hashlib.sha1(data).hexdigest()[:12]}{Path(up.name).suffix.lower() or '.mp4'}"
    if not path.exists():
        path.write_bytes(data)
    cap = cv2.VideoCapture(str(path))
    fps, n = cap.get(cv2.CAP_PROP_FPS) or 30.0, cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return float(n / fps) if n > 0 else 60.0


def finding_card(f) -> None:
    col = COLORS.get(f.status, "#8B949E")
    val = "n/a" if not np.isfinite(f.value) else f"{f.value:,.2f} {f.unit}"
    body = f"<b>{f.label}</b>: {val} &nbsp; <span style='color:{col};font-weight:600'>{WORDS[f.status]}</span>"
    body += f"<br><span style='color:#8B949E'>Reference: {f.band} | confidence {confidence_label(f.confidence)} " \
            f"({f.confidence:.2f}) | camera: {f.view}</span>"
    if f.cue:
        body += f"<br><b>Coaching cue.</b> {f.cue}"
    if f.drill:
        body += f"<br><b>Drill.</b> {f.drill}"
    if f.why:
        body += f"<br><span style='color:#B8C0CC'><b>Why it matters.</b> {f.why}</span>"
    st.markdown(f"<div class='fi-card' style='border-left:4px solid {col}'>{body}</div>", unsafe_allow_html=True)


def angle_chart(kin: pd.DataFrame, cols: list[str], events: dict) -> go.Figure:
    fig = go.Figure()
    for c in cols:
        if c in kin:
            fig.add_trace(go.Scatter(x=kin["t"], y=kin[c], mode="lines", name=c.replace("_", " ")))
    for name, i in events.items():
        if i is not None and 0 <= i < len(kin):
            fig.add_vline(x=float(kin["t"].iloc[i]), line_dash="dot", line_color="#8B949E")
            fig.add_annotation(x=float(kin["t"].iloc[i]), y=1.0, yref="paper", text=name, showarrow=False,
                               font=dict(size=10), yanchor="bottom")
    style(fig, height=330)
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
                      margin=dict(t=40, b=60), xaxis_title="time (s)")
    return fig


def text_report(movement, findings, events, source: str) -> str:
    lines = [f"Video biomechanics report: {movement.label} ({sport.SPORT})", f"Source: {source}", "",
             VIDEO_DISCLAIMER, ""]
    for f in findings:
        v = "n/a" if not np.isfinite(f.value) else f"{f.value:,.2f} {f.unit}"
        lines.append(f"- {f.label}: {v} [{WORDS[f.status]}; reference {f.band}; confidence "
                     f"{confidence_label(f.confidence)}]")
        if f.cue:
            lines.append(f"  Cue: {f.cue}")
        if f.drill:
            lines.append(f"  Drill: {f.drill}")
    lines += ["", "Key frames: " + ", ".join(f"{k} at frame {v}" for k, v in events.items())]
    return "\n".join(lines)


def main() -> None:
    st.title("Video Biomechanics Lab")
    st.caption("Phone video in, joint angles, key frames and coaching recommendations out. No wearable sensors "
               "needed. Film one movement per clip.")
    keys = list(sport.MOVEMENTS)
    mkey = st.selectbox("Movement", keys, format_func=lambda k: sport.MOVEMENTS[k].label, key="vb_move")
    mv = sport.MOVEMENTS[mkey]
    st.info(f"Camera set-up: {mv.camera}")
    c1, c2 = st.columns(2)
    side = c1.radio(sport.SIDE_LABEL, ["right", "left"], horizontal=True, key="vb_side")
    height_cm = c2.number_input("Athlete height (cm, 0 = unknown)", 0, 230, 175, key="vb_h")
    stature = height_cm / 100 if height_cm else None
    src = st.radio("Source", SOURCES, key="vb_src")

    video_path = None
    if src == "Upload a video":
        up = st.file_uploader("Video (mp4 / mov / avi), any length; up to 60 s of it is analysed.",
                              type=["mp4", "mov", "avi", "m4v"], key="vb_up")
        if up is None:
            st.caption("On the Android app this opens the phone gallery or camera.")
            state.provenance("video_derived", note="Pose: YOLO pose (17 keypoints), 2D, single camera.")
            return
        dur = _duration(up)
        st.caption(f"Video length {dur:.0f} s. Pick the part with the movement (up to {MAX_CLIP_S:.0f} s). One "
                   "movement is analysed per clip; for a whole match use the match analysis page.")
        t0, t1 = st.slider("Part of the clip to analyse (s)", 0.0, max(dur, 1.0), (0.0, min(dur, 8.0)), 0.5, key="vb_trim")
        if t1 - t0 > MAX_CLIP_S:
            t1 = t0 + MAX_CLIP_S
            st.caption(f"Trimmed to {t0:.1f}-{t1:.1f} s.")
        sig = f"{hashlib.sha1(up.getvalue()).hexdigest()}|{t0}|{t1}"
        clicked = st.button("Analyse video", type="primary", key="vb_go")
        if not clicked and st.session_state.get("vb_done") != sig:
            return
        try:
            res, video_path = _pose_from_video(up.getvalue(), Path(up.name).suffix.lower() or ".mp4", t0, t1)
        except pmod.PoseUnavailable as exc:
            st.error(f"The pose model could not be loaded: {exc}. The demo sources still work.")
            return
        except Exception as exc:  # unreadable video etc.
            st.error(f"The video could not be processed: {exc}")
            return
        st.session_state["vb_done"] = sig  # keep results on screen when other widgets change
        kinds = ("video_derived", "algorithmic_estimate")
    elif src.startswith("Live camera stream"):
        st.caption("IP camera: rtsp://USER:PASS@CAMERA-IP:554/stream1. Action camera (GoPro / DJI): live-stream RTMP to "
                   "MediaMTX on a laptop, then use rtsp://LAPTOP-IP:8554/live. Old phone: the RTSP address its IP-camera "
                   "app shows. The server running this app must be on the same network as the camera.")
        url = st.text_input("Stream URL", key="vb_url",
                            placeholder="rtsp://192.168.1.20:554/stream1")
        s1, s2 = st.columns(2)
        secs = s1.slider("Seconds to capture", 2.0, MAX_CLIP_S, 6.0, 0.5, key="vb_secs")
        tcp = s2.checkbox("RTSP over TCP", True, key="vb_tcp")
        if st.button("Capture and analyse", type="primary", key="vb_cap"):
            try:
                with st.spinner(f"Capturing {secs:.1f} s from the stream..."):
                    path, _, n = smod.capture_clip(url, secs, tcp=tcp)
                st.session_state["vb_stream_clip"] = str(path)
                st.caption(f"Captured {n} frames.")
            except smod.StreamUnavailable as exc:
                st.error(str(exc))
                return
        clip = st.session_state.get("vb_stream_clip")
        if not clip or not Path(clip).exists():
            state.provenance("video_derived", note="Pose: YOLO pose (17 keypoints), 2D, single camera.")
            return
        try:
            res, video_path = _pose_from_video(Path(clip).read_bytes(), ".mp4", 0.0, MAX_CLIP_S)
        except pmod.PoseUnavailable as exc:
            st.error(f"The pose model could not be loaded: {exc}. The demo sources still work.")
            return
        except Exception as exc:
            st.error(f"The captured clip could not be processed: {exc}")
            return
        kinds = ("video_derived", "algorithmic_estimate")
    else:
        quality = "good" if src.startswith("Demo: good") else "needs_work"
        res = as_result(mv.demo(quality, FPS_DEMO), FPS_DEMO)
        kinds = ("simulated", "algorithmic_estimate")

    if res.frames_with_person < 5:
        st.warning("No athlete was found in enough frames. Check that the whole body is in view and well lit.")
        return
    kin = kmod.compute(res.table, res.fps, stature)
    findings, events = mv.analyze(res.table, kin, side)
    if not findings:
        st.warning("The key moment of the movement could not be found in this clip. Try trimming to one repetition.")
        return

    score = overall_score(findings)
    needs = [f for f in findings if f.needs_work]
    m = st.columns(3)
    m[0].metric("Metrics in band", "n/a" if not np.isfinite(score) else f"{score:.0f} %")
    m[1].metric("Points to work on", len(needs))
    m[2].metric("Athlete found in", f"{res.detection_rate * 100:.0f} % of frames")
    state.provenance(*kinds, note=f"{res.frames_processed} frames at {res.fps:.0f} fps. " +
                     ("Demo pose is simulated, not from a camera." if res.source == "demo" else
                      "2D pose from one camera."))

    st.markdown("#### Recommendations")
    if not needs:
        st.success("All banded metrics are inside the reference ranges. Keep filming the same movement to track "
                   "consistency, for example late in a session.")
    for f in sorted(findings, key=lambda x: (not x.needs_work, x.status == "info")):
        finding_card(f)

    st.markdown("#### Key frames")
    cols = st.columns(max(1, len(events)))
    for (name, i), col in zip(events.items(), cols):
        if i is None:
            continue
        frame = pmod.grab_frame(video_path, int(res.table["frame"].iloc[i])) if video_path else None
        img = draw_skeleton(frame, res.table.iloc[i], res.width, res.height, label=name)
        col.image(img, caption=f"{name} (t = {res.table['t'].iloc[i]:.2f} s)", width="stretch")

    st.markdown("#### Joint angles over time")
    f_side = "l" if side == "right" else "r"
    s_side = "r" if side == "right" else "l"
    chart_cols = [c.format(s=s_side, f=f_side) for c in sport.CHARTS.get(mkey, [])]
    st.plotly_chart(angle_chart(kin, chart_cols, events), width="stretch", key="vb_chart")

    st.markdown("#### Download")
    d1, d2, d3 = st.columns(3)
    d1.download_button("Findings (CSV)", to_frame(findings).to_csv(index=False).encode("utf-8"),
                       file_name=f"{mkey}_findings.csv", mime="text/csv", key="vb_dl1")
    d2.download_button("Angles per frame (CSV)", kin.to_csv(index=False).encode("utf-8"),
                       file_name=f"{mkey}_angles.csv", mime="text/csv", key="vb_dl2")
    d3.download_button("Text report", text_report(mv, findings, events, src).encode("utf-8"),
                       file_name=f"{mkey}_report.txt", mime="text/plain", key="vb_dl3")
    st.caption(VIDEO_DISCLAIMER)


main()
