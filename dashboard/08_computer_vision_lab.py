"""Computer Vision Lab: status panel, upload, detection + tracking, team identification, pitch mapping,
outputs, and the simulated sensor-fusion demo. The model is loaded only when the user starts processing."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from analytics import fusion
from analytics.heatmap_engine import binned_heatmap
from computer_vision import model_loader as ml
from computer_vision.ball_detection import BALL_NOTE, best_ball_per_frame, detection_rate
from computer_vision.pitch_mapping import TEMPLATES, add_pitch_coords, compute_homography, track_kinematics
from config.settings import SETTINGS
from core import state
from visualizations import heatmaps as hv
from visualizations import tactical_visualizations as tv
from visualizations.theme import SEQUENTIAL, style

CV = SETTINGS.cv


@st.cache_resource(show_spinner="Loading detection model...")
def _model(weights: str | None):
    return ml.load_model(weights)


def status_panel(custom: str | None):
    s = ml.backend_status(custom)
    c = st.columns(3)
    c[0].metric("ultralytics", f"available {s.ultralytics_version}" if s.ultralytics else "not available")
    c[1].metric("OpenCV", "available" if s.cv2 else "not available")
    c[2].metric("Weights", "found locally" if s.weights_found else ("custom path missing" if custom else "auto-download"))
    (st.success if s.ultralytics and (s.weights_found or not custom) else st.warning)(s.message)
    return s


def video_lab():
    st.markdown("#### 1. Status")
    with st.expander("Model settings", expanded=False):
        custom = st.text_input("Custom model path (e.g. a football-specific YOLO model)", key="cv_custom").strip() or None
        up = st.file_uploader("Or upload a .pt weights file", type=["pt"], key="cv_wup")
        if up is not None:
            wp = Path(tempfile.gettempdir()) / f"fi_weights_{up.name}"
            wp.write_bytes(up.getvalue())
            custom = str(wp)
        ball_class = st.number_input("Ball class index", 0, 999, CV.ball_class, key="cv_ballcls")
        st.caption(BALL_NOTE)
    s = status_panel(custom)

    st.markdown("#### 2. Upload video")
    vid = st.file_uploader(f"Video (mp4 / mov / avi, max {CV.max_upload_mb} MB; processing is capped at "
                           f"{CV.max_video_seconds} s)", type=["mp4", "mov", "avi"], key="cv_video")
    if vid is None:
        st.info("Upload a short broadcast or tactical-camera clip to run detection and tracking. Until then, the "
                "fusion demo below shows the video-vs-GNSS comparison on simulated data.")
        return
    if vid.size > CV.max_upload_mb * 1e6:
        st.error(f"The file is {vid.size / 1e6:.0f} MB; the limit is {CV.max_upload_mb} MB.")
        return
    from computer_vision.video_io import video_info
    path = Path(tempfile.gettempdir()) / f"fi_upload_{abs(hash((vid.name, vid.size)))}{Path(vid.name).suffix}"
    if not path.exists():
        path.write_bytes(vid.getvalue())
    try:
        info = video_info(path)
    except Exception as exc:
        st.error(f"The video could not be opened: {exc}")
        return
    st.caption(f"{info.width} x {info.height} px, {info.fps:.1f} fps, {info.duration_s:.1f} s")
    c = st.columns(4)
    max_end = max(min(info.duration_s, CV.max_video_seconds), 0.1)
    rng = c[0].slider("Frame range (s)", 0.0, float(round(info.duration_s, 1)), (0.0, float(round(max_end, 1))), 0.1, key="cv_rng")
    stride = c[1].number_input("Frame stride", 1, 30, CV.frame_stride, key="cv_stride")
    conf = c[2].slider("Confidence", 0.05, 0.9, CV.confidence, 0.05, key="cv_conf")
    long_side = c[3].select_slider("Resize long side (px)", [480, 640, 960, 1280], CV.resize_long_side, key="cv_resize")
    if rng[1] - rng[0] > CV.max_video_seconds:
        st.warning(f"Range trimmed to {CV.max_video_seconds // 60} minutes. For a whole match use the Team Match Lab page, "
                   "which processes any length in the background.")
        rng = (rng[0], rng[0] + CV.max_video_seconds)
    need = (rng[1] - rng[0]) * info.fps / max(int(stride), 1)
    if need > CV.max_processed_frames:
        stride = int(np.ceil((rng[1] - rng[0]) * info.fps / CV.max_processed_frames))
        st.caption(f"Stride raised to {stride} so that at most {CV.max_processed_frames} frames are processed "
                   f"(about {info.fps / stride:.1f} analysed frames per second).")

    if st.button("Run detection and tracking", type="primary", disabled=not s.ultralytics, key="cv_run"):
        from computer_vision.pipeline import CVConfig, process_video
        try:
            model = _model(s.weights_path or custom)
        except ml.CVUnavailable as exc:
            st.error(str(exc))
            return
        bar = st.progress(0.0, text="Starting")
        cfg = CVConfig(start_s=rng[0], end_s=rng[1], stride=int(stride), long_side=int(long_side), conf=float(conf),
                       ball_class=int(ball_class), max_frames=CV.max_processed_frames)
        try:
            res = process_video(str(path), model, cfg, lambda p, m: bar.progress(p, text=m))
        except Exception as exc:
            st.error(f"Processing failed: {exc}")
            return
        bar.empty()
        st.session_state["cv_result"] = res
        st.session_state.pop("cv_H", None)
    res = st.session_state.get("cv_result")
    if res is None:
        return
    outputs(res, int(ball_class))


def outputs(res, ball_class: int):
    from computer_vision.pipeline import tracks_with_teams
    from computer_vision.player_tracking import track_summary
    det = res.detections
    st.markdown("#### 3. Detection and tracking")
    c = st.columns(4)
    c[0].metric("Frames processed", res.n_frames)
    c[1].metric("Person tracks", int(det.loc[det["cls"] == 0, "track_id"].nunique()))
    c[2].metric("Ball detected in", f"{detection_rate(det, res.n_frames, ball_class) * 100:.0f}% of frames")
    c[3].metric("Tracker", "ByteTrack" if res.tracker == "bytetrack" else "IoU fallback")
    st.caption(BALL_NOTE)
    st.image(res.gallery, width=300, caption=[f"frame {i}" for i in range(len(res.gallery))])
    if st.button("Encode annotated clip", key="cv_clip"):
        from computer_vision.video_io import write_clip
        out = write_clip(res.annotated, res.fps / max(res.stride, 1), Path(tempfile.gettempdir()) / "fi_annotated.mp4")
        if out:
            st.video(out)
            st.download_button("Download annotated clip", Path(out).read_bytes(), "annotated.mp4", "video/mp4")
        else:
            st.warning("No video encoder available; the frame gallery is shown instead.")

    st.markdown("#### 4. Team identification")
    st.caption("k-means (k = 3) on HSV histograms of the upper-torso crop: the two largest clusters are teams, the "
               "smallest is the outlier cluster (referees / goalkeepers). Relabel below if needed.")
    teams = res.teams.copy()
    if len(teams):
        cols = st.columns(max(teams["cluster"].nunique(), 1))
        for col, (cl, g) in zip(cols, teams.groupby("cluster")):
            col.markdown(f"<div class='fi-card'><span style='display:inline-block;width:18px;height:18px;"
                         f"background:{g['colour'].iloc[0]};border-radius:3px'></span> cluster {cl}: "
                         f"<b>{g['label'].iloc[0]}</b> ({len(g)} tracks)</div>", unsafe_allow_html=True)
        edited = st.data_editor(teams[["track_id", "cluster", "label"]], hide_index=True, key="cv_teams",
                                column_config={"label": st.column_config.SelectboxColumn(
                                    options=["Team A", "Team B", "Other", "Unassigned"])})
        relabel = dict(zip(edited["track_id"].astype(int), edited["label"]))
    else:
        relabel = {}
    tracks = tracks_with_teams(res, relabel)

    st.markdown("#### 5. Pitch mapping")
    tmpl = st.selectbox("Calibration template", ["Custom points"] + list(TEMPLATES), key="cv_tmpl")
    if tmpl == "Custom points":
        base = pd.DataFrame({"label": [f"P{i + 1}" for i in range(4)], "pixel_x": [np.nan] * 4, "pixel_y": [np.nan] * 4,
                             "pitch_x": [np.nan] * 4, "pitch_y": [np.nan] * 4})
    else:
        base = pd.DataFrame([{"label": n, "pixel_x": np.nan, "pixel_y": np.nan, "pitch_x": x, "pitch_y": y}
                             for n, x, y in TEMPLATES[tmpl]])
    st.caption(f"Enter pixel coordinates in the original video frame ({res.frame_size[0]} x {res.frame_size[1]} px) "
               "for at least 4 landmarks; pitch coordinates in metres (105 x 68, origin bottom-left).")
    pts = st.data_editor(base, num_rows="dynamic", hide_index=True, key=f"cv_pts_{tmpl}")
    ok = pts.dropna()
    if st.button("Compute homography", disabled=len(ok) < 4, key="cv_h"):
        try:
            H, err = compute_homography(ok[["pixel_x", "pixel_y"]].to_numpy(), ok[["pitch_x", "pitch_y"]].to_numpy())
            st.session_state["cv_H"] = (H, err)
        except Exception as exc:
            st.error(str(exc))
    Herr = st.session_state.get("cv_H")

    st.markdown("#### 6. Outputs")
    if Herr is None:
        st.info("Not calibrated: outputs below are in pixel space (processed-frame pixels) and are labelled as such. "
                "Distances and speeds need a homography.")
        p = tracks.assign(fx=(tracks["x1"] + tracks["x2"]) / 2, fy=tracks["y2"])
        import plotly.graph_objects as go
        fig = go.Figure(go.Histogram2d(x=p["fx"], y=p["fy"], nbinsx=32, nbinsy=18, colorscale=SEQUENTIAL))
        fig.update_yaxes(autorange="reversed", title="pixel y")
        fig.update_xaxes(title="pixel x")
        st.plotly_chart(style(fig, "Video-derived heatmap (pixel space, uncalibrated)", 380), width="stretch")
        out = tracks
    else:
        H, err = Herr
        st.success(f"Homography computed; mean reprojection error {err:.2f} m on the calibration points.")
        out = add_pitch_coords(tracks, H, res.scale)
        inside = out[(out["pitch_x"].between(-5, 110)) & (out["pitch_y"].between(-5, 73))]
        st.plotly_chart(hv.heatmap_on_pitch(binned_heatmap(inside["pitch_x"], inside["pitch_y"], 21, 14, 0.6),
                                            "Video-derived heatmap (calibrated)"), width="stretch")
        kin = track_kinematics(out)
        if len(kin):
            kin = kin.merge(out.drop_duplicates("track_id")[["track_id", "label"]], on="track_id", how="left")
            st.dataframe(kin.round(2), hide_index=True, width="stretch")
            st.caption("Per-track distance and speed from smoothed, calibrated foot positions. Accuracy depends on "
                       "calibration quality, camera motion and track continuity.")
    out = out.assign(provenance="video_derived")
    st.dataframe(track_summary(out).merge(out.drop_duplicates("track_id")[["track_id", "label"]], on="track_id"),
                 hide_index=True, width="stretch")
    st.download_button("Download tracks CSV", out.to_csv(index=False).encode(), "video_tracks.csv", "text/csv")
    ball = best_ball_per_frame(res.detections, ball_class)
    if len(ball):
        st.download_button("Download ball detections CSV", ball.to_csv(index=False).encode(), "video_ball.csv", "text/csv")
    state.provenance("video_derived")


def fusion_demo(b):
    st.info(fusion.FUSION_NOTE)
    T = state.thresholds()["fusion"]
    fd = b.fusion_demo
    if fd.empty:
        st.info("No fusion demo data in this dataset.")
        return
    c = st.columns(3)
    sg = c[0].slider("GNSS sigma (m)", 0.1, 2.0, float(T["gnss_sigma_m"]), 0.1, key="fu_sg")
    sv = c[1].slider("Video sigma (m)", 0.2, 4.0, float(T["video_sigma_m"]), 0.1, key="fu_sv")
    q = c[2].slider("Process noise", 0.1, 3.0, float(T["process_noise"]), 0.1, key="fu_q")
    res = fusion.run_demo(fd, sg, sv, q)
    c = st.columns(5)
    c[0].metric("Estimated video lag", f"{res['lag_s']:.0f} s")
    c[1].metric("RMSE GNSS", f"{res['rmse']['gnss_only']:.2f} m")
    c[2].metric("RMSE video (unaligned)", f"{res['rmse']['video_unaligned']:.2f} m")
    c[3].metric("RMSE video (aligned)", f"{res['rmse']['video_aligned']:.2f} m")
    c[4].metric("RMSE fused", f"{res['rmse']['fused']:.2f} m")
    st.caption(f"Player {fd['player_id'].iloc[0]}, {len(fd)} s; video dropouts {res['video_dropout_pct']:.0f}%. "
               "Alignment by cross-correlation of speed; constant-velocity Kalman filter.")
    c1, c2 = st.columns(2)
    c1.plotly_chart(tv.fusion_chart(res), width="stretch")
    c2.plotly_chart(tv.fusion_error_chart(res), width="stretch")
    state.provenance("simulated", "algorithmic_estimate")


def body(b, f):
    t1, t2 = st.tabs(["Video analysis", "Sensor-fusion demo (simulated)"])
    with t1:
        video_lab()
    with t2:
        fusion_demo(b)


state.page("Computer Vision Lab", body, "Detection, tracking, team identification and pitch mapping on uploaded video")
