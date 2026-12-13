"""Team Match Lab: whole-team analysis from one fixed match camera.

Steps: choose a source, mark pitch points (calibration), detect and track every player and the ball, check the teams,
then read the coach summary, the on-ball analysis (passes, shots, xG, xT, xA, pass networks), team shape and running,
and tag events and cut clips. Videos longer than 10 minutes are processed in the background on this laptop, in
5-minute chunks that survive a restart; a match can be built from several files (halves or 15-minute parts).
"""
from __future__ import annotations

import base64
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from match_analysis import events as ev
from match_analysis import jobs
from match_analysis import report as rp
from match_analysis import store
from match_analysis import xmodels as xm
from match_analysis.insights import GLOSSARY
from match_analysis.calibration import PitchSpec, draw_overlay, fit, landmarks, residuals
from match_analysis.pipeline import MatchConfig, build_tracks, detect_frames, detect_match, split_detections

K = "tm_"
SOURCES = ["Demo match (synthetic, 3 min)", "Video file on this computer", "Upload a video (up to 4 GB)",
           "Open a processed match"]
DEMO_S = 180.0
IN_PAGE_MAX_MIN = 10.0
GRID_PX = 12


def ss(key, default=None):
    return st.session_state.get(K + key, default)


def put(key, value):
    st.session_state[K + key] = value


# ---------- sources ----------

@st.cache_resource(show_spinner="Building the synthetic match (about 5 s)...")
def demo_match():
    from match_analysis.synthetic import make_match
    return make_match(DEMO_S, 5.0)


def video_frame(path: str, t: float) -> np.ndarray | None:
    import cv2
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, f = cap.read()
    cap.release()
    return f if ok else None


def frame_at(t: float) -> np.ndarray | None:
    if ss("kind") == "demo":
        m = demo_match()
        return m.frames[int(np.argmin(np.abs(m.times - t)))]
    meta = ss("meta") or {}
    if jobs.parts(meta) and len(jobs.parts(meta)) > 1:
        hit = jobs.part_at(meta, t)
        return video_frame(hit[0], hit[1]) if hit and Path(hit[0]).exists() else None
    return video_frame(ss("video"), t - float(ss("offset", 0.0))) if ss("video") else None


def frames_between(t0: float, t1: float, fps_out: float):
    """(index, t, frame) between t0 and t1 at about fps_out."""
    if ss("kind") == "demo":
        m = demo_match()
        for i, t in enumerate(m.times):
            if t0 <= t <= t1:
                yield i, float(t), m.frames[i]
        return
    from computer_vision.video_io import iter_frames, video_info
    meta = ss("meta") or {}
    path, off = ss("video"), float(ss("offset", 0.0))
    if jobs.parts(meta) and len(jobs.parts(meta)) > 1:
        hit = jobs.part_at(meta, t0)
        if not hit or not Path(hit[0]).exists():
            return
        path, off = hit[0], t0 - hit[1]
    info = video_info(path)
    stride = max(1, int(round(info.fps / fps_out)))
    for i, t, f in iter_frames(path, t0 - off, t1 - off, stride, long_side=None, max_frames=100000):
        yield i, t + off, f


def jpeg_uri(img: np.ndarray, quality: int = 80) -> str:
    import cv2
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def rgb(img: np.ndarray) -> np.ndarray:
    return img[:, :, ::-1]


def source_step() -> None:
    src = st.radio("Source", SOURCES, key=K + "src", horizontal=False)
    if src == SOURCES[0]:
        m = demo_match()
        if ss("kind") != "demo":
            put("kind", "demo")
            put("video", None)
            put("duration", float(m.times[-1]))
            put("frame_size", (m.frames[0].shape[1], m.frames[0].shape[0]))
            put("points", dict(m.marked))
            put("spec", m.spec)
            put("cal", None)
            put("det", None)
            put("tracks", None)
            put("meta", None)
            put("offset", 0.0)
            put("onball_fix", None)
        st.caption("Simulated 11 v 11 in a 4-4-2 with a referee, filmed from an elevated camera on the halfway line. "
                   "Players pass, dribble, shoot and tackle; the true positions and events are known, so the page also "
                   "reports how accurate tracking and event detection were. Real footage is harder, so treat the demo "
                   "accuracy as an upper bound.")
    elif src == SOURCES[1]:
        p = st.text_input("Full path of the match video", key=K + "path",
                          placeholder="D:/matches/2026-12-14_u17_v_city.mp4").strip().strip('"')
        if p:
            set_video(p)
    elif src == SOURCES[2]:
        st.caption("For a full match, 'Video file on this computer' is faster (nothing is copied). Uploading also works "
                   "for 15-minute parts: process each one and add it to the same match in step 3.")
        up = st.file_uploader("Video (mp4 / mov / avi / mkv)", type=["mp4", "mov", "avi", "mkv", "m4v"], key=K + "up")
        if up is not None:
            path = Path(tempfile.gettempdir()) / f"tm_{abs(hash((up.name, up.size)))}{Path(up.name).suffix}"
            if not path.exists():
                with open(path, "wb") as fh:                 # copy in blocks, not all at once in memory
                    up.seek(0)
                    while True:
                        block = up.read(64 * 1024 * 1024)
                        if not block:
                            break
                        fh.write(block)
            set_video(str(path))
    else:
        running = [f for f in store.list_folders() if jobs.is_running(f)]
        for f in running:
            pr = jobs.read_progress(f)
            st.info(f"Still processing {f.name} ({pr.get('part', '')}): {pr.get('done_min', 0):.1f} of "
                    f"{pr.get('total_min', 0):.1f} min. See step 3 for progress.")
        projects = store.list_projects()
        if not projects:
            st.info("No processed matches yet. Process a video in step 3 or save a processed segment.")
            return
        pick = st.selectbox("Processed match", projects, format_func=lambda p: p.name, key=K + "proj")
        if st.button("Open", key=K + "open"):
            open_project(pick)
            pr = store.load(pick)
            nparts = len(jobs.parts(pr.meta))
            st.success(f"Opened {pick.name}: {len(pr.detections):,} detections"
                       + (f" from {nparts} parts." if nparts > 1 else "."))
            if ss("kind") == "video" and not ss("video"):
                st.warning("The original video was not found at its saved path, so frames and clips are not available. "
                           "The report still works.")


def set_video(path: str) -> None:
    from computer_vision.video_io import video_info
    if not Path(path).is_file():
        st.error("File not found. Check the path (copy it from File Explorer with Shift + right-click, Copy as path).")
        return
    try:
        info = video_info(path)
    except Exception as exc:
        st.error(f"The video could not be opened: {exc}")
        return
    if ss("video") != path:
        put("kind", "video")
        put("video", path)
        put("duration", info.duration_s)
        put("frame_size", (info.width, info.height))
        put("points", {})
        put("cal", None)
        put("det", None)
        put("tracks", None)
        put("meta", None)
        put("offset", 0.0)
        put("onball_fix", None)
    st.caption(f"{info.width} x {info.height} px, {info.fps:.1f} fps, {info.duration_s / 60:.1f} min")


# ---------- calibration ----------

def _selected_pixel(state) -> tuple[float, float] | None:
    """Centre of the dragged box (sub-pixel), or the mean of the selected grid points if no box is reported."""
    sel = (state or {}).get("selection", {}) if isinstance(state, dict) else getattr(state, "selection", {}) or {}
    boxes = sel.get("box", []) if isinstance(sel, dict) else []
    if boxes:
        bx = boxes[-1]
        return float(np.mean(bx["x"])), float(np.mean(bx["y"]))
    pts = [q for q in (sel.get("points", []) if isinstance(sel, dict) else []) if q.get("curve_number", 1) == 1]
    if pts:
        return float(np.mean([q["x"] for q in pts])), float(np.mean([q["y"] for q in pts]))
    return None


def _on_click():
    px = _selected_pixel(st.session_state.get(K + "clickfig"))
    name = st.session_state.get(K + "lm")
    if px is None or not name:
        return
    marked = dict(ss("points", {}))
    marked[name] = (round(px[0], 1), round(px[1], 1))
    put("points", marked)
    order = st.session_state.get(K + "lm_order", [])
    if name in order:
        nxt = [n for n in order[order.index(name) + 1:] + order[:order.index(name)] if n not in marked]
        if nxt:
            st.session_state[K + "lm"] = nxt[0]


def click_figure(img: np.ndarray, marked: dict, cal=None) -> go.Figure:
    h, w = img.shape[:2]
    shown = draw_overlay(img, cal) if cal is not None else img
    fig = go.Figure(go.Image(source=jpeg_uri(shown), hoverinfo="skip"))
    xs, ys = np.meshgrid(np.arange(0, w, GRID_PX), np.arange(0, h, GRID_PX))
    fig.add_scatter(x=xs.ravel(), y=ys.ravel(), mode="markers", marker=dict(size=GRID_PX, opacity=0.01),
                      hovertemplate="x %{x}, y %{y}<extra></extra>", showlegend=False)
    if marked:
        names = list(marked)
        fig.add_scatter(x=[marked[n][0] for n in names], y=[marked[n][1] for n in names], mode="markers+text",
                        text=[str(i + 1) for i in range(len(names))], textposition="top right",
                        textfont=dict(color="#FFD400", size=13), marker=dict(color="#FF3B30", size=9, symbol="x"),
                        hovertext=names, hoverinfo="text", showlegend=False)
    # constrain="domain": on a narrow screen the plot area shrinks instead of the range being cut, so the whole
    # frame (both goals) always stays visible
    fig.update_xaxes(visible=False, range=[0, w], constrain="domain")
    fig.update_yaxes(visible=False, range=[h, 0], scaleanchor="x", constrain="domain")
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=int(min(640, 900 * h / w)), dragmode="select",
                      clickmode="event+select", selectdirection="any", newselection=dict(line=dict(color="#FFD400")))
    return fig


def calibration_step() -> None:
    if not ss("kind"):
        st.info("Choose a source first.")
        return
    c = st.columns(3)
    spec0 = ss("spec") or PitchSpec()
    length = c[0].number_input("Pitch length (m)", 50.0, 120.0, float(spec0.length), 0.5, key=K + "len")
    width = c[1].number_input("Pitch width (m)", 30.0, 90.0, float(spec0.width), 0.5, key=K + "wid")
    spec = PitchSpec(length, width)
    if spec != ss("spec"):
        put("spec", spec)
        put("cal", None)
    dur = float(ss("duration") or 0)
    t = c[2].slider("Frame (s)", 0.0, max(dur, 0.1), min(5.0, dur), 0.5, key=K + "ft")
    img = frame_at(t)
    if img is None:
        st.warning("No frame available (the video file was not found).")
        return
    lm = landmarks(spec)
    order = list(lm)
    st.session_state[K + "lm_order"] = order
    st.markdown("**Mark at least 4 points spread over the pitch** (corners and the halfway line ends work best). "
                "Pick a point in the list, then drag a small box centred on it in the frame (the box centre is "
                "used); the list moves to the next point. Use the "
                "table to fine-tune by pixel. Points on the far side matter most for accuracy.")
    if K + "lm" not in st.session_state:
        st.session_state[K + "lm"] = order[0]
    st.selectbox("Point to mark next", order, key=K + "lm")
    marked = ss("points", {})
    st.plotly_chart(click_figure(img, marked, ss("cal")), key=K + "clickfig", on_select=_on_click,
                    selection_mode=("points", "box"), config={"displayModeBar": False, "scrollZoom": False},
                    width="stretch")
    tbl = pd.DataFrame([{"point": n, "x_px": v[0], "y_px": v[1]} for n, v in marked.items()],
                       columns=["point", "x_px", "y_px"])
    edited = st.data_editor(tbl, num_rows="dynamic", key=K + "pts_tbl", width="stretch",
                            column_config={"point": st.column_config.SelectboxColumn("Point", options=order, required=True)})
    b = st.columns(3)
    if b[0].button("Fit calibration", type="primary", key=K + "fit"):
        pts = {r["point"]: (float(r["x_px"]), float(r["y_px"])) for _, r in edited.dropna().iterrows()}
        try:
            cal = fit(pts, spec)
            put("points", pts)
            put("cal", cal)
            put("det", None)
            put("tracks", None)
            fitted = True
        except ValueError as exc:
            fitted = False
            put("cal", None)
            st.error(str(exc))
        if fitted:
            st.rerun()                     # redraw the frame with the projected pitch lines
    if b[1].button("Clear points", key=K + "clear"):
        put("points", {})
        put("cal", None)
        st.session_state.pop(K + "lm", None)
        st.rerun()
    cal = ss("cal")
    if cal is not None:
        err = cal.error_m
        msg = f"Calibration fitted from {len(cal.points)} points. Mean error at the marked points {err:.2f} m."
        (st.success if err < 1.0 else st.warning)(msg + ("" if err < 1.0 else " Above 1 m: re-mark the points, "
                                                      "ideally with more than 4."))
        if len(cal.points) == 4:
            st.info("With exactly 4 points the fit is always exact, so the error above cannot reveal a misplaced "
                    "point. Mark a 5th point (for example the centre spot or a halfway line end) to check it.")
        else:
            res = residuals(cal)
            worst = max(res, key=res.get)
            st.caption("Error at each point: " + ", ".join(f"{n} {v:.2f} m" for n, v in res.items()) +
                       (f". Re-mark {worst} first." if res[worst] > 1.5 else "."))
        st.caption("The yellow lines are the pitch markings projected from the calibration. They should sit on the real "
                   "lines; if they drift at the edges, the lens bends lines (wide action cameras), so mark points "
                   "near the area you care about or turn on the camera's lens correction.")
        b[2].download_button("Download calibration.json", store.calibration_to_json(cal, ss("video") or "",
                             ss("frame_size")), "calibration.json", "application/json", key=K + "caldl")


# ---------- processing ----------

def process_step() -> None:
    cal = ss("cal")
    if cal is None:
        st.info("Fit the calibration first (step 2).")
        return
    if ss("det") is not None:
        d = ss("det")
        st.success(f"Detections ready: {len(d):,} player detections over {d['t'].nunique():,} frames.")
    demo = ss("kind") == "demo"
    dur = float(ss("duration") or 0)
    c = st.columns(4)
    fps = c[0].select_slider("Analysis frames per second", [2.0, 3.0, 5.0, 10.0], 5.0, key=K + "afps",
                             help="5 is enough for positions and shape; 10 helps tracking in crowded moments.")
    imgsz = c[1].select_slider("Detector input (px)", [960, 1280, 1600], 1280, key=K + "imgsz",
                               help="Players on a wide camera are small; 1280 or more finds far-side players.")
    conf = c[2].slider("Detection confidence", 0.10, 0.60, 0.20, 0.05, key=K + "conf")
    rng = c[3].slider("Minutes to process", 0.0, max(dur / 60, 0.1), (0.0, min(dur / 60, IN_PAGE_MAX_MIN)), 0.5,
                      key=K + "rng")
    if not demo:
        st.caption("Detector: ultralytics YOLO (yolo11n by default, about 6 MB, downloaded on first use). Licence: "
                   "AGPL-3.0, fine for internal club use; a product sold or served to others needs an enterprise "
                   "licence or an Apache-2.0 detector.")
        weights = st.text_input("Custom detector weights (optional)", key=K + "weights").strip() or None
    if not demo:
        long = rng[1] - rng[0] > IN_PAGE_MAX_MIN
        mode = st.radio("How to process", ["In the background (any length; keeps running if the browser closes)",
                                            f"Here, now (up to {IN_PAGE_MAX_MIN:g} minutes)"],
                        index=0 if long else 1, key=K + "mode", horizontal=True)
        if mode.startswith("In the background"):
            background_ui(cal, fps, imgsz, conf, rng, weights)
            return
        if long:
            st.warning(f"More than {IN_PAGE_MAX_MIN:g} minutes: choose background processing.")
            return
    if st.button("Detect and track players", type="primary", key=K + "run"):
        bar = st.progress(0.0, "Starting...")
        t0 = time.time()
        cfg = MatchConfig(start_s=rng[0] * 60, end_s=rng[1] * 60, analysis_fps=fps, imgsz=imgsz, conf=conf)
        try:
            if demo:
                from match_analysis.synthetic import SyntheticDetector
                m = demo_match()
                keep = [i for i, t in enumerate(m.times) if cfg.start_s <= t <= cfg.end_s]
                frames = ((i, float(m.times[i]), m.frames[i]) for i in keep)    # one frame in memory at a time
                det = detect_frames(frames, SyntheticDetector(m), cal, cfg, len(keep), lambda f, s: bar.progress(f, s))
            else:
                from computer_vision.model_loader import CVUnavailable, load_model
                try:
                    model = load_model(weights)
                except CVUnavailable as exc:
                    st.error(str(exc))
                    return
                det = detect_match(ss("video"), model, cal, cfg, lambda f, s: bar.progress(f, s))
        except Exception as exc:
            st.error(f"Processing failed: {exc}")
            return
        put("det", det)
        put("tracks", None)
        put("edits", None)
        put("events", ev.empty_events())
        put("onball_fix", None)
        put("meta", None)
        put("offset", 0.0)
        bar.progress(1.0, f"Done in {time.time() - t0:.0f} s: {len(det):,} detections.")
    if ss("det") is not None:
        with st.expander("Save as a match project (to reopen later without processing again)"):
            name = st.text_input("Match name", ss("name", "Demo match" if demo else ""), key=K + "pname")
            if st.button("Save project", key=K + "save") and name:
                meta = {"name": name, "video": ss("video") or "", "frame_size": list(ss("frame_size") or []),
                        "source": "demo" if demo else "video", "analysis_fps": fps}
                p = store.save(store.DEFAULT_ROOT, name, cal, ss("det"), meta, ss("edits"), ss("events"))
                put("project", str(p))
                put("name", name)
                st.success(f"Saved to {p}")


def background_ui(cal, fps, imgsz, conf, rng, weights) -> None:
    """Start a background job for this video, as a new match or as another part of an existing match."""
    folders = store.list_folders()
    c = st.columns([3, 2])
    target = c[0].selectbox("Add to", ["A new match"] + [f.name for f in folders], key=K + "bg_target",
                            help="Choose an existing match to add this file as another part (second half, next 15 minutes).")
    if target == "A new match":
        name = c[0].text_input("Match name", key=K + "bg_name", placeholder="U17 v City 14 Dec")
    else:
        name = target
    part = c[1].text_input("Part label", key=K + "bg_part", placeholder="1st half / 0-15 min",
                           help="Each file of a match is a part. Parts follow each other on the match clock.")
    off = c[1].number_input("Match minute where this part starts (optional)", 0.0, 200.0, value=None, step=1.0,
                            key=K + "bg_off", help="Leave empty to place it straight after the previous part.")
    st.caption(f"About {(rng[1] - rng[0]) * 60 * fps:,.0f} frames. Rough CPU time: {(rng[1] - rng[0]) * 2:.0f}-"
               f"{(rng[1] - rng[0]) * 3:.0f} min with yolo11n at 1280 px (much faster with an NVIDIA GPU). Finished "
               "5-minute chunks are kept, so a stopped run continues where it stopped.")
    if st.button("Start background processing", type="primary", key=K + "bg_go", disabled=not name):
        from match_analysis.store import calibration_to_json
        folder = Path(store.DEFAULT_ROOT) / store.slug(name)
        if jobs.is_running(folder):
            st.error("This match is already being processed; wait for it to finish or stop it below.")
        else:
            jobs.start_background(ss("video"), calibration_to_json(cal, ss("video"), ss("frame_size")), name, fps, imgsz,
                                  conf, rng[0], rng[1], part or None, off, weights)
            put("bg_folder", str(folder))
            st.rerun()
    watch = ss("bg_folder") or (str(Path(store.DEFAULT_ROOT) / store.slug(name)) if name else None)
    if watch and Path(watch).exists() and jobs.read_progress(Path(watch)):
        job_monitor(watch)


@st.fragment(run_every=3)
def job_monitor(folder: str) -> None:
    pr = jobs.read_progress(Path(folder))
    status = pr.get("status", "")
    total, done = float(pr.get("total_min") or 0), float(pr.get("done_min") or 0)
    running = jobs.is_running(Path(folder))
    st.markdown(f"**{Path(folder).name}** {pr.get('part', '')}: {status if running or status != 'running' else 'stopped unexpectedly'}")
    st.progress(min(done / total, 1.0) if total else 0.0,
                f"{done:.1f} of {total:.1f} min" + (f", about {pr['eta_s'] / 60:.0f} min left" if pr.get("eta_s") else ""))
    st.caption(pr.get("message", ""))
    c = st.columns(3)
    if running and c[0].button("Stop", key=K + "bg_stop"):
        jobs.stop(Path(folder))
    if status == "done" and c[0].button("Open this match", key=K + "bg_open"):
        open_project(Path(folder))
        st.rerun(scope="app")
    if status == "error":
        log = Path(folder) / "process.log"
        st.error("Processing failed: " + pr.get("message", ""))
        if log.exists():
            st.code(log.read_text(encoding="utf-8", errors="replace")[-2000:])


def open_project(path: Path) -> None:
    pr = store.load(path)
    vid = pr.meta.get("video", "")
    put("kind", "demo" if pr.meta.get("source") == "demo" else "video")
    put("video", vid if vid and Path(vid).exists() else None)
    put("duration", float(pr.detections["t"].max()) if len(pr.detections) else 0.0)
    put("frame_size", tuple(pr.meta.get("frame_size") or (0, 0)))
    put("points", dict(pr.cal.points))
    put("spec", pr.cal.spec)
    put("cal", pr.cal)
    put("det", pr.detections)
    put("tracks", None)
    put("report", None)
    put("edits", pr.edits)
    put("events", pr.events if pr.events is not None else ev.empty_events())
    put("onball_fix", pr.onball)
    put("meta", pr.meta)
    put("offset", float(jobs.parts(pr.meta)[0]["offset_s"]) if jobs.parts(pr.meta) else 0.0)
    put("project", str(pr.path))
    put("name", pr.meta.get("name", path.name))


def get_tracks():
    if ss("det") is None:
        return None
    if ss("tracks") is None:
        spec = ss("cal").spec
        put("tracks", build_tracks(ss("det"), pitch=(spec.length, spec.width)))
        put("report", None)
    return ss("tracks")


# ---------- teams ----------

def default_edits(mt) -> pd.DataFrame:
    span = mt.tracks.groupby("track_id")["t"].agg(["min", "max", "size"])
    e = mt.teams.merge(span, left_on="track_id", right_index=True)
    return pd.DataFrame({"track_id": e["track_id"], "colour": e["colour"], "auto_team": e["team"],
                         "role": e.get("role", "outfield"), "team": e["team"], "name": "", "merge_into": np.nan,
                         "from_s": e["min"].round(1), "to_s": e["max"].round(1)})


def teams_step() -> None:
    mt = get_tracks()
    if mt is None:
        st.info("Run detection first (step 3).")
        return
    if ss("edits") is None or "auto_team" not in ss("edits"):
        put("edits", default_edits(mt))
    c = st.columns(2)
    names = ss("team_names", {"Team A": "Team A", "Team B": "Team B"})
    na = c[0].text_input("Name for Team A", names.get("Team A", "Team A"), key=K + "na")
    nb = c[1].text_input("Name for Team B", names.get("Team B", "Team B"), key=K + "nb")
    put("team_names", {"Team A": na, "Team B": nb})
    sw = " ".join(f"<span style='display:inline-block;width:12px;height:12px;background:{g['colour'].mode()[0]};"
                  f"border:1px solid #888;margin-right:4px'></span>{({'Team A': na, 'Team B': nb}).get(t, t)} "
                  f"({len(g)} tracks)" for t, g in ss("edits").groupby("auto_team"))
    st.markdown(f"Shirt colour groups found: {sw}", unsafe_allow_html=True)
    st.caption("Goalkeepers wear a different colour, so they are matched to a team by staying in a penalty area. "
               "Edit the table to correct a team, give players names, or join a broken track to the same player's "
               "other track (merge into). Use the frame below to see who is who.")
    t = st.slider("Frame to identify players (s)", float(mt.tracks["t"].min()), float(mt.tracks["t"].max()),
                  float(mt.tracks["t"].min()), 0.2, key=K + "idt")
    img = frame_at(t)
    rep = analysed()
    if img is not None and rep is not None:
        pos = ev.positions_at(rep.tracks, t, 0.5)
        st.image(rgb(ev.annotate(img, pos, ss("cal"), ev.team_colours(mt.teams))), width="stretch")
    edited = st.data_editor(
        ss("edits"), key=K + "edit_tbl", width="stretch", hide_index=True,
        disabled=["track_id", "colour", "auto_team", "role", "from_s", "to_s"],
        column_config={"team": st.column_config.SelectboxColumn("Team", options=["Team A", "Team B", "Other"]),
                       "name": st.column_config.TextColumn("Name / shirt number"),
                       "merge_into": st.column_config.NumberColumn("Merge into track", step=1),
                       "colour": st.column_config.TextColumn("Shirt colour")})
    if st.button("Apply changes", type="primary", key=K + "apply"):
        put("edits", edited)
        put("report", None)
        if ss("project"):
            store.save_edits(Path(ss("project")), edited, ss("events"))
        st.rerun()


def analysed():
    mt = get_tracks()
    if mt is None:
        return None
    if ss("report") is None:
        e = ss("edits")
        edits = e[["track_id", "name", "team", "merge_into"]] if e is not None and "name" in e else None
        _, balls = split_detections(ss("det"))
        put("report", rp.analyse(mt.tracks, ss("cal").spec, edits, ss("events"), ss("team_names", {}),
                                 ball_candidates=balls if len(balls) or "cls" in ss("det") else None,
                                 onball_override=ss("onball_fix")))
    r = ss("report")
    r.events = ss("events") if ss("events") is not None else ev.empty_events()
    if r.team_names != ss("team_names", {}):
        r.team_names = ss("team_names", {})
    return r


# ---------- coach summary ----------

def model_note() -> str:
    m = xm.xg_model()
    if m is None:
        return ("xG uses a simple distance-and-angle formula because the fitted model file is missing "
                "(run tools/fit_expected_models.py). Treat xG as rough.")
    cv = m["cv_by_match"]
    return (f"xG model: fitted on {m['n_shots']:,} open-play shots from {m['n_matches']} matches; on matches it had not "
            f"seen it ranks shots with AUC {cv['auc']:.2f} (StatsBomb's own xG on the same shots: "
            f"{m['statsbomb_xg_same_shots']['auc']:.2f}). Headers are not recognised on video. {xm.ATTRIBUTION}")


def summary_step() -> None:
    r = analysed()
    if r is None:
        st.info("Run detection first (step 3).")
        return
    if not r.has_ball:
        st.warning("No ball data for this match: it was processed before ball detection existed, or the ball was "
                   "never found. Process the video again (step 3) to get passes, shots, xG and the coach summary. "
                   "Team shape and running are in step 7.")
        return
    q = r.ball_q
    st.caption(f"Ball seen in {q['seen']:.0%} of analysed moments, filled in for {q['filled']:.0%}, unknown for "
               f"{q['unknown']:.0%}. {model_note()}")
    stt = r.stats
    cols = st.columns(2)
    for col, team in zip(cols, ("Team A", "Team B")):
        s_ = stt.loc[team]
        col.markdown(f"**{r.label(team)}**")
        a, b, c = col.columns(3)
        a.metric("Possession", f"{s_['possession_pct']:.0f} %" if s_["possession_pct"] == s_["possession_pct"] else "n/a")
        b.metric("Shots (on target)", f"{int(s_['shots'])} ({int(s_['shots_on_target'])})")
        c.metric("xG", f"{s_['xg']:.2f}", help=GLOSSARY["xG (expected goals)"])
        a.metric("Passes completed", f"{s_['pass_completion_pct']:.0f} %" if s_["passes"] else "n/a")
        b.metric("Box entries", int(s_["box_entries"]))
        c.metric("PPDA", f"{s_['ppda']:.1f}" if s_["ppda"] == s_["ppda"] else "n/a", help=GLOSSARY["PPDA"])
    if ss("kind") == "demo":
        demo_event_accuracy(r)
    st.markdown("#### What the match tells us")
    st.caption("Each point says what was seen, what it means and a training idea. They are rules of thumb on video "
               "estimates: watch the clips (step 8) before acting on them.")
    if r.insights is None or r.insights.empty:
        st.info("Nothing stood out in this clip, or too little was detected. Longer clips give more points.")
    for i in r.insights.itertuples():
        with st.container(border=True):
            team = r.label(i.team) if i.team in ("Team A", "Team B") else i.team
            st.markdown(f"**{i.title}**  \n<span style='color:#8B949E;font-size:.85rem'>{team} &middot; {i.area} "
                        f"&middot; confidence {i.confidence}</span>", unsafe_allow_html=True)
            st.markdown(f"*What we saw:* {i.saw}  \n*What it means:* {i.means}  \n*Try this:* {i.try_this}")
    with st.expander("What the terms mean"):
        for k, v in GLOSSARY.items():
            st.markdown(f"**{k}**: {v}")
    st.markdown("#### Downloads")
    d = st.columns(3)
    d[0].download_button("Match report (HTML, opens on a phone)", rp.build_html(r, ss("name") or "Match report"),
                         "match_report.html", "text/html", key=K + "dl_html")
    d[1].download_button("Passes, shots and tackles (CSV)", r.onball_events.to_csv(index=False), "onball_events.csv",
                         "text/csv", key=K + "dl_ob")
    d[2].download_button("Players on the ball (CSV)", r.onball.to_csv(index=False), "players_onball.csv", "text/csv",
                         key=K + "dl_pob")


def demo_event_accuracy(r) -> None:
    """Compare detected passes and shots with the simulated true events."""
    m = demo_match()
    te, e = m.true_events, r.onball_events
    out = {}
    for kind, tol in (("pass", 0.8), ("shot", 1.5)):
        T, D = te[te["type"] == kind], e[e["type"] == kind]
        used = set()
        for x in T.itertuples():
            c = D[(np.abs(D["t"] - x.t) <= tol) & ~D.index.isin(used)]
            if len(c):
                used.add((np.abs(c["t"] - x.t)).idxmin())
        out[kind] = (len(T), len(D), len(used))
    st.markdown("**Demo accuracy of event detection** (against the simulated true events)")
    c = st.columns(4)
    for i, (kind, (nt, nd, nh)) in enumerate(out.items()):
        c[2 * i].metric(f"{kind.capitalize()}es found" if kind == "pass" else "Shots found",
                        f"{nh / nt:.0%}" if nt else "n/a", help=f"{nh} of {nt} true {kind}s were detected.")
        c[2 * i + 1].metric("Detections that were real", f"{nh / nd:.0%}" if nd else "n/a",
                            help=f"{nh} of {nd} detected {kind}s match a true one.")
    st.caption("Tackles are not scored here: who wins a close duel is hard to see from one camera, and the detected "
               "tackles are unreliable. Ball recoveries from intercepted passes are more trustworthy.")


# ---------- ball, passes and chances ----------

def onball_step() -> None:
    r = analysed()
    if r is None:
        st.info("Run detection first (step 3).")
        return
    if not r.has_ball:
        st.warning("No ball data for this match (see step 5).")
        return
    st.markdown(f"<div class='fi-banner'>Passes, shots and tackles are detected from who is nearest the ball. The ball "
                f"is placed as if on the ground, so crosses and long balls are placed wrongly while in the air, and "
                f"headers are not recognised. Goals are marked 'goal?' until confirmed below. {model_note()}</div>",
                unsafe_allow_html=True)
    st.dataframe(rp.stats_table(r), width="stretch", height=560)
    st.plotly_chart(rp.fig_xg_timeline(r), width="stretch")
    st.caption("Shot maps: each team attacking to the right; a bigger marker is a better chance (higher xG); a star is "
               "a goal or possible goal, a filled circle a save, a cross a block, an open circle off target.")
    c = st.columns(2)
    c[0].plotly_chart(rp.fig_shot_map(r, "Team A", 340), width="stretch")
    c[1].plotly_chart(rp.fig_shot_map(r, "Team B", 340), width="stretch")
    minp = st.slider("Pass network: minimum passes between two players", 1, 6, 2, key=K + "pn_min",
                     help="Dots are players at their average position (camera view); a thicker line means more passes.")
    c = st.columns(2)
    c[0].plotly_chart(rp.fig_pass_network(r, "Team A", 380, minp), width="stretch")
    c[1].plotly_chart(rp.fig_pass_network(r, "Team B", 380, minp), width="stretch")
    st.plotly_chart(rp.fig_xt_players(r), width="stretch")
    st.caption("Where each team won the ball (filled) and lost it (open), attacking to the right. Winning it high up "
               "the pitch leads to the best chances; losing it near your own goal gives the opponent its easiest ones.")
    c = st.columns(2)
    c[0].plotly_chart(rp.fig_regains(r, "Team A", 340), width="stretch")
    c[1].plotly_chart(rp.fig_regains(r, "Team B", 340), width="stretch")
    st.markdown("#### Players on the ball")
    ob = r.onball.assign(team=r.onball["team"].map(r.label))
    st.dataframe(ob.drop(columns=["track_id"]), hide_index=True, width="stretch",
                 column_config={"completion_pct": "Completed %", "xa": "xA", "xt_added": "xT added", "xg": "xG",
                                "ball_losses": "Lost", "recoveries": "Won"})
    st.markdown("#### Check and correct the detected events")
    st.caption("Change an outcome (for example 'goal?' to 'goal' or 'off target'), fix the player, or delete a wrong "
               "row. xG, xT, xA and all team numbers are recomputed from the corrected list.")
    e = r.onball_events
    cols = ["type", "t", "t_end", "track_id", "team", "x", "y", "ex", "ey", "outcome", "to_track", "to_team", "period", "auto"]
    edited = st.data_editor(
        e[cols], num_rows="dynamic", key=K + "ob_tbl", width="stretch", hide_index=True, height=320,
        disabled=["x", "y", "ex", "ey", "period", "auto", "t_end"],
        column_config={"type": st.column_config.SelectboxColumn("Event", options=["pass", "shot", "tackle", "carry"]),
                       "outcome": st.column_config.SelectboxColumn(
                           "Outcome", options=["complete", "intercepted", "out", "goal", "goal?", "saved", "blocked",
                                               "off target", "penalty", "won", "kept"]),
                       "t": st.column_config.NumberColumn("Time (s)", format="%.1f"),
                       "team": st.column_config.SelectboxColumn("Team", options=["Team A", "Team B"])})
    c = st.columns(2)
    if c[0].button("Save corrections", type="primary", key=K + "ob_save"):
        fixed = edited.dropna(subset=["t", "type"]).sort_values("t").reset_index(drop=True)
        put("onball_fix", fixed)
        put("report", None)
        if ss("project"):
            store.save_edits(Path(ss("project")), ss("edits"), ss("events"), fixed)
        st.rerun()
    if ss("onball_fix") is not None and c[1].button("Undo all corrections", key=K + "ob_reset"):
        put("onball_fix", None)
        put("report", None)
        if ss("project"):
            f = Path(ss("project")) / "onball_events.csv"
            if f.exists():
                f.unlink()
        st.rerun()


# ---------- report ----------

def report_step() -> None:
    r = analysed()
    if r is None:
        st.info("Run detection first (step 3).")
        return
    st.markdown(f"<div class='fi-banner'>{rp.DISCLAIMER}</div>", unsafe_allow_html=True)
    if ss("kind") == "demo":
        from match_analysis.synthetic import distance_check, evaluate
        m = demo_match()
        acc = evaluate(r.tracks, m.truth)
        dc = distance_check(r.players, r.tracks, m.truth)
        if acc:
            st.markdown("**Demo accuracy against the simulated ground truth**")
            c = st.columns(5)
            c[0].metric("Position error", f"{acc['median_pos_error_m']:.2f} m", help="Median, in metres on the pitch.")
            c[1].metric("ID purity", f"{acc['identity_purity']:.1%}", help="Share of each track's samples that "
                        "belong to the same true player.")
            c[2].metric("Tracks/player", f"{acc['tracks_per_player']:.2f}", help="1.00 means no broken tracks.")
            c[3].metric("Team accuracy", f"{acc['team_accuracy']:.0%}")
            c[4].metric("Distance error", f"{dc['err_pct'].abs().median():.1f} %" if len(dc) else "n/a")
    cov = r.coverage
    if len(cov):
        low = cov[cov["team"].isin(["Team A", "Team B"]) & (cov["share_of_expected"] < 0.8)]
        if len(low):
            st.warning("Fewer than 80 % of the players of " + ", ".join(r.label(t) for t in low["team"]) +
                       " are tracked at a typical moment, so the team-shape numbers describe the visible players only. "
                       "A higher, wider camera position covers more of the pitch.")
    cols = st.columns(2)
    for col, team in zip(cols, ("Team A", "Team B")):
        s = r.summaries.get(team, {})
        col.markdown(f"**{r.label(team)}** (median over {s.get('seconds', 0)} s)")
        if s:
            a, b, c3 = col.columns(3)
            a.metric("Width", f"{s['width']:.0f} m")
            b.metric("Depth", f"{s['depth']:.0f} m")
            c3.metric("Compact.", f"{s['compactness']:.1f} m", help="Mean distance of outfield players to their "
                      "centroid. Lower means a tighter block.")
            a.metric("Def. line", f"{s['def_line_height']:.0f} m", help="Mean of the 4 deepest outfield players, "
                     "measured from their own goal line.")
            b.metric("Line gap", f"{s['line_gap']:.0f} m", help="Distance between the defensive line and the 3 most "
                     "advanced players.")
    st.plotly_chart(rp.fig_average_positions(r), width="stretch")
    c = st.columns(2)
    c[0].plotly_chart(rp.fig_heatmap(r, "Team A", title=f"{r.label('Team A')} (outfield)", height=340), width="stretch")
    c[1].plotly_chart(rp.fig_heatmap(r, "Team B", title=f"{r.label('Team B')} (outfield)", height=340), width="stretch")
    st.plotly_chart(rp.fig_shape(r), width="stretch")
    st.plotly_chart(rp.fig_lines(r), width="stretch")
    st.markdown("#### Players")
    p = r.players.assign(team=r.players["team"].map(r.label))
    st.dataframe(p[["name", "team", "tracked_min", "distance_m", "m_per_min", "hsr_plus_m", "sprint_m",
                    "top_speed_kmh_guide"]].round(1), hide_index=True, width="stretch",
                 column_config={"tracked_min": "Tracked (min)", "distance_m": "Distance (m)", "m_per_min": "m/min",
                                "hsr_plus_m": "Above 19.8 km/h (m)", "sprint_m": "Above 25.2 km/h (m)",
                                "top_speed_kmh_guide": "Top speed guide (km/h)"})
    st.plotly_chart(rp.fig_distance(r), width="stretch")
    pick = st.selectbox("Player heatmap", r.players["track_id"], key=K + "ph",
                        format_func=lambda i: f"{r.players.set_index('track_id').loc[i, 'name']} "
                                              f"({r.label(r.players.set_index('track_id').loc[i, 'team'])})")
    st.plotly_chart(rp.fig_heatmap(r, track_ids=[pick], title="Player heatmap", height=360), width="stretch")
    st.markdown("#### Downloads")
    d = st.columns(4)
    d[0].caption("The full match report (HTML) is in step 5.")
    d[1].download_button("Players (CSV)", r.players.to_csv(index=False), "players.csv", "text/csv", key=K + "dl_p")
    shape = pd.concat([s.assign(team=r.label(k)) for k, s in r.shapes.items()], ignore_index=True)
    d[2].download_button("Team shape per second (CSV)", shape.to_csv(index=False), "team_shape.csv", "text/csv",
                         key=K + "dl_s")
    d[3].download_button("Tracks (CSV)", r.tracks.drop(columns=["u", "v"], errors="ignore").to_csv(index=False),
                         "tracks.csv", "text/csv", key=K + "dl_t")


# ---------- events and clips ----------

def mmss(t: float) -> str:
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def events_step() -> None:
    r = analysed()
    if r is None:
        st.info("Run detection first (step 3).")
        return
    if ss("events") is None:
        put("events", ev.empty_events())
    t_lo, t_hi = float(r.tracks["t"].min()), float(r.tracks["t"].max())
    t = st.slider("Time (s)", t_lo, t_hi, t_lo, 0.2, key=K + "evt", format="%.1f")
    img = frame_at(t)
    if img is not None:
        cols = ev.team_colours(get_tracks().teams)
        st.image(rgb(ev.annotate(img, ev.positions_at(r.tracks, t, 0.5), ss("cal"), cols, label=mmss(t))),
                 width="stretch")
    with st.form(K + "evform", clear_on_submit=True):
        c = st.columns([2, 2, 4, 1])
        kind = c[0].selectbox("Event", ev.EVENT_TYPES)
        team = c[1].selectbox("Team", ["Team A", "Team B"], format_func=r.label)
        note = c[2].text_input("Note (optional)")
        if c[3].form_submit_button("Tag at this time"):
            put("events", ev.add_event(ss("events"), t, kind, team, note))
            if ss("project"):
                store.save_edits(Path(ss("project")), ss("edits"), ss("events"))
            st.rerun()
    st.caption("Passes, shots and tackles are detected automatically (step 6). Tag anything else here: set pieces, "
               "fouls, a good press, a mistake. The lists below point to moments worth reviewing.")
    events = ss("events")
    if len(events):
        edited = st.data_editor(events, num_rows="dynamic", key=K + "ev_tbl", width="stretch", hide_index=True,
                                column_config={"t": st.column_config.NumberColumn("Time (s)", format="%.1f"),
                                               "type": st.column_config.SelectboxColumn("Event", options=ev.EVENT_TYPES),
                                               "team": st.column_config.SelectboxColumn("Team", options=["Team A", "Team B"])})
        if not edited.equals(events) and st.button("Save event changes", key=K + "evsave"):
            put("events", edited.dropna(subset=["t"]).sort_values("t").reset_index(drop=True))
            st.rerun()
    c = st.columns(2)
    c[0].markdown("**High-intensity runs** (above 19.8 km/h for at least 1 s)")
    runs = r.runs.assign(team=r.runs["team"].map(r.label), time=r.runs["t"].map(mmss))
    c[0].dataframe(runs[["time", "name", "team", "peak_kmh", "distance_m"]].round(1), hide_index=True,
                   width="stretch", height=220)
    c[1].markdown("**Team-shape moments**")
    mom = r.moments.assign(team=r.moments["team"].map(r.label), time=r.moments["t"].map(mmss))
    c[1].dataframe(mom[["time", "team", "moment", "value_m"]].round(1), hide_index=True, width="stretch",
                   height=220)

    st.markdown("#### Clip")
    options = [(f"Event {mmss(e.t)} {e.type} ({r.label(e.team)})", e.t, e.type) for e in events.itertuples()]
    if r.has_ball:
        ob = r.onball_events
        for x in ob[ob["type"] == "shot"].itertuples():
            options.append((f"Shot {mmss(x.t)} {r.names.get(x.track_id, f'#{x.track_id}')} ({r.label(x.team)}), "
                            f"xG {x.xg:.2f}, {x.outcome}", x.t, f"Shot xG {x.xg:.2f}"))
        for x in ob[ob["key_pass"]].itertuples():
            options.append((f"Key pass {mmss(x.t)} {r.names.get(x.track_id, f'#{x.track_id}')} ({r.label(x.team)})",
                            x.t, "Key pass"))
    options += [(f"Run {mmss(x.t)} {x.name} ({r.label(x.team)})", x.t, "Run") for x in r.runs.itertuples()]
    options += [(f"Moment {mmss(x.t)} {x.moment} ({r.label(x.team)})", x.t, x.moment) for x in r.moments.itertuples()]
    if not options:
        st.caption("Tag an event to cut a clip.")
        return
    c = st.columns([4, 1, 1])
    by_label = {o[0]: o for o in options}             # keyed by label, so the choice survives new tags
    pick = c[0].selectbox("Clip around", list(by_label), key=K + "clipsel")
    pre = c[1].number_input("Seconds before", 1, 30, 6, key=K + "pre")
    post = c[2].number_input("Seconds after", 1, 30, 6, key=K + "post")
    if st.button("Make clip", key=K + "mkclip"):
        if ss("kind") != "demo" and not ss("video"):
            st.error("The video file is not available, so clips cannot be cut.")
            return
        _, tc, label = by_label[pick]
        out = Path(tempfile.gettempdir()) / f"tm_clip_{int(tc * 10)}_{int(time.time())}.mp4"
        fps_out = 5.0 if ss("kind") == "demo" else 10.0
        with st.spinner("Rendering clip..."):
            p = ev.render_clip(frames_between(max(0.0, tc - pre), tc + post, fps_out), r.tracks, ss("cal"),
                               ev.team_colours(get_tracks().teams), tc - pre, tc + post, fps_out, out, label)
        if p:
            data = Path(p).read_bytes()
            st.video(data)
            st.download_button("Download clip", data, out.name, "video/mp4", key=K + "dlclip")
        else:
            st.error("The clip could not be written (no video encoder available).")


# ---------- page ----------

def main() -> None:
    st.title("Team Match Lab")
    st.caption("Whole-team analysis from one fixed camera: player and ball tracking, teams by shirt colour, passes, "
               "shots, xG, xT, xA, pass networks, pressing, team shape, running, a plain-language coach summary, "
               "event tagging and clips. Full matches are processed on this laptop; the report opens on a phone.")
    with st.expander("Camera and consent checklist", expanded=False):
        st.markdown(
            "- Camera fixed and high (a stand, a mast of 4-6 m, or a building), on the halfway line, seeing the whole "
            "pitch or at least both penalty areas. Do not pan or zoom during the match: calibration assumes a fixed view.\n"
            "- 1080p or higher, 25-30 fps; turn on lens correction on action cameras.\n"
            "- Players and parents (for under-18s) have agreed to filming and analysis; keep videos and reports on club "
            "devices and delete them when no longer needed.\n"
            "- See Camera_Recording_Streaming_Guide.xlsx for camera options and angles.")
    tabs = st.tabs(["1. Source", "2. Calibrate pitch", "3. Detect and track", "4. Teams and players",
                    "5. Coach summary", "6. Ball, passes and chances", "7. Shape and running", "8. Events and clips"])
    with tabs[0]:
        source_step()
    with tabs[1]:
        calibration_step()
    with tabs[2]:
        process_step()
    with tabs[3]:
        teams_step()
    with tabs[4]:
        summary_step()
    with tabs[5]:
        onball_step()
    with tabs[6]:
        report_step()
    with tabs[7]:
        events_step()


main()
