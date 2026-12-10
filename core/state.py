"""Session-state helpers: dataset configuration, persistent sidebar filters, cached bundle and analytics.

The bundle is cached with st.cache_resource (one shared object per configuration, never copied);
heavy analytics are cached with st.cache_data keyed by (bundle key, thresholds key).
"""
from __future__ import annotations

import copy
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd
import streamlit as st

from config.settings import DATA_DIR, SETTINGS, load_scoring, load_thresholds, thresholds_key
from core.data_bundle import DataBundle, build_simulated_bundle, load_csv_bundle

SCENARIOS = ["baseline", "high_workload", "reduced_consistency", "asymmetry_increase", "declining_sprint",
             "high_decel_exposure", "tactical_underperformance", "post_intervention_improvement", "combined_demo"]
SAMPLE_DIR = DATA_DIR / "sample"
BANNER = "Prototype — simulated sensor data"
PERIODS = ["Full", "1H", "2H"]

DEFAULT_CONFIG = {"seed": SETTINGS.simulation.default_seed, "scenario": "baseline",
                  "duration": SETTINGS.simulation.startup_duration_min, "targets": (), "source": "simulated"}


# ---------------------------------------------------------------------------------------------
# configuration in session state
# ---------------------------------------------------------------------------------------------
def init_state() -> None:
    ss = st.session_state
    ss.setdefault("config", dict(DEFAULT_CONFIG))
    ss.setdefault("preset", "absolute_default")
    ss.setdefault("threshold_overrides", {})
    ss.setdefault("scoring_overrides", {})


def config() -> dict:
    init_state()
    return st.session_state["config"]


def set_config(**kw) -> None:
    init_state()
    cfg = dict(st.session_state["config"])
    cfg.update(kw)
    if "targets" in cfg:
        cfg["targets"] = tuple(cfg["targets"] or ())
    st.session_state["config"] = cfg
    for k in ("f_player", "f_session"):
        st.session_state.pop(k, None)


def _apply_overrides(base: dict, overrides: dict) -> dict:
    out = copy.deepcopy(base)
    for path, value in overrides.items():
        node = out
        keys = path.split(".")
        for k in keys[:-1]:
            node = node[k]
        node[keys[-1]] = value
    return out


def thresholds() -> dict:
    init_state()
    return _apply_overrides(load_thresholds(), st.session_state["threshold_overrides"])


def scoring() -> dict:
    init_state()
    return _apply_overrides(load_scoring(), st.session_state["scoring_overrides"])


def preset() -> str:
    init_state()
    return st.session_state["preset"]


# ---------------------------------------------------------------------------------------------
# cached bundle and analytics
# ---------------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Generating simulated dataset...", max_entries=3)
def _cached_bundle(source: str, seed: int, scenario: str, duration: float, targets: tuple) -> DataBundle:
    t0 = time.perf_counter()
    if source == "sample_csv" and (SAMPLE_DIR / "players.csv").exists():
        b = load_csv_bundle(SAMPLE_DIR)
    else:
        b = build_simulated_bundle(seed, scenario, duration, list(targets) or None)
    b.meta["build_seconds"] = round(time.perf_counter() - t0, 2)
    b.meta["source"] = source
    try:
        from core.persistence import log_run
        log_run(b)
    except Exception:  # persistence is best-effort; never block the UI
        pass
    return b


def bundle() -> DataBundle:
    c = config()
    return _cached_bundle(c["source"], int(c["seed"]), c["scenario"], float(c["duration"]), tuple(c["targets"]))


def _tkey(T: dict, S: dict | None = None) -> str:
    return thresholds_key(T) + "|" + (thresholds_key(S) if S is not None else "")


@st.cache_data(show_spinner=False, max_entries=24)
def _summary(_b: DataBundle, bkey: str, tkey: str, session_id: str, preset_name: str, _T: dict) -> pd.DataFrame:
    from analytics.pipeline import session_summary
    return session_summary(_b, _T, preset_name, session_id)


def summary(session_id: str | None = None) -> pd.DataFrame:
    b, T = bundle(), thresholds()
    sid = session_id or b.match_session_id
    return _summary(b, b.key, _tkey(T), sid, preset(), T)


@st.cache_data(show_spinner=False, max_entries=8)
def _monitoring(_b: DataBundle, bkey: str, skey: str, _S: dict):
    from analytics.pipeline import monitoring as mon
    return mon(_b, _S)


def monitoring():
    b, S = bundle(), scoring()
    return _monitoring(b, b.key, _tkey(S), S)


@st.cache_data(show_spinner=False, max_entries=8)
def _scorecards(_b: DataBundle, bkey: str, skey: str, _S: dict):
    from analytics.pipeline import scorecards as sc
    return sc(_b, _S)


def scorecards() -> dict[str, pd.DataFrame]:
    b, S = bundle(), scoring()
    return _scorecards(b, b.key, _tkey(S), S)


@st.cache_data(show_spinner=False, max_entries=8)
def _tactical(_b: DataBundle, bkey: str, tkey: str, _T: dict) -> pd.DataFrame:
    from analytics.pipeline import tactical_tables
    return tactical_tables(_b, _T)


def tactical() -> pd.DataFrame:
    b, T = bundle(), thresholds()
    return _tactical(b, b.key, _tkey(T), T)


@st.cache_data(show_spinner=False, max_entries=8)
def _recommendations(_b: DataBundle, bkey: str, key: str, _T: dict, _S: dict) -> list:
    from analytics.pipeline import recommendations as rec
    return rec(_b, _T, _S)


def recommendations() -> list:
    b, T, S = bundle(), thresholds(), scoring()
    return _recommendations(b, b.key, _tkey(T, S), T, S)


def clear_caches() -> None:
    _cached_bundle.clear()
    for f in (_summary, _monitoring, _scorecards, _tactical, _recommendations):
        f.clear()


# ---------------------------------------------------------------------------------------------
# persistent sidebar filters
# ---------------------------------------------------------------------------------------------
@dataclass
class Filters:
    team: str
    session_id: str
    player_id: str
    position: str
    period: str

    def players(self, b: DataBundle) -> pd.DataFrame:
        p = b.players.copy()
        p["player_id"] = p["player_id"].astype(str)
        if self.team != "All":
            p = p[p["team_id"] == self.team]
        if self.position != "All":
            p = p[p["position"] == self.position]
        return p


def sidebar() -> Filters:
    """Render the persistent sidebar filters and return the current selection."""
    init_state()
    b = bundle()
    c = config()
    ss = st.session_state
    with st.sidebar:
        st.markdown("### Filters")
        team = st.selectbox("Team", ["All", "HOM", "AWY"], key="f_team")
        sess = b.full_res_sessions()
        labels = {r.session_id: f"{r.session_id} · {r.type} · {r.md_label} · {r.date}" for r in sess.itertuples()}
        sids = list(sess["session_id"].astype(str))[::-1]
        if ss.get("f_session") not in sids:
            ss["f_session"] = b.match_session_id if b.match_session_id in sids else sids[0]
        session_id = st.selectbox("Session (full-resolution)", sids, key="f_session", format_func=lambda s: labels.get(s, s))
        positions = ["All"] + sorted(b.players["position"].astype(str).unique())
        position = st.selectbox("Position", positions, key="f_position")
        pl = b.players.copy()
        pl["player_id"] = pl["player_id"].astype(str)
        if team != "All":
            pl = pl[pl["team_id"] == team]
        if position != "All":
            pl = pl[pl["position"] == position]
        pids = pl["player_id"].tolist() or b.players["player_id"].astype(str).tolist()
        if ss.get("f_player") not in pids:
            ss["f_player"] = pids[0]
        player_id = st.selectbox("Player", pids, key="f_player", format_func=b.player_label)
        period = st.radio("Period / time window", PERIODS, key="f_period", horizontal=True)
        st.divider()
        st.markdown("### Active dataset")
        st.caption(f"Scenario: **{c['scenario']}**  \nSeed: **{c['seed']}**  \nMatch duration: **{c['duration']:g} min**"
                   f"  \nSource: **{c['source']}**  \nSpeed-band preset: **{preset()}**")
        st.page_link("dashboard/11_data_simulation_control.py", label="Change in Data & Simulation Control")
    return Filters(team=team, session_id=session_id, player_id=player_id, position=position, period=period)


def banner() -> None:
    c = config()
    st.markdown(
        f"<div class='fi-banner'><b>{BANNER}</b> &nbsp;|&nbsp; seed {c['seed']} &nbsp;|&nbsp; scenario "
        f"<b>{c['scenario']}</b> &nbsp;|&nbsp; match duration {c['duration']:g} min</div>", unsafe_allow_html=True)


def provenance(*kinds: str, note: str = "") -> None:
    """Provenance caption shown under every metric block."""
    names = {"simulated": "Simulated", "algorithmic_estimate": "Algorithmic estimate", "video_derived": "Video-derived",
             "measured": "Measured"}
    badges = " ".join(f"<span class='fi-badge fi-{k}'>{names.get(k, k)}</span>" for k in kinds)
    st.markdown(f"<div class='fi-prov'>Provenance: {badges} {note}</div>", unsafe_allow_html=True)


def page(title: str, body: Callable[[DataBundle, Filters], None], subtitle: str = "") -> None:
    """Page boundary: header, banner, filters, and error capture (st.error, never a raw traceback)."""
    try:
        b = bundle()
        f = sidebar()
    except Exception as exc:  # dataset build failed
        st.title(title)
        st.error(f"The dataset could not be built: {exc}. Open Data & Simulation Control to reset the configuration.")
        with st.expander("Technical details"):
            st.code(traceback.format_exc())
        return
    banner()
    st.title(title)
    if subtitle:
        st.caption(subtitle)
    try:
        body(b, f)
    except Exception as exc:
        st.error(f"This page hit an error while rendering ({type(exc).__name__}: {exc}). "
                 "Other pages are unaffected; try another filter or reset the dataset.")
        with st.expander("Technical details"):
            st.code(traceback.format_exc())


def period_filter(df: pd.DataFrame, period: str) -> pd.DataFrame:
    if period == "1H" and "period" in df.columns:
        return df[df["period"] == 1]
    if period == "2H" and "period" in df.columns:
        return df[df["period"] == 2]
    return df


def session_gps(b: DataBundle, session_id: str) -> pd.DataFrame:
    return b.gps[b.gps["session_id"].astype(str) == session_id]


def sample_available() -> bool:
    return (SAMPLE_DIR / "players.csv").exists()


def root() -> Path:
    return Path(__file__).resolve().parent.parent
