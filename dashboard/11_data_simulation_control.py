"""Data & Simulation Control: scenario / seed / duration / targets, regenerate, reset, export, threshold presets,
validation results, dataset browser and run history."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import SETTINGS, load_thresholds
from core import state
from simulation.scenarios import SCENARIO_DEFAULT_TARGETS, SCENARIO_DESCRIPTIONS


def dataset_controls(b) -> None:
    c = state.config()
    st.markdown("#### Dataset")
    with st.form("sim_form"):
        c1, c2, c3 = st.columns(3)
        scenario = c1.selectbox("Scenario", state.SCENARIOS, index=state.SCENARIOS.index(c["scenario"]))
        seed = c2.number_input("Seed", 0, 2**31 - 1, int(c["seed"]), step=1)
        dur_opts = {f"Demo ({SETTINGS.simulation.demo_duration_min} min)": SETTINGS.simulation.demo_duration_min,
                    f"Full match ({SETTINGS.simulation.full_duration_min} min)": SETTINGS.simulation.full_duration_min}
        cur = next((k for k, v in dur_opts.items() if v == c["duration"]), list(dur_opts)[0])
        dur = c3.selectbox("Match duration", list(dur_opts), index=list(dur_opts).index(cur))
        home = [p for p in b.players["player_id"].astype(str) if p.startswith("HOM")]
        targets = st.multiselect("Target players (empty = scenario defaults)", home,
                                 default=[t for t in c["targets"] if t in home])
        source = st.radio("Data source", ["simulated", "sample_csv"], index=["simulated", "sample_csv"].index(c["source"]),
                          horizontal=True, format_func={"simulated": "Simulate (SimulatedSource)",
                                                        "sample_csv": "Bundled sample CSVs (CSVSource)"}.get,
                          disabled=not state.sample_available())
        go = st.form_submit_button("Generate / apply", type="primary")
    st.caption(f"**{scenario}**: {SCENARIO_DESCRIPTIONS.get(scenario, '')} Default targets: "
               f"{', '.join(SCENARIO_DEFAULT_TARGETS.get(scenario, [])) or 'none'}."
               + (" The full 90-minute match takes roughly 30-60 s to simulate." if dur_opts[dur] == 90 else ""))
    if go:
        state.set_config(scenario=scenario, seed=int(seed), duration=float(dur_opts[dur]), targets=tuple(targets),
                         source=source)
        st.rerun()
    c1, c2, c3 = st.columns(3)
    if c1.button("Reset to defaults", key="dc_reset"):
        st.session_state["config"] = dict(state.DEFAULT_CONFIG)
        st.session_state["threshold_overrides"] = {}
        st.session_state["scoring_overrides"] = {}
        st.session_state["preset"] = "absolute_default"
        st.rerun()
    if c2.button("Clear caches", key="dc_clear"):
        state.clear_caches()
        st.rerun()
    if c3.button("Prepare export (zip of CSVs)", key="dc_prep"):
        with st.spinner("Writing CSVs..."):
            st.session_state["export_zip"] = (b.key, b.export_zip())
    exp = st.session_state.get("export_zip")
    if exp and exp[0] == b.key:
        c3.download_button(f"Download zip ({len(exp[1]) / 1e6:.1f} MB)", exp[1],
                           f"fi_dataset_seed{b.meta['seed']}_{b.meta['scenario']}.zip", "application/zip", key="dc_zip")
    m = st.columns(5)
    m[0].metric("Players", len(b.players))
    m[1].metric("Sessions", len(b.sessions))
    m[2].metric("GPS rows", f"{len(b.gps):,}")
    m[3].metric("Bundle memory", f"{b.memory_mb():.0f} MB")
    m[4].metric("Build time", f"{b.meta.get('build_seconds', 0):.1f} s")
    if len(b.scenario_log):
        st.markdown("**Scenario log**")
        st.dataframe(b.scenario_log, hide_index=True, width="stretch")


def threshold_controls() -> None:
    st.markdown("#### Thresholds")
    base = load_thresholds()
    ov = dict(st.session_state["threshold_overrides"])
    presets = list(base["presets"])
    p = st.radio("Speed-band preset (applies to every page)", presets, index=presets.index(state.preset()), horizontal=True,
                 key="dc_preset")
    if p != state.preset():
        st.session_state["preset"] = p
        st.rerun()
    T = state.thresholds()
    pr = T["presets"][p]
    st.caption(pr["description"])
    unit = "km/h" if pr["mode"] == "absolute" else "% of profile max speed"
    with st.form("thr_form"):
        cols = st.columns(4)
        edges = {}
        for col, band in zip(cols, ["jog", "run", "hsr", "sprint"]):
            edges[band] = col.number_input(f"{band.upper() if band == 'hsr' else band.capitalize()} from ({unit})",
                                           0.0, 200.0, float(pr["bands"][band][0]), 0.1, key=f"thr_{p}_{band}")
        c = st.columns(4)
        dwell = c[0].number_input("Effort min dwell (s)", 0.0, 5.0, float(T["efforts"]["min_dwell_s"]), 0.5)
        acc = c[1].selectbox("Accel/decel threshold (m/s2)", [2.0, 2.5, 3.0, 3.5],
                             index=[2.0, 2.5, 3.0, 3.5].index(float(T["accel_events"]["threshold_ms2"])))
        accd = c[2].number_input("Accel min duration (s)", 0.0, 3.0, float(T["accel_events"]["min_duration_s"]), 0.5)
        edge = c[3].number_input("Min passes per network edge", 1, 10, int(T["tactical"]["min_edge_passes"]))
        S = state.scoring()["monitoring"]
        c = st.columns(3)
        att = c[0].number_input("Attention z", 0.5, 4.0, float(S["attention_z"]), 0.1)
        rev = c[1].number_input("Review z", 0.5, 5.0, float(S["review_z"]), 0.1)
        lrc = c[2].number_input("Thermal L/R observation (deg C)", 0.1, 3.0, float(state.scoring()["thermal"]["lr_flag_c"]), 0.1)
        if st.form_submit_button("Apply thresholds"):
            order = ["walk", "jog", "run", "hsr", "sprint"]
            vals = [0.0] + [edges[b_] for b_ in order[1:]]
            if any(vals[i] >= vals[i + 1] for i in range(len(vals) - 1)):
                st.error("Band lower edges must increase from jog to sprint.")
            else:
                for i, b_ in enumerate(order):
                    hi = vals[i + 1] if i + 1 < len(vals) else pr["bands"]["sprint"][1]
                    ov[f"presets.{p}.bands.{b_}"] = [vals[i], hi]
                ov["efforts.min_dwell_s"] = float(dwell)
                ov["accel_events.threshold_ms2"] = float(acc)
                ov["accel_events.min_duration_s"] = float(accd)
                ov["tactical.min_edge_passes"] = int(edge)
                st.session_state["threshold_overrides"] = ov
                so = dict(st.session_state["scoring_overrides"])
                so.update({"monitoring.attention_z": float(att), "monitoring.review_z": float(rev),
                           "thermal.lr_flag_c": float(lrc)})
                st.session_state["scoring_overrides"] = so
                st.rerun()
    if st.session_state["threshold_overrides"] or st.session_state["scoring_overrides"]:
        st.caption("Active overrides: " + ", ".join(list(st.session_state["threshold_overrides"]) +
                                                    list(st.session_state["scoring_overrides"])))
        if st.button("Restore config defaults", key="dc_thr_reset"):
            st.session_state["threshold_overrides"] = {}
            st.session_state["scoring_overrides"] = {}
            st.rerun()


def body(b, f):
    t1, t2, t3, t4 = st.tabs(["Simulation", "Thresholds", "Validation & browser", "Run history"])
    with t1:
        dataset_controls(b)
    with t2:
        threshold_controls()
    with t3:
        rep = b.validation
        (st.success if rep.ok else st.error)(f"Validation: {len(rep.checks) - len(rep.failures)} of {len(rep.checks)} checks passed.")
        st.dataframe(rep.to_frame(), hide_index=True, width="stretch")
        name = st.selectbox("Table", list(b.tables()), key="dc_table")
        df = b.tables()[name]
        st.caption(f"{len(df):,} rows x {df.shape[1]} columns; provenance: "
                   f"{', '.join(sorted(map(str, df['provenance'].unique()))) if 'provenance' in df and len(df) else 'n/a'}")
        st.dataframe(df.head(500), width="stretch")
        if st.button(f"Prepare {name}.csv", key="dc_tprep"):
            st.download_button(f"Download {name}.csv", df.to_csv(index=False).encode("utf-8"), f"{name}.csv", "text/csv",
                               key="dc_tcsv")
    with t4:
        try:
            from core.persistence import read_table
            st.markdown("**Generated datasets (data/app.db)**")
            st.dataframe(read_table("dataset_runs"), hide_index=True, width="stretch")
            st.markdown("**Scenario runs**")
            st.dataframe(read_table("scenario_runs"), hide_index=True, width="stretch")
        except Exception as exc:
            st.caption(f"Persistence unavailable: {exc}")


state.page("Data & Simulation Control", body, "Scenario, seed, duration, thresholds, validation and export")
