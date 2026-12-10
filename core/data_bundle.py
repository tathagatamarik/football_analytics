"""DataBundle: the single shared dataset every page reads. Built once per configuration and cached."""
from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from config.settings import load_thresholds
from core.schema import TABLE_SPECS
from core.sources import CSVSource, DataSource, SimulatedSource
from utils.data_validation import ValidationReport, validate_tables
from utils.helpers import frame_hash
from utils.preprocessing import fill_short_gaps

TABLE_NAMES = tuple(TABLE_SPECS.keys())
CATEGORY_COLS = ("session_id", "player_id", "team_id", "speed_band", "activity_class", "provenance")


@dataclass
class DataBundle:
    meta: dict
    players: pd.DataFrame
    sessions: pd.DataFrame
    gps: pd.DataFrame
    imu_summary: pd.DataFrame
    imu_windows: pd.DataFrame
    movement_events: pd.DataFrame
    biomech_features: pd.DataFrame
    biomech_daily: pd.DataFrame
    thermal: pd.DataFrame
    match_events: pd.DataFrame
    load_history: pd.DataFrame
    scenario_log: pd.DataFrame
    fusion_demo: pd.DataFrame
    validation: ValidationReport = field(default_factory=ValidationReport)

    # ---- convenience -------------------------------------------------------------------------
    @property
    def key(self) -> str:
        m = self.meta
        return f"{m['seed']}|{m['scenario']}|{m['duration_min']}|{m.get('targets', '')}"

    @property
    def match_session_id(self) -> str:
        return str(self.meta["match_session_id"])

    def tables(self) -> dict[str, pd.DataFrame]:
        return {n: getattr(self, n) for n in TABLE_NAMES}

    def full_res_sessions(self) -> pd.DataFrame:
        return self.sessions[self.sessions["has_full_res"].astype(bool)].sort_values("day_index")

    def player_label(self, pid: str) -> str:
        row = self.players[self.players["player_id"] == pid]
        return f"{pid} ({row['position'].iloc[0]})" if len(row) else pid

    def memory_mb(self) -> float:
        return sum(df.memory_usage(deep=True).sum() for df in self.tables().values()) / 1e6

    def hash(self) -> str:
        return frame_hash(_plain(df) for df in self.tables().values())

    # ---- export ------------------------------------------------------------------------------
    def export_csv(self, folder: str | Path) -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for name, df in self.tables().items():
            _plain(df).to_csv(folder / f"{name}.csv", index=False)
        (folder / "meta.json").write_text(json.dumps(self.meta, default=str, indent=2), encoding="utf-8")
        return folder

    def csv_bytes(self) -> dict[str, bytes]:
        return {name: _plain(df).to_csv(index=False).encode("utf-8") for name, df in self.tables().items()}

    def export_zip(self, tables: tuple[str, ...] | None = None) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for name, b in self.csv_bytes().items():
                if tables is None or name in tables:
                    zf.writestr(f"{name}.csv", b)
            zf.writestr("meta.json", json.dumps(self.meta, default=str, indent=2))
        return buf.getvalue()


def _plain(df: pd.DataFrame) -> pd.DataFrame:
    """Undo categorical dtypes for serialisation."""
    out = df.copy()
    for c in out.columns:
        if isinstance(out[c].dtype, pd.CategoricalDtype):
            out[c] = out[c].astype(str)
    return out


def _optimise(df: pd.DataFrame) -> pd.DataFrame:
    for c in CATEGORY_COLS:
        if c in df.columns and len(df) > 5000:
            df[c] = df[c].astype("category")
    return df


def build_bundle(source: DataSource) -> DataBundle:
    """Assemble, gap-fill, validate and dtype-optimise the bundle from any DataSource."""
    sessions = source.load_sessions()
    sessions["has_full_res"] = sessions["has_full_res"].astype(str).str.lower().isin(["true", "1"])
    full_res = sessions.loc[sessions["has_full_res"], "session_id"].tolist()
    gps, imu, win, mov, bio, ev = [], [], [], [], [], []
    for sid in full_res:
        gps.append(source.load_gps(sid))
        im = source.load_imu(sid)
        imu.append(im["imu_summary"]); win.append(im["imu_windows"]); mov.append(im["movement_events"])
        bio.append(source.load_biomech(sid))
        ev.append(source.load_events(sid))

    def cat(frames, name):
        frames = [f for f in frames if f is not None and len(f)]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(TABLE_SPECS[name]))

    thermal = cat([source.load_thermal(s) for s in sessions["session_id"]], "thermal")
    thresholds = load_thresholds()
    gps_df = cat(gps, "gps")
    gps_df, long_gaps = fill_short_gaps(gps_df, max_gap_s=thresholds["validation"]["max_interp_gap_s"])
    tables = {
        "players": source.load_players(), "sessions": sessions, "gps": gps_df, "imu_summary": cat(imu, "imu_summary"),
        "imu_windows": cat(win, "imu_windows"), "movement_events": cat(mov, "movement_events"),
        "biomech_features": cat(bio, "biomech_features"), "biomech_daily": source.load_biomech_daily(),
        "thermal": thermal, "match_events": cat(ev, "match_events"), "load_history": source.load_history(),
        "scenario_log": source.load_scenario_log(), "fusion_demo": source.load_fusion_demo(),
    }
    for c in ("success", "progressive"):
        if c in tables["match_events"].columns:
            tables["match_events"][c] = tables["match_events"][c].astype(str).str.lower().isin(["true", "1"])
    tables["players"]["is_starter"] = tables["players"]["is_starter"].astype(str).str.lower().isin(["true", "1"])
    rep = validate_tables(tables, thresholds)
    rep.add("gaps > max_interp_gap_s flagged", "gps", long_gaps == 0, f"{long_gaps} long gaps left as NaN")
    tables = {k: _optimise(v) for k, v in tables.items()}
    meta = source.load_meta()
    return DataBundle(meta=meta, validation=rep, **tables)


def build_simulated_bundle(seed: int = 42, scenario: str = "baseline", duration_min: float = 20,
                           targets: list[str] | None = None) -> DataBundle:
    return build_bundle(SimulatedSource(seed, scenario, duration_min, targets))


def load_csv_bundle(folder: str | Path) -> DataBundle:
    return build_bundle(CSVSource(folder))
