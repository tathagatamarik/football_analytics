"""SQLite persistence (data/app.db): generated datasets, scenario runs and report history.

The database is local and optional: if it cannot be written (read-only file system on a cloud host),
callers fall back silently and the app keeps working.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from config.settings import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS dataset_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_utc TEXT NOT NULL,
    source TEXT, seed INTEGER, scenario TEXT, duration_min REAL, targets TEXT,
    bundle_key TEXT, build_seconds REAL, n_players INTEGER, n_sessions INTEGER, gps_rows INTEGER,
    validation_ok INTEGER
);
CREATE TABLE IF NOT EXISTS scenario_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_run_id INTEGER, scenario_id TEXT, player_id TEXT, parameters TEXT, applied_at TEXT
);
CREATE TABLE IF NOT EXISTS report_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_utc TEXT NOT NULL, kind TEXT, subject TEXT, bundle_key TEXT, filename TEXT, n_bytes INTEGER
);
"""


def connect(path: Path | str = DB_PATH) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    return con


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log_run(bundle, path: Path | str = DB_PATH) -> int:
    m = bundle.meta
    with closing(connect(path)) as con, con:
        cur = con.execute(
            "INSERT INTO dataset_runs (created_utc, source, seed, scenario, duration_min, targets, bundle_key, "
            "build_seconds, n_players, n_sessions, gps_rows, validation_ok) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (_now(), m.get("source", "simulated"), int(m["seed"]), m["scenario"], float(m["duration_min"]),
             json.dumps(m.get("targets", "")), bundle.key, float(m.get("build_seconds", 0) or 0),
             len(bundle.players), len(bundle.sessions), len(bundle.gps), int(bundle.validation.ok)))
        run_id = int(cur.lastrowid)
        for r in bundle.scenario_log.itertuples():
            con.execute("INSERT INTO scenario_runs (dataset_run_id, scenario_id, player_id, parameters, applied_at) "
                        "VALUES (?,?,?,?,?)", (run_id, r.scenario_id, str(r.player_id), str(r.parameters), str(r.applied_at)))
    return run_id


def log_report(kind: str, subject: str, bundle_key: str, filename: str, n_bytes: int, path: Path | str = DB_PATH) -> None:
    with closing(connect(path)) as con, con:
        con.execute("INSERT INTO report_history (created_utc, kind, subject, bundle_key, filename, n_bytes) VALUES (?,?,?,?,?,?)",
                    (_now(), kind, subject, bundle_key, filename, int(n_bytes)))


def read_table(name: str, limit: int = 50, path: Path | str = DB_PATH) -> pd.DataFrame:
    if name not in {"dataset_runs", "scenario_runs", "report_history"}:
        raise ValueError(name)
    with closing(connect(path)) as con:
        return pd.read_sql_query(f"SELECT * FROM {name} ORDER BY id DESC LIMIT ?", con, params=(limit,))
