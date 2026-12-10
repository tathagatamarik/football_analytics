"""DataSource interface and implementations (simulated, CSV)."""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

from core.schema import TABLE_SPECS

SESSION_TABLES = ("gps", "imu_summary", "movement_events", "biomech_features", "match_events")


class DataSource(ABC):
    """Boundary between data producers (simulator, CSV export, future devices) and analytics."""

    @abstractmethod
    def load_meta(self) -> dict: ...

    @abstractmethod
    def load_players(self) -> pd.DataFrame: ...

    @abstractmethod
    def load_sessions(self) -> pd.DataFrame: ...

    @abstractmethod
    def load_gps(self, session_id: str) -> pd.DataFrame: ...

    @abstractmethod
    def load_imu(self, session_id: str) -> dict[str, pd.DataFrame]:
        """Returns {"imu_summary", "imu_windows", "movement_events"} for the session."""

    @abstractmethod
    def load_biomech(self, session_id: str) -> pd.DataFrame: ...

    @abstractmethod
    def load_thermal(self, session_id: str) -> pd.DataFrame: ...

    @abstractmethod
    def load_events(self, session_id: str) -> pd.DataFrame: ...

    @abstractmethod
    def load_history(self) -> pd.DataFrame: ...

    @abstractmethod
    def load_biomech_daily(self) -> pd.DataFrame: ...

    @abstractmethod
    def load_scenario_log(self) -> pd.DataFrame: ...

    @abstractmethod
    def load_fusion_demo(self) -> pd.DataFrame: ...


class _TableSource(DataSource):
    """Serves slices from an in-memory dict of full tables."""

    def __init__(self, tables: dict[str, pd.DataFrame], meta: dict):
        self._t = tables
        self._meta = meta

    def _slice(self, name: str, session_id: str) -> pd.DataFrame:
        df = self._t.get(name, pd.DataFrame(columns=list(TABLE_SPECS.get(name, {}))))
        if "session_id" not in df.columns or df.empty:
            return df.copy()
        return df[df["session_id"].astype(str) == session_id].reset_index(drop=True)

    def load_meta(self) -> dict:
        return dict(self._meta)

    def load_players(self) -> pd.DataFrame:
        return self._t["players"].copy()

    def load_sessions(self) -> pd.DataFrame:
        return self._t["sessions"].copy()

    def load_gps(self, session_id: str) -> pd.DataFrame:
        return self._slice("gps", session_id)

    def load_imu(self, session_id: str) -> dict[str, pd.DataFrame]:
        mov = self._slice("movement_events", session_id)
        win = self._t.get("imu_windows", pd.DataFrame())
        if not win.empty:
            win = win[win["event_id"].astype(str).str.startswith(f"{session_id}-")].reset_index(drop=True)
        return {"imu_summary": self._slice("imu_summary", session_id), "imu_windows": win, "movement_events": mov}

    def load_biomech(self, session_id: str) -> pd.DataFrame:
        return self._slice("biomech_features", session_id)

    def load_thermal(self, session_id: str) -> pd.DataFrame:
        return self._slice("thermal", session_id)

    def load_events(self, session_id: str) -> pd.DataFrame:
        return self._slice("match_events", session_id)

    def load_history(self) -> pd.DataFrame:
        return self._t["load_history"].copy()

    def load_biomech_daily(self) -> pd.DataFrame:
        return self._t["biomech_daily"].copy()

    def load_scenario_log(self) -> pd.DataFrame:
        return self._t["scenario_log"].copy()

    def load_fusion_demo(self) -> pd.DataFrame:
        return self._t["fusion_demo"].copy()


class SimulatedSource(_TableSource):
    """Generates the full dataset once from (seed, scenario, duration, targets)."""

    def __init__(self, seed: int = 42, scenario: str = "baseline", duration_min: float = 20,
                 targets: list[str] | None = None):
        from simulation.generate import generate_dataset  # simulation only behind this boundary

        tables = generate_dataset(seed, scenario, duration_min, targets)
        meta = tables.pop("meta").iloc[0].to_dict()
        super().__init__(tables, meta)


class CSVSource(_TableSource):
    """Reads a folder written by DataBundle.export_csv (one CSV per table + meta.json)."""

    DTYPES = {"player_id": str, "receiver_id": str, "session_id": str, "event_id": str, "team_id": str}

    def __init__(self, folder: str | Path):
        folder = Path(folder)
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        tables = {}
        for name in TABLE_SPECS:
            f = folder / f"{name}.csv"
            if f.exists():
                df = pd.read_csv(f, dtype=self.DTYPES, keep_default_na=True)
                for c in ("receiver_id", "session_id", "parameters", "opponent", "baseline_flags"):
                    if c in df.columns:
                        df[c] = df[c].fillna("")
                tables[name] = df
            else:
                tables[name] = pd.DataFrame(columns=list(TABLE_SPECS[name]))
        super().__init__(tables, meta)
