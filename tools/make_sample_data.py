"""Write the bundled sample CSVs (data/sample/) from the default seed in demo duration.

The full demo bundle is ~30 MB as CSV, so the sample is trimmed to stay under 10 MB:
full-resolution tables keep the selected match only (training sessions keep their daily history,
thermal and biomechanics aggregates), and IMU event windows keep one event per type per player.

Usage:  python tools/make_sample_data.py [--out data/sample]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import SETTINGS  # noqa: E402
from core.data_bundle import _plain, build_simulated_bundle  # noqa: E402


def make_sample(out: Path, seed: int = SETTINGS.simulation.default_seed, duration: float = SETTINGS.simulation.demo_duration_min):
    b = build_simulated_bundle(seed, "baseline", duration)
    msid = b.match_session_id
    t = {k: _plain(v) for k, v in b.tables().items()}
    t["sessions"]["has_full_res"] = t["sessions"]["session_id"] == msid
    for name in ("gps", "imu_summary", "movement_events", "biomech_features"):
        t[name] = t[name][t[name]["session_id"] == msid]
    keep = (t["movement_events"][t["movement_events"]["event_id"].isin(t["imu_windows"]["event_id"].unique())]
            .groupby(["player_id", "type"]).head(1)["event_id"])
    t["imu_windows"] = t["imu_windows"][t["imu_windows"]["event_id"].isin(set(keep))]
    out.mkdir(parents=True, exist_ok=True)
    total = 0
    for name, df in t.items():
        p = out / f"{name}.csv"
        df.to_csv(p, index=False)
        total += p.stat().st_size
    meta = dict(b.meta)
    meta["sample_note"] = "Trimmed sample: match-only full-resolution tables; one IMU window per event type per player."
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return total


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "sample"))
    a = ap.parse_args()
    n = make_sample(Path(a.out))
    print(f"wrote {n / 1e6:.2f} MB to {a.out}")
