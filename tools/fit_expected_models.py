"""Fit the xG model and the xT grid on StatsBomb open data compacted by sb_fetch (one parquet file per match).

    python tools/fit_expected_models.py --data C:/path/to/compact

Writes config/expected_models/xg_model.json and config/expected_models/xt_grid.json with the fitted values and their checks
(cross-validated by match: log loss, Brier score, AUC, calibration by xG band, and the same scores for StatsBomb's own
xG on the same shots as a reference). The event data itself is not copied into the repository.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from match_analysis import xmodels as xm  # noqa: E402

SX, SY = 105.0 / 120.0, 68.0 / 80.0


def load(data: Path) -> pd.DataFrame:
    files = sorted((data / "m").glob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def shot_table(ev: pd.DataFrame) -> pd.DataFrame:
    sh = ev[ev["type"] == "Shot"].copy()
    sh["x_m"], sh["y_m"] = sh["x"] * SX, sh["y"] * SY
    dist, ang = xm.shot_geometry(sh["x_m"], sh["y_m"])
    sh["dist"], sh["ang"] = dist, ang
    n_cone, near = [], []
    for x, y, ff in zip(sh["x_m"], sh["y_m"], sh["ff"]):
        pl = json.loads(ff) if isinstance(ff, str) else []
        opp = np.array([[p[0] * SX, p[1] * SY] for p in pl if p[2] == 0 and p[3] == 0])
        a, b = xm.defenders(x, y, opp if len(opp) else None)
        n_cone.append(a); near.append(b)
    sh["n_cone"], sh["near"] = n_cone, near
    sh["has_ff"] = sh["ff"].map(lambda s: isinstance(s, str) and len(json.loads(s)) > 0)
    return sh


def scores(y, p):
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return {"log_loss": round(float(log_loss(y, p)), 4), "brier": round(float(brier_score_loss(y, p)), 4),
            "auc": round(float(roc_auc_score(y, p)), 4), "mean_pred": round(float(p.mean()), 4),
            "goal_rate": round(float(np.mean(y)), 4)}


def fit_xg(sh: pd.DataFrame) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    pens = sh[sh["kind"] == "Penalty"]
    op = sh[(sh["kind"] == "Open Play") & (sh["body"] != "Head") & sh["has_ff"]].reset_index(drop=True)
    X = xm.xg_features(op["dist"], op["ang"], op["n_cone"], op["near"])
    y = op["ok"].astype(int).to_numpy()
    oof = np.zeros(len(op))
    for tr, te in GroupKFold(5).split(X, y, op["match_id"]):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        m = LogisticRegression(C=1.0, max_iter=2000).fit((X[tr] - mu) / sd, y[tr])
        oof[te] = m.predict_proba((X[te] - mu) / sd)[:, 1]
    mu, sd = X.mean(0), X.std(0) + 1e-9
    m = LogisticRegression(C=1.0, max_iter=2000).fit((X - mu) / sd, y)
    bands = pd.cut(oof, [0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0])
    calib = (pd.DataFrame({"band": bands.astype(str), "pred": oof, "goal": y}).groupby("band", observed=True)
             .agg(shots=("goal", "size"), mean_xg=("pred", "mean"), goal_rate=("goal", "mean")).round(3).reset_index())
    sb = op["sb_xg"].to_numpy(float)
    ok = ~np.isnan(sb)
    return {"features": xm.XG_FEATURES, "mean": mu.tolist(), "scale": sd.tolist(), "coef": m.coef_[0].tolist(),
            "intercept": float(m.intercept_[0]), "penalty_xg": round(float(pens["ok"].mean()), 3) if len(pens) else 0.76,
            "n_shots": int(len(op)), "n_goals": int(y.sum()), "n_matches": int(op["match_id"].nunique()),
            "n_penalties": int(len(pens)),
            "cv_by_match": scores(y, oof), "statsbomb_xg_same_shots": scores(y[ok], sb[ok]),
            "calibration": calib.to_dict("records"),
            "training": "open-play foot shots with a freeze frame; headers, free kicks, corners and penalties excluded",
            "competitions": sorted(op["comp"].unique().tolist()), "fitted": str(date.today()), "source": xm.ATTRIBUTION}


def fit_xt_grid(ev: pd.DataFrame) -> dict:
    mv = ev[ev["type"].isin(["Pass", "Carry"])]
    mv = mv[~mv.get("kind", pd.Series(index=mv.index, dtype=object)).isin(["Throw-in", "Corner", "Free Kick", "Kick Off", "Goal Kick"]) | (mv["type"] == "Carry")]
    sh = ev[(ev["type"] == "Shot") & (ev["kind"] != "Penalty")]
    grid = xm.fit_xt(mv["x"] * SX, mv["y"] * SY, mv["ex"] * SX, mv["ey"] * SY, mv["ok"].astype(bool),
                     sh["x"] * SX, sh["y"] * SY, sh["ok"].astype(bool))
    return {"grid": np.round(grid, 5).tolist(), "nx": grid.shape[1], "ny": grid.shape[0],
            "n_moves": int(len(mv)), "n_shots": int(len(sh)), "n_matches": int(ev["match_id"].nunique()),
            "note": "open-play passes and carries; set pieces excluded. Attacking towards x = 105 on 105 x 68.",
            "fitted": str(date.today()), "source": xm.ATTRIBUTION}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=str(xm.MODEL_DIR))
    a = ap.parse_args(argv)
    ev = load(Path(a.data))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sh = shot_table(ev)
    xg = fit_xg(sh)
    (out / "xg_model.json").write_text(json.dumps(xg, indent=1), encoding="utf-8")
    xt = fit_xt_grid(ev)
    (out / "xt_grid.json").write_text(json.dumps(xt, indent=1), encoding="utf-8")
    print(json.dumps({k: xg[k] for k in ("n_shots", "n_goals", "n_matches", "penalty_xg", "cv_by_match",
                                         "statsbomb_xg_same_shots")}, indent=1))
    print(pd.DataFrame(xg["calibration"]).to_string(index=False))
    g = np.array(xt["grid"])
    print("xT max", g.max().round(3), "at", np.unravel_index(g.argmax(), g.shape), "own box", g[:, 0].mean().round(4))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
