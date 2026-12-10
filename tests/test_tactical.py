"""Pass-event consistency with GPS, passing network and centrality on a known graph."""
from __future__ import annotations

import numpy as np
import pandas as pd

from analytics import tactical_engine as tac


def test_pass_locations_match_passer_gps(bundle):
    ev = bundle.match_events
    passes = ev[ev["type"] == "pass"]
    g = bundle.gps[bundle.gps["session_id"] == bundle.match_session_id]
    gi = g.set_index(["player_id", "t"])[["x", "y"]]
    gi.index = gi.index.set_levels(gi.index.levels[0].astype(str), level=0)
    d = []
    for r in passes.itertuples():
        key = (str(r.player_id), float(r.t))
        if key in gi.index:
            x, y = gi.loc[key]
            d.append(np.hypot(x - r.x, y - r.y))
    d = np.array(d)
    assert len(d) >= 0.95 * len(passes)
    # GNSS noise sigma ~0.4 m plus smoothing: positions agree within noise
    assert np.median(d) < 1.0 and np.percentile(d, 95) < 2.5


def test_passers_and_receivers_exist(bundle):
    ev = bundle.match_events
    ids = set(bundle.players["player_id"].astype(str))
    assert set(ev["player_id"].astype(str)) <= ids
    rec = ev.loc[ev["type"] == "pass", "receiver_id"].dropna().astype(str)
    assert set(rec[rec != ""]) <= ids
    p = ev[ev["type"] == "pass"]
    assert (p["team_id"].astype(str) == p["player_id"].astype(str).str[:3]).all()
    assert (p["receiver_id"].astype(str).str[:3] == p["team_id"].astype(str)).all()


def _events(pairs: list[tuple[str, str, int]]) -> pd.DataFrame:
    rows = []
    t = 0
    for a, b, n in pairs:
        for _ in range(n):
            rows.append({"t": t, "period": 1, "team_id": "HOM", "type": "pass", "player_id": a, "receiver_id": b,
                         "x": 50.0, "y": 34.0, "end_x": 52.0, "end_y": 34.0, "success": True, "progressive": False,
                         "possession_id": 1})
            t += 1
    return pd.DataFrame(rows)


def test_centrality_star_graph():
    # star: hub C connects to four leaves both ways; leaves never pass to each other
    pairs = [(leaf, "C", 3) for leaf in "ABDE"] + [("C", leaf, 3) for leaf in "ABDE"]
    ev = _events(pairs)
    e = tac.all_pairs(ev, "HOM")
    c = tac.centrality(e, list("ABCDE")).set_index("player_id")
    assert c["betweenness"].idxmax() == "C" and np.isclose(c.loc["C", "betweenness"], 1.0)
    assert np.allclose(c.loc[list("ABDE"), "betweenness"], 0.0)
    assert np.isclose(c.loc["C", "degree"], 24) and np.isclose(c.loc["A", "degree"], 6)
    assert c["eigenvector"].idxmax() == "C"


def test_centrality_path_graph():
    # path A <-> B <-> C: B lies on all shortest paths between A and C
    ev = _events([("A", "B", 2), ("B", "A", 2), ("B", "C", 2), ("C", "B", 2)])
    c = tac.centrality(tac.all_pairs(ev, "HOM"), list("ABC")).set_index("player_id")
    assert np.isclose(c.loc["B", "betweenness"], 1.0) and np.isclose(c.loc["A", "betweenness"], 0.0)


def test_network_edge_threshold_and_success_rate():
    ev = _events([("A", "B", 4), ("B", "A", 1)])
    ev.loc[ev.index[0], "success"] = False
    nodes, edges = tac.passing_network(ev, "HOM", min_edge=3)
    assert len(edges) == 1
    e = edges.iloc[0]
    assert (e["passer"], e["receiver"], e["count"], e["attempts"]) == ("A", "B", 3, 4)
    assert np.isclose(e["success_rate"], 0.75)
    n = nodes.set_index("player_id")
    assert n.loc["A", "made"] == 3 and n.loc["B", "received"] == 3


def test_insights_cover_required_rules(bundle, thresholds):
    t = tac.player_tactical_table(bundle.match_events, "HOM", 1)
    _, e = tac.passing_network(bundle.match_events, "HOM", 1)
    titles = {i["title"] for i in tac.insights(t, e, tac.team_metrics(bundle.match_events, "HOM"))}
    assert {"Most influential connector", "Strongest connection", "Team connectivity", "Attacking progression"} <= titles
