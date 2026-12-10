"""Module 7 - passing networks, centrality, progression and rule-based tactical insights."""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from utils.helpers import normalise_frame


def team_passes(events: pd.DataFrame, team_id: str) -> pd.DataFrame:
    p = events[(events["type"] == "pass") & (events["team_id"].astype(str) == team_id)].copy()
    p = normalise_frame(p)
    end = normalise_frame(p.rename(columns={"x": "_x", "y": "_y"}).rename(columns={"end_x": "x", "end_y": "y"}))
    p["end_nx"], p["end_ny"] = end["nx"].values, end["ny"].values
    return p


def passing_network(events: pd.DataFrame, team_id: str, min_edge: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nodes and edges from passes.

    Node position = mean of (pass origin as passer, pass end as receiver) in the normalised frame;
    involvement = passes made + passes received (completed). Edge count = completed passes on the
    directed pair; success_rate = completed / attempted on that pair. Edges below min_edge are dropped.
    """
    p = team_passes(events, team_id)
    if p.empty:
        return pd.DataFrame(), pd.DataFrame()
    comp = p[p["success"]]
    a = p.groupby("player_id").agg(made=("success", "sum"), attempted=("success", "size"))
    r = comp.groupby("receiver_id").size().rename("received")
    pos_pass = p[["player_id", "nx", "ny"]].rename(columns={"player_id": "pid"})
    pos_recv = comp[["receiver_id", "end_nx", "end_ny"]].rename(columns={"receiver_id": "pid", "end_nx": "nx", "end_ny": "ny"})
    pos = pd.concat([pos_pass, pos_recv]).groupby("pid")[["nx", "ny"]].mean()
    nodes = pos.join(a, how="left").join(r, how="left").fillna({"made": 0, "attempted": 0, "received": 0})
    nodes["involvement"] = nodes["made"] + nodes["received"]
    nodes["completion"] = nodes["made"] / nodes["attempted"].replace(0, np.nan)
    nodes = nodes.reset_index().rename(columns={"pid": "player_id"})
    pairs = p.groupby(["player_id", "receiver_id"]).agg(attempts=("success", "size"), count=("success", "sum")).reset_index()
    pairs["success_rate"] = pairs["count"] / pairs["attempts"]
    edges = pairs[pairs["count"] >= min_edge].rename(columns={"player_id": "passer", "receiver_id": "receiver"})
    return nodes, edges.reset_index(drop=True)


def centrality(edges_all: pd.DataFrame, node_ids: list[str]) -> pd.DataFrame:
    """Weighted degree (sum of in+out completed passes), betweenness (distance = 1/count) and
    eigenvector centrality (undirected, weight = count) computed with networkx."""
    G = nx.DiGraph()
    G.add_nodes_from(node_ids)
    for e in edges_all.itertuples():
        if e.count > 0:
            G.add_edge(e.passer, e.receiver, weight=float(e.count), distance=1.0 / float(e.count))
    deg = dict(G.degree(weight="weight"))
    btw = nx.betweenness_centrality(G, weight="distance", normalized=True) if G.number_of_edges() else {n: 0.0 for n in G}
    U = G.to_undirected()
    for u, v in U.edges():
        w = (G[u][v]["weight"] if G.has_edge(u, v) else 0) + (G[v][u]["weight"] if G.has_edge(v, u) else 0)
        U[u][v]["weight"] = w
    try:
        eig = nx.eigenvector_centrality_numpy(U, weight="weight") if U.number_of_edges() else {n: 0.0 for n in U}
    except Exception:  # disconnected or degenerate graphs
        eig = {n: 0.0 for n in U}
    return pd.DataFrame({"player_id": list(G.nodes), "degree": [deg.get(n, 0.0) for n in G.nodes],
                         "betweenness": [btw.get(n, 0.0) for n in G.nodes],
                         "eigenvector": [abs(eig.get(n, 0.0)) for n in G.nodes]})


def all_pairs(events: pd.DataFrame, team_id: str) -> pd.DataFrame:
    _, e = passing_network(events, team_id, min_edge=1)
    return e


def player_tactical_table(events: pd.DataFrame, team_id: str, min_edge: int = 3) -> pd.DataFrame:
    """Per player: passes, completion, received, progressive passes, centrality."""
    nodes, _ = passing_network(events, team_id, min_edge)
    if nodes.empty:
        return nodes
    cen = centrality(all_pairs(events, team_id), nodes["player_id"].tolist())
    p = team_passes(events, team_id)
    prog = p[p["progressive"] & p["success"]].groupby("player_id").size().rename("progressive_passes")
    out = nodes.merge(cen, on="player_id", how="left").merge(prog, on="player_id", how="left")
    out["progressive_passes"] = out["progressive_passes"].fillna(0).astype(int)
    out["provenance"] = "algorithmic_estimate"
    return out.sort_values("involvement", ascending=False).reset_index(drop=True)


def team_metrics(events: pd.DataFrame, team_id: str) -> dict:
    p = team_passes(events, team_id)
    n_pos = events.loc[events["team_id"].astype(str) == team_id, "possession_id"].nunique()
    pairs = all_pairs(events, team_id)
    nodes = set(p["player_id"]) | set(p["receiver_id"])
    n = len(nodes)
    density = len(pairs[pairs["count"] > 0]) / (n * (n - 1)) if n > 1 else 0.0
    return {"passes": int(len(p)), "completion": float(p["success"].mean()) if len(p) else np.nan,
            "progressive": int((p["progressive"] & p["success"]).sum()),
            "progressive_per_possession": float((p["progressive"] & p["success"]).sum() / n_pos) if n_pos else 0.0,
            "density": float(density), "possessions": int(n_pos)}


def insights(table: pd.DataFrame, edges: pd.DataFrame, metrics: dict, low_pct: float = 20) -> list[dict]:
    """Rule-based insights (METHODOLOGY.md section 7)."""
    out: list[dict] = []
    if table.empty:
        return out
    top = table.sort_values("betweenness", ascending=False).iloc[0]
    out.append({"title": "Most influential connector", "player_id": top["player_id"],
                "text": f"{top['player_id']} has the highest betweenness centrality ({top['betweenness']:.2f}): "
                        f"the most passing routes run through this player."})
    if not edges.empty:
        e = edges.sort_values("count", ascending=False).iloc[0]
        out.append({"title": "Strongest connection", "player_id": e["passer"],
                    "text": f"{e['passer']} to {e['receiver']}: {int(e['count'])} completed passes "
                            f"({e['success_rate'] * 100:.0f}% success on the pair)."})
    outfield = table[table["involvement"] > 0]
    thr = np.percentile(outfield["involvement"], low_pct) if len(outfield) else 0
    low = outfield[outfield["involvement"] < thr]
    if len(low):
        out.append({"title": "Low involvement", "player_id": ",".join(low["player_id"]),
                    "text": f"Below the {low_pct:.0f}th percentile of involvement ({thr:.0f}): "
                            + ", ".join(f"{r.player_id} ({int(r.involvement)})" for r in low.itertuples()) + "."})
    out.append({"title": "Team connectivity", "player_id": "",
                "text": f"Graph density {metrics['density']:.2f} (share of possible directed passing pairs used)."})
    out.append({"title": "Attacking progression", "player_id": "",
                "text": f"{metrics['progressive']} completed progressive passes, "
                        f"{metrics['progressive_per_possession']:.2f} per possession; completion {metrics['completion'] * 100:.0f}%."})
    return out
