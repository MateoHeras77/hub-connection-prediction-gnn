"""ETL module: synthetic airport network generation.

Generates a realistic hub-and-spoke network centered on YYZ with simulated
node features (airport attributes) and edge features (route metrics).
"""

from __future__ import annotations

import random
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from src.utils import (
    ALL_AIRPORTS,
    AIRPORT_REGION_MAP,
    DOMESTIC_AIRPORTS,
    HUB,
    INTERNATIONAL_AIRPORTS,
    REGIONS,
    SIZE_CATEGORIES,
    set_seed,
)


def _assign_size_category(code: str) -> str:
    """Assign an airport size category based on heuristics."""
    large_hubs = {HUB, "JFK", "LAX", "ORD", "LHR", "CDG", "FRA", "DXB", "PEK", "NRT", "SIN", "HKG"}
    medium_hubs = {
        "MIA", "SFO", "AMS", "ICN", "DOH", "GRU", "MEX", "YVR", "YUL",
        "YYC", "JNB", "CAI", "EZE", "CUN",
    }
    small_hubs = {"YOW", "YWG", "YEG", "YHZ", "YQB", "BOG", "LIM", "SCL", "PTY", "ADD", "NAS", "SJU"}
    if code in large_hubs:
        return "Large Hub"
    if code in medium_hubs:
        return "Medium Hub"
    if code in small_hubs:
        return "Small Hub"
    return "Non-Hub"


def _demand_level(size: str, rng: np.random.Generator) -> float:
    """Return a simulated demand level [0, 1] correlated with airport size."""
    base = {"Large Hub": 0.8, "Medium Hub": 0.55, "Small Hub": 0.35, "Non-Hub": 0.15}
    return float(np.clip(base[size] + rng.normal(0, 0.08), 0.05, 1.0))


def generate_node_features(rng: np.random.Generator) -> pd.DataFrame:
    """Create a DataFrame of airport node features."""
    records: list[dict[str, Any]] = []
    for code in ALL_AIRPORTS:
        size = _assign_size_category(code)
        records.append(
            {
                "airport": code,
                "region": AIRPORT_REGION_MAP.get(code, "North America"),
                "size_category": size,
                "demand_level": round(_demand_level(size, rng), 3),
                "is_hub": code == HUB,
            }
        )
    return pd.DataFrame(records)


def _build_hub_spoke_edges(rng: np.random.Generator) -> list[tuple[str, str]]:
    """Build a hub-and-spoke edge list centered on YYZ."""
    edges: set[tuple[str, str]] = set()

    # YYZ connects to all domestic and most international airports
    for ap in DOMESTIC_AIRPORTS:
        edges.add((HUB, ap))

    for ap in INTERNATIONAL_AIRPORTS:
        if rng.random() < 0.85:
            edges.add((HUB, ap))

    # Secondary hub connections (spoke-to-spoke via large airports)
    secondary_hubs = ["JFK", "LAX", "ORD", "LHR", "FRA", "DXB"]
    for hub2 in secondary_hubs:
        candidates = [a for a in ALL_AIRPORTS if a != hub2 and a != HUB]
        n_links = rng.integers(4, 10)
        for target in rng.choice(candidates, size=n_links, replace=False):
            pair = tuple(sorted([hub2, target]))
            edges.add(pair)  # type: ignore[arg-type]

    # Random spoke-to-spoke connections (organic routes)
    all_non_hub = [a for a in ALL_AIRPORTS if a != HUB]
    n_random = rng.integers(15, 30)
    for _ in range(n_random):
        a, b = rng.choice(all_non_hub, size=2, replace=False)
        edges.add(tuple(sorted([a, b])))  # type: ignore[arg-type]

    return list(edges)


def generate_edge_features(
    edges: list[tuple[str, str]], node_df: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """Generate simulated route-level features for each edge."""
    demand_map = dict(zip(node_df["airport"], node_df["demand_level"]))
    records: list[dict[str, Any]] = []
    for src, dst in edges:
        avg_demand = (demand_map.get(src, 0.3) + demand_map.get(dst, 0.3)) / 2
        weekly_freq = int(np.clip(rng.poisson(lam=7 * avg_demand * 10), 1, 70))
        load_factor = float(np.clip(rng.normal(0.78 + avg_demand * 0.1, 0.06), 0.40, 0.98))
        seasonal_var = float(np.clip(rng.normal(0.15, 0.05), 0.02, 0.40))
        records.append(
            {
                "source": src,
                "target": dst,
                "weekly_frequency": weekly_freq,
                "avg_load_factor": round(load_factor, 3),
                "seasonal_demand_variation": round(seasonal_var, 3),
            }
        )
    return pd.DataFrame(records)


def build_network(seed: int = 42) -> tuple[nx.Graph, pd.DataFrame, pd.DataFrame]:
    """Build the full synthetic YYZ airport network.

    Returns
    -------
    G : nx.Graph
        The airport network graph with node and edge attributes.
    node_df : pd.DataFrame
        Airport-level features.
    edge_df : pd.DataFrame
        Route-level features.
    """
    rng = np.random.default_rng(seed)
    set_seed(seed)

    node_df = generate_node_features(rng)
    edges = _build_hub_spoke_edges(rng)
    edge_df = generate_edge_features(edges, node_df, rng)

    G = nx.Graph()
    for _, row in node_df.iterrows():
        G.add_node(
            row["airport"],
            region=row["region"],
            size_category=row["size_category"],
            demand_level=row["demand_level"],
            is_hub=row["is_hub"],
        )

    for _, row in edge_df.iterrows():
        G.add_edge(
            row["source"],
            row["target"],
            weekly_frequency=row["weekly_frequency"],
            avg_load_factor=row["avg_load_factor"],
            seasonal_demand_variation=row["seasonal_demand_variation"],
        )

    return G, node_df, edge_df


def hold_out_edges(
    G: nx.Graph, frac: float = 0.15, seed: int = 42
) -> tuple[nx.Graph, list[tuple[str, str]], list[tuple[str, str]]]:
    """Remove a fraction of edges for link-prediction evaluation.

    Ensures the residual graph remains connected.

    Returns
    -------
    G_train : nx.Graph
        Graph with held-out edges removed.
    pos_edges : list
        Held-out positive edges (existing routes removed).
    neg_edges : list
        Sampled negative edges (non-existing routes) of equal size.
    """
    rng = random.Random(seed)
    edges = list(G.edges())
    rng.shuffle(edges)

    n_holdout = max(1, int(len(edges) * frac))
    G_train = G.copy()
    pos_edges: list[tuple[str, str]] = []

    for u, v in edges:
        if len(pos_edges) >= n_holdout:
            break
        G_train.remove_edge(u, v)
        if nx.is_connected(G_train):
            pos_edges.append((u, v))
        else:
            G_train.add_edge(u, v, **G[u][v])

    # Sample negative edges
    non_edges = list(nx.non_edges(G))
    rng.shuffle(non_edges)
    neg_edges = non_edges[: len(pos_edges)]

    return G_train, pos_edges, neg_edges
