"""Feature engineering: graph-level and node-level features.

Computes structural features (centrality, clustering, etc.) and prepares
feature matrices for ML models.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

from src.utils import REGIONS, SIZE_CATEGORIES


def compute_graph_features(G: nx.Graph) -> pd.DataFrame:
    """Compute structural graph features for every node.

    Features computed:
        - degree_centrality
        - betweenness_centrality
        - closeness_centrality
        - clustering_coefficient
        - pagerank
        - degree
    """
    degree_c = nx.degree_centrality(G)
    between_c = nx.betweenness_centrality(G)
    close_c = nx.closeness_centrality(G)
    clustering = nx.clustering(G)
    pagerank = nx.pagerank(G)

    records = []
    for node in G.nodes():
        records.append(
            {
                "airport": node,
                "degree": G.degree(node),
                "degree_centrality": round(degree_c[node], 6),
                "betweenness_centrality": round(between_c[node], 6),
                "closeness_centrality": round(close_c[node], 6),
                "clustering_coefficient": round(clustering[node], 6),
                "pagerank": round(pagerank[node], 6),
            }
        )
    return pd.DataFrame(records)


def build_node_feature_matrix(
    node_df: pd.DataFrame, graph_feat_df: pd.DataFrame
) -> tuple[np.ndarray, list[str], dict[str, int]]:
    """Merge node attributes with graph features and return a numeric matrix.

    Returns
    -------
    X : np.ndarray of shape (n_nodes, n_features)
        Scaled feature matrix.
    feature_names : list[str]
        Column names for interpretation.
    node_to_idx : dict[str, int]
        Mapping from airport IATA code to row index.
    """
    merged = node_df.merge(graph_feat_df, on="airport")

    # Encode categoricals
    region_enc = LabelEncoder().fit(REGIONS)
    size_enc = LabelEncoder().fit(SIZE_CATEGORIES)
    merged["region_enc"] = region_enc.transform(merged["region"])
    merged["size_enc"] = size_enc.transform(merged["size_category"])

    feature_cols = [
        "demand_level",
        "region_enc",
        "size_enc",
        "degree",
        "degree_centrality",
        "betweenness_centrality",
        "closeness_centrality",
        "clustering_coefficient",
        "pagerank",
    ]

    X = merged[feature_cols].values.astype(np.float32)
    scaler = MinMaxScaler()
    X = scaler.fit_transform(X)

    node_to_idx = {code: i for i, code in enumerate(merged["airport"])}

    return X, feature_cols, node_to_idx


def edge_feature_vector(
    u: str, v: str, X: np.ndarray, node_to_idx: dict[str, int]
) -> np.ndarray:
    """Create a feature vector for an edge by combining endpoint features.

    Uses element-wise product and absolute difference (Hadamard + L1).
    """
    xu = X[node_to_idx[u]]
    xv = X[node_to_idx[v]]
    return np.concatenate([xu * xv, np.abs(xu - xv)])


def build_edge_dataset(
    pos_edges: list[tuple[str, str]],
    neg_edges: list[tuple[str, str]],
    X: np.ndarray,
    node_to_idx: dict[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Build feature matrix and labels for link prediction.

    Returns
    -------
    X_edges : np.ndarray of shape (n_samples, 2 * n_features)
    y : np.ndarray of shape (n_samples,)  — 1 for positive, 0 for negative.
    """
    rows = []
    labels = []
    for u, v in pos_edges:
        rows.append(edge_feature_vector(u, v, X, node_to_idx))
        labels.append(1)
    for u, v in neg_edges:
        rows.append(edge_feature_vector(u, v, X, node_to_idx))
        labels.append(0)
    return np.array(rows, dtype=np.float32), np.array(labels, dtype=np.float32)
