"""Model definitions: Node2Vec embeddings and GNN link predictor.

Provides two approaches for link prediction:
1. Node2Vec + logistic regression (classical graph ML baseline).
2. Graph Convolutional Network (GCN) for end-to-end link prediction.
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from torch_geometric.utils import from_networkx, negative_sampling


# ---------------------------------------------------------------------------
# Node2Vec approach
# ---------------------------------------------------------------------------

def train_node2vec(
    G: nx.Graph,
    dimensions: int = 64,
    walk_length: int = 30,
    num_walks: int = 200,
    p: float = 1.0,
    q: float = 1.0,
    workers: int = 1,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Train Node2Vec embeddings on the airport graph.

    Returns a dict mapping airport IATA codes to embedding vectors.
    """
    from node2vec import Node2Vec

    node2vec = Node2Vec(
        G,
        dimensions=dimensions,
        walk_length=walk_length,
        num_walks=num_walks,
        p=p,
        q=q,
        workers=workers,
        seed=seed,
        quiet=True,
    )
    model = node2vec.fit(window=10, min_count=1, batch_words=4)

    embeddings: dict[str, np.ndarray] = {}
    for node in G.nodes():
        embeddings[node] = model.wv[node]
    return embeddings


def node2vec_edge_features(
    embeddings: dict[str, np.ndarray],
    edges: list[tuple[str, str]],
) -> np.ndarray:
    """Compute edge features from Node2Vec embeddings (Hadamard product)."""
    rows = []
    for u, v in edges:
        rows.append(embeddings[u] * embeddings[v])
    return np.array(rows, dtype=np.float32)


def train_node2vec_classifier(
    embeddings: dict[str, np.ndarray],
    pos_train: list[tuple[str, str]],
    neg_train: list[tuple[str, str]],
    pos_test: list[tuple[str, str]],
    neg_test: list[tuple[str, str]],
) -> tuple[LogisticRegression, dict[str, float]]:
    """Train a logistic regression classifier on Node2Vec edge features.

    Returns the fitted model and a metrics dict.
    """
    X_train = node2vec_edge_features(embeddings, pos_train + neg_train)
    y_train = np.array([1] * len(pos_train) + [0] * len(neg_train))

    X_test = node2vec_edge_features(embeddings, pos_test + neg_test)
    y_test = np.array([1] * len(pos_test) + [0] * len(neg_test))

    clf = LogisticRegression(max_iter=500, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "avg_precision": average_precision_score(y_test, y_prob),
    }
    return clf, metrics


# ---------------------------------------------------------------------------
# GNN approach
# ---------------------------------------------------------------------------

class GCNLinkPredictor(nn.Module):
    """Two-layer Graph Convolutional Network for link prediction."""

    def __init__(self, in_channels: int, hidden_channels: int = 64, out_channels: int = 32):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.3, training=self.training)
        x = self.conv2(x, edge_index)
        return x

    def decode(self, z: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Dot-product decoder for edge scores."""
        src = z[edge_index[0]]
        dst = z[edge_index[1]]
        return (src * dst).sum(dim=-1)

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, pos_edge_index: torch.Tensor, neg_edge_index: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x, edge_index)
        pos_score = self.decode(z, pos_edge_index)
        neg_score = self.decode(z, neg_edge_index)
        return pos_score, neg_score


def prepare_pyg_data(
    G_train: nx.Graph,
    node_features: np.ndarray,
    node_to_idx: dict[str, int],
    pos_edges: list[tuple[str, str]],
    neg_edges: list[tuple[str, str]],
) -> tuple[Data, torch.Tensor, torch.Tensor]:
    """Convert networkx graph and edge lists to PyG Data objects.

    Returns
    -------
    data : torch_geometric.data.Data
        Training graph with node features and edge_index.
    pos_edge_index : torch.Tensor
        Positive test edges as (2, n) tensor.
    neg_edge_index : torch.Tensor
        Negative test edges as (2, n) tensor.
    """
    # Build edge_index from training graph
    edges_src, edges_dst = [], []
    for u, v in G_train.edges():
        ui, vi = node_to_idx[u], node_to_idx[v]
        edges_src.extend([ui, vi])
        edges_dst.extend([vi, ui])

    edge_index = torch.tensor([edges_src, edges_dst], dtype=torch.long)
    x = torch.tensor(node_features, dtype=torch.float)

    data = Data(x=x, edge_index=edge_index)

    # Test edges
    pos_src = [node_to_idx[u] for u, v in pos_edges]
    pos_dst = [node_to_idx[v] for u, v in pos_edges]
    neg_src = [node_to_idx[u] for u, v in neg_edges]
    neg_dst = [node_to_idx[v] for u, v in neg_edges]

    pos_edge_index = torch.tensor([pos_src, pos_dst], dtype=torch.long)
    neg_edge_index = torch.tensor([neg_src, neg_dst], dtype=torch.long)

    return data, pos_edge_index, neg_edge_index


def train_gnn(
    data: Data,
    pos_edge_index: torch.Tensor,
    neg_edge_index: torch.Tensor,
    in_channels: int,
    hidden_channels: int = 64,
    out_channels: int = 32,
    epochs: int = 200,
    lr: float = 0.01,
    device: torch.device | None = None,
) -> tuple[GCNLinkPredictor, list[float]]:
    """Train the GCN link predictor.

    Returns the trained model and per-epoch loss history.
    """
    if device is None:
        device = torch.device("cpu")

    model = GCNLinkPredictor(in_channels, hidden_channels, out_channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    data = data.to(device)
    pos_edge_index = pos_edge_index.to(device)

    losses: list[float] = []

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()

        # Sample negative edges for training
        neg_train_edge = negative_sampling(
            edge_index=data.edge_index,
            num_nodes=data.num_nodes,
            num_neg_samples=data.edge_index.size(1) // 2,
        ).to(device)

        # Use a subset of training edges as positive supervision
        perm = torch.randperm(data.edge_index.size(1) // 2)
        n_pos = min(len(perm), neg_train_edge.size(1))
        pos_train_edge = data.edge_index[:, perm[:n_pos]]

        pos_score, neg_score = model(data.x, data.edge_index, pos_train_edge, neg_train_edge[:, :n_pos])

        pos_loss = F.binary_cross_entropy_with_logits(pos_score, torch.ones_like(pos_score))
        neg_loss = F.binary_cross_entropy_with_logits(neg_score, torch.zeros_like(neg_score))
        loss = pos_loss + neg_loss

        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    return model, losses


@torch.no_grad()
def evaluate_gnn(
    model: GCNLinkPredictor,
    data: Data,
    pos_edge_index: torch.Tensor,
    neg_edge_index: torch.Tensor,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Evaluate GNN link prediction on held-out edges."""
    if device is None:
        device = torch.device("cpu")

    model.eval()
    data = data.to(device)
    pos_edge_index = pos_edge_index.to(device)
    neg_edge_index = neg_edge_index.to(device)

    z = model.encode(data.x, data.edge_index)
    pos_score = torch.sigmoid(model.decode(z, pos_edge_index)).cpu().numpy()
    neg_score = torch.sigmoid(model.decode(z, neg_edge_index)).cpu().numpy()

    y_true = np.concatenate([np.ones(len(pos_score)), np.zeros(len(neg_score))])
    y_score = np.concatenate([pos_score, neg_score])
    y_pred = (y_score >= 0.5).astype(int)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_score),
        "avg_precision": average_precision_score(y_true, y_score),
    }


@torch.no_grad()
def rank_candidate_connections(
    model: GCNLinkPredictor,
    data: Data,
    G_full: nx.Graph,
    node_to_idx: dict[str, int],
    idx_to_node: dict[int, str],
    top_k: int = 20,
    device: torch.device | None = None,
) -> pd.DataFrame:
    """Score all non-existing edges and return top-k candidates.

    Returns a DataFrame with columns: source, target, score.
    """
    import pandas as pd

    if device is None:
        device = torch.device("cpu")

    model.eval()
    data = data.to(device)
    z = model.encode(data.x, data.edge_index)

    candidates = []
    for u, v in nx.non_edges(G_full):
        ui, vi = node_to_idx[u], node_to_idx[v]
        edge_idx = torch.tensor([[ui], [vi]], dtype=torch.long).to(device)
        score = torch.sigmoid(model.decode(z, edge_idx)).item()
        candidates.append({"source": u, "target": v, "score": round(score, 4)})

    df = pd.DataFrame(candidates).sort_values("score", ascending=False).head(top_k).reset_index(drop=True)
    return df
