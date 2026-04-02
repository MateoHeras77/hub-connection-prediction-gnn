"""End-to-end pipeline: data generation, feature engineering, training, evaluation.

Can be run directly via `uv run python -m src.pipeline` or as the
`run-pipeline` console script.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from src.etl import build_network, hold_out_edges
from src.features import build_edge_dataset, build_node_feature_matrix, compute_graph_features
from src.models import (
    GCNLinkPredictor,
    evaluate_gnn,
    prepare_pyg_data,
    rank_candidate_connections,
    train_gnn,
    train_node2vec,
    train_node2vec_classifier,
)
from src.utils import DATA_DIR, get_device, set_seed


def main(seed: int = 42) -> None:
    """Run the full pipeline."""
    set_seed(seed)
    device = get_device()
    print(f"Using device: {device}")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Generate synthetic network
    # ------------------------------------------------------------------
    print("\n[1/6] Generating synthetic YYZ hub network...")
    G, node_df, edge_df = build_network(seed=seed)
    print(f"  Nodes: {G.number_of_nodes()}  |  Edges: {G.number_of_edges()}")

    # Save raw data
    DATA_DIR.mkdir(exist_ok=True)
    node_df.to_csv(DATA_DIR / "nodes.csv", index=False)
    edge_df.to_csv(DATA_DIR / "edges.csv", index=False)
    print("  Saved nodes.csv and edges.csv to data/")

    # ------------------------------------------------------------------
    # 2. Hold out edges for evaluation
    # ------------------------------------------------------------------
    print("\n[2/6] Splitting edges for link-prediction evaluation...")
    G_train, pos_edges, neg_edges = hold_out_edges(G, frac=0.15, seed=seed)
    print(f"  Training edges: {G_train.number_of_edges()}")
    print(f"  Held-out positives: {len(pos_edges)}  |  Negatives: {len(neg_edges)}")

    # ------------------------------------------------------------------
    # 3. Compute graph features
    # ------------------------------------------------------------------
    print("\n[3/6] Computing graph structural features...")
    graph_feat_df = compute_graph_features(G_train)
    X, feature_names, node_to_idx = build_node_feature_matrix(node_df, graph_feat_df)
    idx_to_node = {v: k for k, v in node_to_idx.items()}
    print(f"  Feature matrix shape: {X.shape}")
    print(f"  Features: {feature_names}")

    # ------------------------------------------------------------------
    # 4. Node2Vec baseline
    # ------------------------------------------------------------------
    print("\n[4/6] Training Node2Vec embeddings + logistic regression...")
    t0 = time.time()
    embeddings = train_node2vec(G_train, dimensions=64, seed=seed)

    # Split held-out into train/test for the classifier
    split = len(pos_edges) // 2
    clf, n2v_metrics = train_node2vec_classifier(
        embeddings,
        pos_train=pos_edges[:split],
        neg_train=neg_edges[:split],
        pos_test=pos_edges[split:],
        neg_test=neg_edges[split:],
    )
    print(f"  Node2Vec training time: {time.time() - t0:.1f}s")
    print(f"  Metrics: {json.dumps({k: round(v, 4) for k, v in n2v_metrics.items()})}")

    # ------------------------------------------------------------------
    # 5. GNN link predictor
    # ------------------------------------------------------------------
    print("\n[5/6] Training GCN link predictor...")
    t0 = time.time()
    data, pos_ei, neg_ei = prepare_pyg_data(G_train, X, node_to_idx, pos_edges, neg_edges)
    model, losses = train_gnn(
        data, pos_ei, neg_ei,
        in_channels=X.shape[1],
        hidden_channels=64,
        out_channels=32,
        epochs=200,
        lr=0.01,
        device=device,
    )
    gnn_metrics = evaluate_gnn(model, data, pos_ei, neg_ei, device=device)
    print(f"  GNN training time: {time.time() - t0:.1f}s")
    print(f"  Final loss: {losses[-1]:.4f}")
    print(f"  Metrics: {json.dumps({k: round(v, 4) for k, v in gnn_metrics.items()})}")

    # ------------------------------------------------------------------
    # 6. Rank candidate new connections
    # ------------------------------------------------------------------
    print("\n[6/6] Ranking candidate new connections...")
    candidates = rank_candidate_connections(
        model, data, G, node_to_idx, idx_to_node, top_k=20, device=device
    )
    candidates.to_csv(DATA_DIR / "candidate_connections.csv", index=False)
    print(candidates.to_string(index=False))

    print("\n" + "=" * 60)
    print("Pipeline complete. Results saved to data/")


if __name__ == "__main__":
    main()
