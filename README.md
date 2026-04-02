# Graph Neural Network for Hub Connection Prediction at YYZ

Predict optimal new route connections through Toronto Pearson International Airport (YYZ) using graph-based machine learning. The airport network is modeled as a graph where nodes are airports and edges are routes, enabling structural pattern discovery for network planning.

## Approach

1. **Synthetic Network Generation** — Realistic hub-and-spoke airport graph centered on YYZ with simulated node/edge features (demand, load factor, seasonality).
2. **Graph Feature Engineering** — Degree centrality, betweenness, closeness, clustering coefficient, PageRank.
3. **Node2Vec Baseline** — Learn structural embeddings and train a logistic regression link predictor.
4. **GCN Link Predictor** — Two-layer Graph Convolutional Network with dot-product decoder for end-to-end link prediction.
5. **Candidate Ranking** — Score all non-existing edges and recommend top new connections.

## Project Structure

```
hub-connection-prediction-gnn/
├── src/
│   ├── __init__.py
│   ├── etl.py          # Synthetic data generation & train/test split
│   ├── features.py     # Graph features & feature matrices
│   ├── models.py       # Node2Vec + GCN link predictor
│   ├── utils.py        # Constants, seeds, device detection
│   └── pipeline.py     # End-to-end pipeline
├── notebooks/
│   └── 01_exploration_and_analysis.ipynb
├── data/               # Generated CSVs (gitignored)
├── pyproject.toml
└── README.md
```

## Quick Start

```bash
# Set up environment
uv sync

# Run the full pipeline
uv run python -m src.pipeline

# Launch notebooks
uv run jupyter notebook notebooks/
```

## Key Dependencies

- **PyTorch** + **PyTorch Geometric** — GCN implementation
- **NetworkX** — Graph construction and analysis
- **Node2Vec** — Structural embedding baseline
- **Plotly** — Interactive visualizations
- **SHAP** — Model explainability
- **scikit-learn** — Classical ML utilities

## Data

All data is **simulated**. The synthetic network contains ~50 airports and ~120 routes with realistic hub-and-spoke topology. Node features include region, size category, and demand level. Edge features include weekly frequency, load factor, and seasonal variation.

## Results

Results are presented in the Jupyter notebooks with:
- Network topology visualizations
- Model comparison (Node2Vec vs. GCN)
- SHAP feature importance analysis
- Top recommended new route connections
- Executive summary with business insights
