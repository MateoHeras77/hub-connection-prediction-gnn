# Graph Neural Network for Hub Connection Prediction at YYZ

## Overview

Use graph-based machine learning (Node2Vec or a simple GNN) to model the YYZ route network and predict optimal new connections. The airport network is represented as a graph where nodes are airports and edges are routes, enabling structural pattern discovery.

## Objective

Recommend new route connections through YYZ hub based on network topology and traffic patterns, supporting network planning decisions.

## Data

All data is **simulated**:

- **Route network**: Synthetic airport graph with nodes (airports) and edges (routes) reflecting a realistic hub-and-spoke structure centered on YYZ.
- **Node features**: Simulated airport attributes (size category, region, demand level, connectivity degree).
- **Edge features**: Generated route metrics (frequency, average load factor, seasonal demand).
- **Missing links**: Held-out connections to serve as prediction targets.

## Approach

1. Generate a synthetic airport network graph with realistic hub-and-spoke properties.
2. Compute graph features: degree centrality, betweenness, clustering coefficient.
3. Train Node2Vec embeddings to learn structural representations of airports.
4. Alternatively, build a simple GNN (Graph Convolutional Network) for link prediction.
5. Evaluate link prediction accuracy on held-out routes.
6. Rank candidate new connections by predicted score and analyze recommendations.

## Impact

Brings cutting-edge graph ML to aviation network planning, identifying structurally optimal route additions for the YYZ hub.
