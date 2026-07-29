"""Tests for clustering and profiling."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data_generation import generate_customer_data
from preprocessing import preprocess_for_clustering
from clustering import kmeans_clustering, find_optimal_k, compute_silhouette


class TestClustering:
    def test_kmeans_returns_labels(self):
        df = generate_customer_data(100)
        X, _ = preprocess_for_clustering(df, exclude_cols=["segment_hint"])
        labels, model = kmeans_clustering(X, n_clusters=3)
        assert len(labels) == 100
        assert labels.nunique() == 3

    def test_optimal_k_returns_dict(self):
        df = generate_customer_data(100)
        X, _ = preprocess_for_clustering(df, exclude_cols=["segment_hint"])
        results = find_optimal_k(X, k_range=range(2, 5))
        assert len(results) == 3

    def test_silhouette_computation(self):
        df = generate_customer_data(100)
        X, _ = preprocess_for_clustering(df, exclude_cols=["segment_hint"])
        labels, _ = kmeans_clustering(X, n_clusters=3)
        score = compute_silhouette(X, labels)
        assert -1.0 <= score <= 1.0
