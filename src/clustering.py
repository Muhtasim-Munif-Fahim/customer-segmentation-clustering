"""Clustering algorithms: K-Means, Hierarchical, DBSCAN."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score


def kmeans_clustering(
    X: pd.DataFrame, n_clusters: int = 5, random_state: int = 42
) -> tuple[pd.Series, KMeans]:
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto")
    labels = model.fit_predict(X)
    return pd.Series(labels, index=X.index, name="cluster"), model


def hierarchical_clustering(
    X: pd.DataFrame, n_clusters: int = 5, linkage: str = "ward"
) -> tuple[pd.Series, AgglomerativeClustering]:
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
    labels = model.fit_predict(X)
    return pd.Series(labels, index=X.index, name="cluster"), model


def dbscan_clustering(
    X: pd.DataFrame, eps: float = 0.5, min_samples: int = 5
) -> tuple[pd.Series, DBSCAN]:
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(X)
    return pd.Series(labels, index=X.index, name="cluster"), model


def compute_silhouette(X: pd.DataFrame, labels: pd.Series) -> float:
    n_unique = labels.nunique()
    if n_unique < 2 or n_unique >= len(labels):
        return -1.0
    return float(silhouette_score(X, labels))


def find_optimal_k(
    X: pd.DataFrame, k_range: range = range(2, 11), random_state: int = 42
) -> dict:
    results = {}
    for k in k_range:
        labels, _ = kmeans_clustering(X, n_clusters=k, random_state=random_state)
        sil = compute_silhouette(X, labels)
        inertia = KMeans(n_clusters=k, random_state=random_state, n_init="auto").fit(X).inertia_
        results[k] = {"silhouette": round(sil, 4), "inertia": round(inertia, 2)}
    return results
