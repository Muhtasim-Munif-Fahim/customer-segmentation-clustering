"""Cluster profiling: interpret segments by their feature characteristics."""

from __future__ import annotations

import pandas as pd
import numpy as np


def profile_clusters(df: pd.DataFrame, labels: pd.Series, numeric_cols: list[str] | None = None) -> pd.DataFrame:
    df = df.copy()
    df["cluster"] = labels.values
    cols = numeric_cols or df.select_dtypes(include=[np.number]).columns.tolist()
    if "cluster" in cols:
        cols.remove("cluster")
    profile = df.groupby("cluster")[cols].agg(["mean", "std", "median"])
    profile.columns = [f"{col}_{stat}" for col, stat in profile.columns]
    profile = profile.round(2)
    profile["size"] = df.groupby("cluster").size()
    profile["pct"] = (profile["size"] / len(df) * 100).round(1)
    return profile.T


def describe_clusters(profile: pd.DataFrame) -> list[dict]:
    cluster_cols = [c for c in profile.columns if str(c).startswith("cluster_") or isinstance(c, (int, float, np.integer))]
    descriptions = []
    for col in cluster_cols:
        top_features = profile[col].sort_values(ascending=False).head(5)
        descriptions.append({
            "cluster": str(col),
            "size": int(profile.loc["size", col]) if "size" in profile.index else 0,
            "pct": float(profile.loc["pct", col]) if "pct" in profile.index else 0.0,
            "top_features": top_features.index.tolist()[:3],
        })
    return descriptions
