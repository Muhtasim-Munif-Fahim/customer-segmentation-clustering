"""Data preprocessing: scaling, encoding, and preparation for clustering."""

from __future__ import annotations

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA


def preprocess_for_clustering(
    df: pd.DataFrame,
    scale_method: str = "standard",
    exclude_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    exclude = set(exclude_cols or [])
    feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude]

    scaler = StandardScaler() if scale_method == "standard" else MinMaxScaler()
    scaled = scaler.fit_transform(df[feature_cols])
    scaled_df = pd.DataFrame(scaled, columns=feature_cols, index=df.index)

    meta = {"scaler": scaler, "features": feature_cols, "method": scale_method}
    return scaled_df, meta


def apply_pca(X: pd.DataFrame, n_components: int | None = None, variance_retained: float = 0.95) -> tuple[pd.DataFrame, PCA]:
    n = n_components or min(X.shape[1], X.shape[0])
    pca = PCA(n_components=n)
    transformed = pca.fit_transform(X)
    cols = [f"PC{i+1}" for i in range(transformed.shape[1])]
    result = pd.DataFrame(transformed, columns=cols, index=X.index)
    return result, pca
