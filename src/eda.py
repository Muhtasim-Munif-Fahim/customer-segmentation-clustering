"""Exploratory data analysis for customer data."""

from __future__ import annotations

import pandas as pd
import numpy as np


def describe_dataset(df: pd.DataFrame) -> dict:
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isna().sum().to_dict(),
        "missing_pct": (df.isna().mean() * 100).round(2).to_dict(),
        "numeric_stats": df.describe().to_dict(),
    }


def detect_skewed_features(df: pd.DataFrame, threshold: float = 1.0) -> list[str]:
    numeric = df.select_dtypes(include=[np.number])
    return [col for col in numeric.columns if abs(numeric[col].skew()) > threshold]


def suggest_preprocessing(df: pd.DataFrame) -> dict:
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    skewed = detect_skewed_features(df)
    return {
        "numeric_columns": num_cols,
        "categorical_columns": cat_cols,
        "skewed_features": skewed,
        "suggest_log_transform": skewed,
        "suggest_scaling": num_cols,
    }
