"""Main pipeline: runs the full customer segmentation workflow."""

from __future__ import annotations

import json
from pathlib import Path

from data_generation import generate_customer_data
from eda import describe_dataset, suggest_preprocessing
from preprocessing import preprocess_for_clustering, apply_pca
from clustering import kmeans_clustering, find_optimal_k, compute_silhouette
from profiling import profile_clusters, describe_clusters


def run_pipeline(output_dir: str | Path = "output", n_samples: int = 1000) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    df = generate_customer_data(n_samples=n_samples)
    eda_report = describe_dataset(df)
    preproc_suggestions = suggest_preprocessing(df)

    scaled_df, _ = preprocess_for_clustering(df, scale_method="standard", exclude_cols=["segment_hint"])
    pca_df, pca_model = apply_pca(scaled_df, n_components=3)
    k_analysis = find_optimal_k(scaled_df, k_range=range(2, 9))

    best_k = max(k_analysis, key=lambda k: k_analysis[k]["silhouette"])
    labels, model = kmeans_clustering(scaled_df, n_clusters=best_k)

    df["cluster"] = labels.values
    profile = profile_clusters(df, labels)
    cluster_desc = describe_clusters(profile)

    results = {
        "n_samples": n_samples,
        "optimal_k": int(best_k),
        "silhouette_score": float(k_analysis[best_k]["silhouette"]),
        "clusters": cluster_desc,
        "pca_variance_ratio": [round(v, 4) for v in pca_model.explained_variance_ratio_],
        "k_analysis": k_analysis,
        "features_used": list(scaled_df.columns),
    }

    (output / "results.json").write_text(json.dumps(results, indent=2, default=str))
    df.to_csv(output / "customer_data_with_clusters.csv", index=False)
    return results
