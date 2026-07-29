#!/usr/bin/env python3
"""Run customer segmentation pipeline and print results."""

from __future__ import annotations

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from pipeline import run_pipeline


def main() -> int:
    print("=" * 50)
    print("Customer Segmentation Pipeline")
    print("=" * 50)

    results = run_pipeline(output_dir="output", n_samples=1000)

    print(f"\nOptimal clusters (k): {results['optimal_k']}")
    print(f"Silhouette score: {results['silhouette_score']:.4f}")
    print(f"\nCluster breakdown:")
    for c in results["clusters"]:
        print(f"  Cluster {c['cluster']}: {c['pct']}% ({c['size']} customers)")
    print(f"\nPCA variance explained: {sum(results['pca_variance_ratio']):.2%}")

    results_path = Path("output/results.json")
    print(f"\nFull results saved to: {results_path.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
