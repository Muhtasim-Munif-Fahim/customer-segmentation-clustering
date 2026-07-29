"""Tests for data generation and EDA."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data_generation import generate_customer_data
from eda import describe_dataset, detect_skewed_features


class TestDataGeneration:
    def test_generates_expected_rows(self):
        df = generate_customer_data(n_samples=100)
        assert len(df) == 100

    def test_has_expected_columns(self):
        df = generate_customer_data()
        expected = {"age", "annual_income", "spending_score", "membership_months",
                     "avg_transaction", "num_transactions", "online_ratio", "segment_hint"}
        assert expected.issubset(set(df.columns))

    def test_segment_hint_present(self):
        df = generate_customer_data()
        assert "segment_hint" in df.columns


class TestEDA:
    def test_describe_returns_keys(self):
        df = generate_customer_data(50)
        report = describe_dataset(df)
        assert "shape" in report
        assert "missing" in report

    def test_skew_detection(self):
        df = generate_customer_data(200)
        skewed = detect_skewed_features(df)
        assert isinstance(skewed, list)
