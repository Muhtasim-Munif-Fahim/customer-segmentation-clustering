"""Synthetic customer data generation for clustering practice."""

from __future__ import annotations

import numpy as np
import pandas as pd


RANDOM_SEED = 42


def generate_customer_data(n_samples: int = 1000, random_state: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    n = n_samples

    age = rng.integers(18, 70, n)
    annual_income = rng.normal(60000, 25000, n).clip(15000, 200000)
    spending_score = rng.integers(1, 100, n)
    membership_months = rng.integers(1, 72, n)
    avg_transaction = rng.exponential(50, n) + 20
    num_transactions = rng.poisson(5, n).clip(1, 50)
    online_ratio = rng.beta(2, 5, n)
    return_rate = rng.beta(1, 5, n)
    discount_usage = rng.beta(2, 3, n) * 100
    weekend_shopper = rng.binomial(1, 0.4, n).astype(bool)

    # Create some cluster structure
    cluster_a = (age > 40) & (annual_income > 70000)
    cluster_b = (age < 30) & (spending_score > 60)
    cluster_c = (annual_income < 35000) & (membership_months > 24)

    df = pd.DataFrame({
        "age": age,
        "annual_income": annual_income.round(2),
        "spending_score": spending_score,
        "membership_months": membership_months,
        "avg_transaction": avg_transaction.round(2),
        "num_transactions": num_transactions,
        "online_ratio": online_ratio.round(3),
        "return_rate": return_rate.round(3),
        "discount_usage_pct": discount_usage.round(1),
        "weekend_shopper": weekend_shopper,
        "segment_hint": np.select(
            [cluster_a, cluster_b, cluster_c],
            ["high_value", "young_spender", "budget_loyal"],
            default="general",
        ),
    })
    return df
