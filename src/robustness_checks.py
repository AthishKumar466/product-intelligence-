"""Robustness checks for the AIPW estimate of late delivery on repeat purchase.

estimate_delivery_uplift.py reports one specification. This script re-runs the
same estimator -- same covariates, cross-fitted gradient-boosting nuisance
models, propensity clipping and bootstrap, imported from that script -- under
alternative, defensible analysis choices, to show how much the headline
number depends on them:

  1. Outcome definition. repeat_purchase counts ANY later order, but about a
     third of repeat customers placed all of their later orders BEFORE their
     first order was delivered (often the same day, likely a split basket). The
     lateness of a delivery cannot cause an order placed before it arrived, so
     the stricter outcome counts only re-orders placed after the first order
     was delivered.
  2. Time as a confounder. Late deliveries cluster in particular months
     (November 2017, Black Friday: ~14% late vs ~3-5% in mid-2017), and
     customers from later months also had less time to re-order. Adding the
     first-order month to the covariates adjusts for both.
  3. Fixed follow-up window. Counting only re-orders within the censoring
     window (247 days) of the first purchase gives every customer the same
     observation period.
  4. Calendar-day lateness. order_estimated_delivery_date is always midnight,
     so first_order_delivery_delay > 0 counts parcels delivered ON the
     promised day as late. The calendar-day definition treats the promised
     day as on time.

Population: the same delivered, non-censored first orders as
estimate_delivery_uplift.py (read from modeling_table.csv, same row order,
so the cross-fitting folds match).

Writes data/processed/robustness_results.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from build_modeling_table import CENSOR_QUANTILE
from estimate_delivery_uplift import (
    CATEGORICAL_COVARIATES,
    NUMERIC_COVARIATES,
    PROPENSITY_CLIP,
    bootstrap_ci,
    compute_aipw_scores,
    cross_fitted_nuisances,
    load_population,
)

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"


def load_order_history():
    """Every order with its customer_unique_id, ranked by purchase time."""
    orders = pd.read_csv(
        RAW / "olist_orders_dataset.csv",
        parse_dates=[
            "order_purchase_timestamp",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    )
    customers = pd.read_csv(RAW / "olist_customers_dataset.csv")
    history = orders.merge(
        customers[["customer_id", "customer_unique_id"]], on="customer_id", how="left"
    ).sort_values(["customer_unique_id", "order_purchase_timestamp"])
    history["order_rank"] = history.groupby("customer_unique_id").cumcount() + 1
    return history


def censor_window_days(history):
    """Same rule as build_modeling_table.py: a quantile of the 1st -> 2nd order gap."""
    first = history[history["order_rank"] == 1].set_index("customer_unique_id")
    second = history[history["order_rank"] == 2].set_index("customer_unique_id")
    gap = (
        second["order_purchase_timestamp"] - first.loc[second.index, "order_purchase_timestamp"]
    ).dt.days
    return int(np.ceil(gap.quantile(CENSOR_QUANTILE)))


def build_population(history, window):
    df = load_population()  # delivered first orders; adds the repo's `late` flag

    first = history[history["order_rank"] == 1][
        [
            "customer_unique_id",
            "order_purchase_timestamp",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ]
    ]
    df = df.merge(first, on="customer_unique_id", how="left")  # left merge keeps row order

    later = history[history["order_rank"] >= 2][["customer_unique_id", "order_purchase_timestamp"]]
    later = later.rename(columns={"order_purchase_timestamp": "later_ts"}).merge(
        df[["customer_unique_id", "order_purchase_timestamp", "order_delivered_customer_date"]],
        on="customer_unique_id",
    )
    later["after_delivery"] = later["later_ts"] > later["order_delivered_customer_date"]
    later["in_window"] = (later["later_ts"] - later["order_purchase_timestamp"]).dt.days <= window
    later["same_day"] = (
        later["later_ts"].dt.normalize() == later["order_purchase_timestamp"].dt.normalize()
    )
    per_customer = later.assign(
        after_and_in_window=later["after_delivery"] & later["in_window"]
    ).groupby("customer_unique_id").agg(
        any_in_window=("in_window", "max"),
        any_after=("after_delivery", "max"),
        any_after_in_window=("after_and_in_window", "max"),
        all_same_day=("same_day", "min"),
    )
    df = df.merge(per_customer, on="customer_unique_id", how="left")
    for col in ["any_in_window", "any_after", "any_after_in_window", "all_same_day"]:
        df[col] = df[col].astype("boolean").fillna(False).astype(bool)

    df["repeat_in_window"] = df["any_in_window"].astype(int)
    df["repeat_after_delivery"] = df["any_after"].astype(int)
    df["repeat_after_delivery_in_window"] = df["any_after_in_window"].astype(int)
    df["late_calendar_day"] = (
        df["order_delivered_customer_date"].dt.normalize()
        > df["order_estimated_delivery_date"].dt.normalize()
    ).astype(int)
    purchase = df["order_purchase_timestamp"]
    df["first_order_month_index"] = (purchase.dt.year - 2016) * 12 + purchase.dt.month
    return df


def print_diagnostics(df):
    print("=" * 60)
    print("WHY THESE CHECKS")
    print("=" * 60)
    repeaters = df[df["repeat_purchase"] == 1]
    before = (~repeaters["any_after"]).sum()
    print(f"  Repeat customers in the population: {len(repeaters)}")
    print(
        f"  ...whose later orders ALL came before their first order was delivered: "
        f"{before} ({before / len(repeaters) * 100:.1f}%)"
    )
    print(
        f"  ...whose later orders were all on the same day as the first order: "
        f"{repeaters['all_same_day'].sum()} ({repeaters['all_same_day'].mean() * 100:.1f}%)"
    )

    same_day_late = ((df["first_order_delivery_delay"] > 0) & (df["late_calendar_day"] == 0)).sum()
    print(
        f"\n  'Late' first orders: {df['late'].sum()}, of which delivered on the promised "
        f"day itself: {same_day_late}"
    )
    print(
        f"  Late share: {df['late'].mean() * 100:.2f}% (repo definition), "
        f"{df['late_calendar_day'].mean() * 100:.2f}% (calendar-day definition)"
    )

    by_month = df.groupby(df["order_purchase_timestamp"].dt.to_period("M")).agg(
        first_orders=("late", "size"), late_pct=("late", "mean"), repeat_pct=("repeat_purchase", "mean")
    )
    by_month[["late_pct", "repeat_pct"]] *= 100
    by_month = by_month[by_month["first_orders"] >= 500]
    print("\n  Late share and repeat rate by first-order month (months with 500+ first orders):")
    print(by_month.round(2).to_string())
    corr = by_month["late_pct"].corr(by_month["repeat_pct"])
    print(f"  Correlation of monthly late share with monthly repeat rate: {corr:.2f}")


def build_preprocessor(numeric, categorical):
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))]), numeric),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            ),
        ]
    )


def estimate(df, treatment, outcome, extra_numeric=()):
    numeric = NUMERIC_COVARIATES + list(extra_numeric)
    X = build_preprocessor(numeric, CATEGORICAL_COVARIATES).fit_transform(
        df[numeric + CATEGORICAL_COVARIATES]
    )
    T = df[treatment].to_numpy()
    Y = df[outcome].to_numpy()

    e_hat, mu1_hat, mu0_hat = cross_fitted_nuisances(X, T, Y)
    tau = compute_aipw_scores(T, Y, e_hat, mu1_hat, mu0_hat)
    ci_lo, ci_hi = bootstrap_ci(tau)

    # Doubly robust effect on the treated (ATT) from the same nuisance models:
    # the quantity "fix the orders that were actually late" strictly asks for.
    e_clipped = np.clip(e_hat, PROPENSITY_CLIP, 1 - PROPENSITY_CLIP)
    att_scores = T * (Y - mu0_hat) - (1 - T) * e_clipped / (1 - e_clipped) * (Y - mu0_hat)
    att = att_scores.mean() / T.mean()

    return {
        "base_rate_pct": Y.mean() * 100,
        "naive_pp": (Y[T == 1].mean() - Y[T == 0].mean()) * 100,
        "ate_pp": tau.mean() * 100,
        "ci_low_pp": ci_lo * 100,
        "ci_high_pp": ci_hi * 100,
        "att_pp": att * 100,
    }


def main():
    history = load_order_history()
    window = censor_window_days(history)
    df = build_population(history, window)
    print(f"Population: {len(df)} delivered first orders; censoring window: {window} days\n")
    print_diagnostics(df)

    month = ["first_order_month_index"]
    any_order = "Any 2nd order"
    after = "2nd order after first delivery"
    specs = [
        (any_order, "As built (estimate_delivery_uplift.py)", "late", "repeat_purchase", []),
        (any_order, "+ first-order month", "late", "repeat_purchase", month),
        (any_order, f"Fixed {window}-day window", "late", "repeat_in_window", []),
        (any_order, f"Fixed {window}-day window + month", "late", "repeat_in_window", month),
        (any_order, "Calendar-day lateness", "late_calendar_day", "repeat_purchase", []),
        (any_order, "Calendar-day lateness + window + month", "late_calendar_day", "repeat_in_window", month),
        (after, "Otherwise as built", "late", "repeat_after_delivery", []),
        (after, "+ first-order month", "late", "repeat_after_delivery", month),
        (after, "+ window + month", "late", "repeat_after_delivery_in_window", month),
        (after, "Calendar-day lateness + month", "late_calendar_day", "repeat_after_delivery", month),
        (after, "Calendar-day lateness + window + month", "late_calendar_day", "repeat_after_delivery_in_window", month),
    ]

    rows = []
    for outcome_label, variant, treatment, outcome, extra in specs:
        result = estimate(df, treatment, outcome, extra)
        rows.append({"outcome": outcome_label, "variant": variant, **result})

    results = pd.DataFrame(rows)
    results["ci_excludes_zero"] = results["ci_high_pp"] < 0

    print("\n" + "=" * 60)
    print("AIPW ESTIMATE UNDER EACH SPECIFICATION (percentage points)")
    print("=" * 60)
    print(results.round(2).to_string(index=False))
    print(
        f"\n  Negative in {(results['ate_pp'] < 0).sum()} of {len(results)} specifications; "
        f"95% CI excludes zero in {results['ci_excludes_zero'].sum()}."
    )

    out_path = PROCESSED / "robustness_results.csv"
    results.to_csv(out_path, index=False)
    print(f"\nSaved robustness results to {out_path}")


if __name__ == "__main__":
    main()
