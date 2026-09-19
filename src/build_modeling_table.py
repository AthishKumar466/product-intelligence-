"""Build a leakage-free, first-order-only feature table for retention modeling.

customer_features.csv (from build_customer_table.py) aggregates a customer's
ENTIRE order history -- great for descriptive segmentation, but unusable as
ML input for predicting repeat purchase: for a repeat customer, columns like
avg_review_score or avg_delivery_delay are averaged over orders that happen
AFTER the outcome we're trying to predict, which leaks the label.

This script instead uses only each customer's FIRST order to build
predictors, and labels them by whether they ordered again afterward.

Censoring: a customer whose first order happened close to the end of the
observed window (Oct 2018) hasn't had a fair chance to place a second order
yet, and would be wrongly labeled "not retained". We measure the typical
first->second order gap among known repeat customers and drop any customer
whose first order is more recent than that gap from the dataset's end date.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from build_customer_table import build_customer_orders, compute_order_level_aggregates, load_raw

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

CENSOR_QUANTILE = 0.90


def compute_category_per_order(order_items, products, translation):
    products = products.merge(translation, on="product_category_name", how="left")
    items_with_category = order_items.merge(
        products[["product_id", "product_category_name_english"]], on="product_id", how="left"
    )

    def mode_or_nan(s):
        m = s.mode()
        return m.iat[0] if not m.empty else np.nan

    category_per_order = items_with_category.groupby("order_id")[
        "product_category_name_english"
    ].agg(mode_or_nan)
    category_per_order.name = "product_category"
    return category_per_order


def build_order_level_table(customer_orders, order_items, payments, reviews, products, translation):
    items_per_order, payments_per_order = compute_order_level_aggregates(order_items, payments)
    category_per_order = compute_category_per_order(order_items, products, translation)
    review_score_per_order = reviews.groupby("order_id")["review_score"].mean()

    order_level = (
        customer_orders.merge(items_per_order, on="order_id", how="left")
        .merge(payments_per_order, on="order_id", how="left")
        .merge(category_per_order, on="order_id", how="left")
        .merge(review_score_per_order.rename("review_score"), on="order_id", how="left")
    )

    order_level["delivery_delay_days"] = np.where(
        order_level["order_status"] == "delivered",
        (
            order_level["order_delivered_customer_date"]
            - order_level["order_estimated_delivery_date"]
        ).dt.total_seconds()
        / 86400,
        np.nan,
    )
    return order_level


def compute_reorder_gap_and_censor_window(order_level):
    ranked = order_level.sort_values(["customer_unique_id", "order_purchase_timestamp"]).copy()
    ranked["order_rank"] = ranked.groupby("customer_unique_id").cumcount() + 1

    first = ranked[ranked["order_rank"] == 1][["customer_unique_id", "order_purchase_timestamp"]]
    second = ranked[ranked["order_rank"] == 2][["customer_unique_id", "order_purchase_timestamp"]]
    gap = first.merge(second, on="customer_unique_id", suffixes=("_first", "_second"))
    gap["reorder_gap_days"] = (
        gap["order_purchase_timestamp_second"] - gap["order_purchase_timestamp_first"]
    ).dt.days

    print("\nFirst -> second order gap, among known repeat customers:")
    print(gap["reorder_gap_days"].describe().to_string())

    censor_window = int(np.ceil(gap["reorder_gap_days"].quantile(CENSOR_QUANTILE)))
    print(
        f"\n{CENSOR_QUANTILE:.0%} of repeat customers reorder within {censor_window} days "
        f"-> using {censor_window} days as the censoring window"
    )
    return censor_window, ranked


def main():
    customers, orders, order_items, payments, reviews = load_raw()
    products = pd.read_csv(RAW / "olist_products_dataset.csv")
    translation = pd.read_csv(RAW / "product_category_name_translation.csv")

    customer_orders = build_customer_orders(customers, orders)
    order_level = build_order_level_table(
        customer_orders, order_items, payments, reviews, products, translation
    )

    censor_window, ranked = compute_reorder_gap_and_censor_window(order_level)

    first_orders = ranked[ranked["order_rank"] == 1].copy()

    n_orders = customer_orders.groupby("customer_unique_id")["order_id"].nunique()
    first_orders = first_orders.merge(n_orders.rename("n_orders"), on="customer_unique_id")
    first_orders["repeat_purchase"] = (first_orders["n_orders"] >= 2).astype(int)

    reference_date = orders["order_purchase_timestamp"].max()
    first_orders["days_since_first_order"] = (
        reference_date - first_orders["order_purchase_timestamp"]
    ).dt.days

    n_before = len(first_orders)
    modeling_df = first_orders[first_orders["days_since_first_order"] >= censor_window].copy()
    n_after = len(modeling_df)
    print(
        f"\nDropped {n_before - n_after} customers whose first order is within "
        f"{censor_window} days of the dataset's end date (censored: not enough time "
        f"to have fairly reordered yet)"
    )

    keep_cols = {
        "customer_unique_id": "customer_unique_id",
        "customer_state": "customer_state",
        "order_value": "first_order_value",
        "freight_ratio": "first_order_freight_ratio",
        "avg_installments": "first_order_installments",
        "n_items": "first_order_n_items",
        "n_distinct_products": "first_order_n_distinct_products",
        "product_category": "first_order_category",
        "delivery_delay_days": "first_order_delivery_delay",
        "review_score": "first_order_review_score",
        "repeat_purchase": "repeat_purchase",
    }
    modeling_df = modeling_df[list(keep_cols.keys())].rename(columns=keep_cols)

    print(f"\nModeling dataset shape: {modeling_df.shape}")
    print(f"Repeat-purchase rate in modeling set: {modeling_df['repeat_purchase'].mean() * 100:.2f}%")
    print("\nMissing values:")
    print(modeling_df.isna().sum().to_string())

    out_path = PROCESSED / "modeling_table.csv"
    modeling_df.to_csv(out_path, index=False)
    print(f"\nSaved modeling table to {out_path}")


if __name__ == "__main__":
    main()
