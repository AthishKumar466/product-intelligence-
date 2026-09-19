"""Build a customer-level feature table from the raw Olist CSVs.

Grouping key: customer_unique_id. In this dataset customer_id is a
per-order surrogate key (a customer gets a new customer_id every time they
order), so customer_unique_id is the only column that identifies a real,
repeat-visiting person.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"


def load_raw():
    customers = pd.read_csv(RAW / "olist_customers_dataset.csv")
    orders = pd.read_csv(
        RAW / "olist_orders_dataset.csv",
        parse_dates=[
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    )
    order_items = pd.read_csv(RAW / "olist_order_items_dataset.csv")
    payments = pd.read_csv(RAW / "olist_order_payments_dataset.csv")
    reviews = pd.read_csv(RAW / "olist_order_reviews_dataset.csv")
    return customers, orders, order_items, payments, reviews


def print_data_quality_flags(customers, orders, order_items, payments, reviews):
    print("\n" + "=" * 60)
    print("DATA QUALITY FLAGS")
    print("=" * 60)

    # Duplicate rows
    for name, df, key in [
        ("customers", customers, "customer_id"),
        ("orders", orders, "order_id"),
        ("payments", payments, None),
        ("reviews", reviews, "review_id"),
    ]:
        dup_rows = df.duplicated().sum()
        msg = f"  {name}: {dup_rows} fully duplicate rows"
        if key:
            dup_key = df[key].duplicated().sum()
            msg += f", {dup_key} duplicate {key} values"
        print(msg)

    # Missing values of note
    print("\n  Missing values (orders):")
    print(
        orders[
            [
                "order_approved_at",
                "order_delivered_carrier_date",
                "order_delivered_customer_date",
            ]
        ]
        .isna()
        .sum()
        .to_string()
    )

    print("\n  Order status counts:")
    print(orders["order_status"].value_counts().to_string())

    delivered = orders[orders["order_status"] == "delivered"]
    missing_delivered_date = delivered["order_delivered_customer_date"].isna().sum()
    print(
        f"\n  Orders with status='delivered' but missing delivered_customer_date: "
        f"{missing_delivered_date}"
    )

    # Date range sanity
    print("\n  Date ranges:")
    print(
        f"    order_purchase_timestamp: {orders['order_purchase_timestamp'].min()} "
        f"to {orders['order_purchase_timestamp'].max()}"
    )
    bad_order = orders[
        orders["order_delivered_customer_date"] < orders["order_purchase_timestamp"]
    ]
    print(f"    Orders delivered before they were purchased (bad data): {len(bad_order)}")

    # Reviews outside 1-5
    bad_scores = reviews[~reviews["review_score"].between(1, 5)]
    print(f"\n  Reviews with review_score outside 1-5: {len(bad_scores)}")

    # order_items with non-positive price/freight
    bad_items = order_items[(order_items["price"] <= 0) | (order_items["freight_value"] < 0)]
    print(f"  order_items with price<=0 or freight_value<0: {len(bad_items)}")

    # customers with no matching orders / orders with no matching customers
    orphan_orders = orders[~orders["customer_id"].isin(customers["customer_id"])]
    print(f"\n  Orders with no matching customer_id: {len(orphan_orders)}")


def build_customer_orders(customers, orders):
    """One row per (customer_unique_id, order_id) — the base join."""
    merged = orders.merge(
        customers[["customer_id", "customer_unique_id", "customer_zip_code_prefix", "customer_city", "customer_state"]],
        on="customer_id",
        how="left",
    )
    return merged


def print_repeat_purchase_diagnostics(customer_orders):
    print("\n" + "=" * 60)
    print("REPEAT PURCHASE DIAGNOSTICS (grouped by customer_unique_id)")
    print("=" * 60)

    orders_per_customer = customer_orders.groupby("customer_unique_id")["order_id"].nunique()

    total_unique_customers = orders_per_customer.shape[0]
    total_orders = customer_orders["order_id"].nunique()
    repeat_customers = (orders_per_customer >= 2).sum()
    repeat_rate = repeat_customers / total_unique_customers * 100

    print(f"  Total orders: {total_orders}")
    print(f"  Total unique customers (customer_unique_id): {total_unique_customers}")
    print(f"  Customers with 2+ orders (repeat purchasers): {repeat_customers}")
    print(f"  Repeat-purchase rate: {repeat_rate:.2f}%")

    print("\n  Distribution of orders per customer:")
    print(orders_per_customer.describe().to_string())

    print("\n  Orders-per-customer value counts (top 10):")
    print(orders_per_customer.value_counts().sort_index().head(10).to_string())

    # Sanity check: naive rate using customer_id instead of customer_unique_id
    naive_orders_per_id = customer_orders.groupby("customer_id")["order_id"].nunique()
    naive_repeat_rate = (naive_orders_per_id >= 2).mean() * 100
    print(
        f"\n  (Sanity check) repeat rate if grouped by customer_id instead: "
        f"{naive_repeat_rate:.2f}% -- should be ~0% since customer_id is "
        f"effectively one-per-order"
    )

    return orders_per_customer


def compute_order_level_aggregates(order_items, payments):
    """Collapse order_items (multi-row per order) and payments (multi-row per
    order) down to one row per order_id."""
    items_per_order = order_items.groupby("order_id").agg(
        item_price_sum=("price", "sum"),
        freight_sum=("freight_value", "sum"),
        n_items=("order_item_id", "count"),
        n_distinct_products=("product_id", "nunique"),
    )
    items_per_order["order_value"] = (
        items_per_order["item_price_sum"] + items_per_order["freight_sum"]
    )
    items_per_order["freight_ratio"] = items_per_order["freight_sum"] / items_per_order[
        "order_value"
    ].replace(0, np.nan)

    payments_per_order = payments.groupby("order_id").agg(
        payment_value_sum=("payment_value", "sum"),
        avg_installments=("payment_installments", "mean"),
    )

    return items_per_order, payments_per_order


def compute_categories_per_customer(customer_orders, order_items, products, translation):
    products = products.merge(translation, on="product_category_name", how="left")
    items_with_category = order_items.merge(
        products[["product_id", "product_category_name_english"]], on="product_id", how="left"
    )
    order_to_customer = customer_orders[["order_id", "customer_unique_id"]]
    items_with_customer = items_with_category.merge(order_to_customer, on="order_id", how="left")
    distinct_categories = items_with_customer.groupby("customer_unique_id")[
        "product_category_name_english"
    ].nunique()
    distinct_categories.name = "distinct_categories_purchased"
    return distinct_categories


def compute_delivery_delay(customer_orders):
    delivered = customer_orders[customer_orders["order_status"] == "delivered"].dropna(
        subset=["order_delivered_customer_date", "order_estimated_delivery_date"]
    )
    delivered = delivered.copy()
    delivered["delivery_delay_days"] = (
        delivered["order_delivered_customer_date"] - delivered["order_estimated_delivery_date"]
    ).dt.total_seconds() / 86400
    avg_delay = delivered.groupby("customer_unique_id")["delivery_delay_days"].mean()
    avg_delay.name = "avg_delivery_delay"
    return avg_delay


def compute_review_scores(customer_orders, reviews):
    order_to_customer = customer_orders[["order_id", "customer_unique_id"]]
    reviews_with_customer = reviews.merge(order_to_customer, on="order_id", how="left")
    avg_review = reviews_with_customer.groupby("customer_unique_id")["review_score"].mean()
    avg_review.name = "avg_review_score"
    return avg_review


def build_customer_features(customers, orders, order_items, payments, reviews, products, translation):
    customer_orders = build_customer_orders(customers, orders)

    orders_per_customer = print_repeat_purchase_diagnostics(customer_orders)

    items_per_order, payments_per_order = compute_order_level_aggregates(order_items, payments)

    order_level = customer_orders[
        ["order_id", "customer_unique_id", "order_purchase_timestamp"]
    ].merge(items_per_order, on="order_id", how="left").merge(
        payments_per_order, on="order_id", how="left"
    )

    reference_date = orders["order_purchase_timestamp"].max()

    agg = order_level.groupby("customer_unique_id").agg(
        n_orders=("order_id", "nunique"),
        avg_order_value=("order_value", "mean"),
        avg_freight_ratio=("freight_ratio", "mean"),
        avg_payment_installments=("avg_installments", "mean"),
        first_order_date=("order_purchase_timestamp", "min"),
        last_order_date=("order_purchase_timestamp", "max"),
    )

    agg["days_since_first_order"] = (reference_date - agg["first_order_date"]).dt.days
    agg["days_since_last_order"] = (reference_date - agg["last_order_date"]).dt.days
    agg = agg.drop(columns=["first_order_date", "last_order_date"])

    distinct_categories = compute_categories_per_customer(
        customer_orders, order_items, products, translation
    )
    avg_delivery_delay = compute_delivery_delay(customer_orders)
    avg_review_score = compute_review_scores(customer_orders, reviews)

    features = (
        agg.join(distinct_categories, how="left")
        .join(avg_delivery_delay, how="left")
        .join(avg_review_score, how="left")
    )

    # Static customer attributes (take the most recent order's location per customer)
    location = (
        customer_orders.sort_values("order_purchase_timestamp")
        .groupby("customer_unique_id")
        .agg(
            customer_state=("customer_state", "last"),
            customer_city=("customer_city", "last"),
            customer_zip_code_prefix=("customer_zip_code_prefix", "last"),
        )
    )

    features = location.join(features, how="right")
    features = features.reset_index()

    return features


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)

    customers, orders, order_items, payments, reviews = load_raw()
    products = pd.read_csv(RAW / "olist_products_dataset.csv")
    translation = pd.read_csv(RAW / "product_category_name_translation.csv")

    print_data_quality_flags(customers, orders, order_items, payments, reviews)

    features = build_customer_features(
        customers, orders, order_items, payments, reviews, products, translation
    )

    print("\n" + "=" * 60)
    print("FINAL CUSTOMER FEATURE TABLE")
    print("=" * 60)
    print(f"  Shape: {features.shape}")
    print("\n  Missing values per column:")
    print(features.isna().sum().to_string())
    print("\n  Summary stats:")
    print(features.describe(include="all").transpose().to_string())

    out_path = PROCESSED / "customer_features.csv"
    features.to_csv(out_path, index=False)
    print(f"\nSaved customer feature table to {out_path}")


if __name__ == "__main__":
    main()
