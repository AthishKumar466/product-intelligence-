"""Train a baseline retention (repeat-purchase) model on first-order features.

This model predicts P(customer places a 2nd order | attributes of their 1st
order). It is a supervised, correlational model -- useful for ranking
customers by retention risk and for surfacing which first-order attributes
(delivery delay, review score, price, ...) are most associated with repeat
purchase. It is NOT a causal/uplift model: an association here (e.g. late
delivery -> lower reorder rate) could partly reflect confounders rather than
a pure causal effect of delivery speed. Treat this as the foundation the
uplift-simulation step will build on, not as the final word on "what happens
if we fix delivery."

Uses sklearn's HistGradientBoostingClassifier rather than XGBoost: this
machine has no Homebrew/libomp, which XGBoost's compiled library requires on
macOS, and HistGradientBoostingClassifier is a comparable gradient-boosting
model with no extra system dependency. SHAP's TreeExplainer supports it
directly.
"""

import matplotlib

matplotlib.use("Agg")

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"

NUMERIC_FEATURES = [
    "first_order_value",
    "first_order_freight_ratio",
    "first_order_installments",
    "first_order_n_items",
    "first_order_n_distinct_products",
    "first_order_delivery_delay",
    "first_order_review_score",
]
CATEGORICAL_FEATURES = ["customer_state", "first_order_category"]
TARGET = "repeat_purchase"


def prettify_feature_name(name: str) -> str:
    name = name.replace("num__missingindicator_", "missing: ")
    name = name.replace("num__", "").replace("cat__", "")
    name = name.replace("customer_state_", "state: ")
    name = name.replace("first_order_category_", "category: ")
    name = name.replace("first_order_", "")
    return name.replace("_", " ")


def build_preprocessor():
    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def main():
    df = pd.read_csv(PROCESSED / "modeling_table.csv")
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()

    clf = HistGradientBoostingClassifier(
        max_depth=4,
        learning_rate=0.05,
        max_iter=300,
        class_weight="balanced",
        random_state=42,
    )
    clf.fit(X_train_t, y_train)

    proba = clf.predict_proba(X_test_t)[:, 1]
    preds = (proba >= 0.5).astype(int)

    print("=" * 60)
    print("RETENTION MODEL EVALUATION (held-out test set)")
    print("=" * 60)
    print(f"  Train rows: {X_train.shape[0]}, Test rows: {X_test.shape[0]}")
    print(f"  Base rate (test): {y_test.mean() * 100:.2f}%")
    print(f"  ROC-AUC: {roc_auc_score(y_test, proba):.4f}")
    print(f"  PR-AUC (average precision): {average_precision_score(y_test, proba):.4f}")
    print("\n  Classification report @ threshold 0.5:")
    print(classification_report(y_test, preds, digits=3))

    order = np.argsort(-proba)
    top_decile_n = max(1, len(proba) // 10)
    top_decile_idx = order[:top_decile_n]
    top_decile_rate = y_test.values[top_decile_idx].mean()
    lift = top_decile_rate / y_test.mean()
    print(
        f"\n  Top-decile repeat rate: {top_decile_rate * 100:.2f}% "
        f"(vs {y_test.mean() * 100:.2f}% base rate) -> {lift:.2f}x lift"
    )

    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_test_t)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    pretty_names = [prettify_feature_name(f) for f in feature_names]
    mean_abs_shap = pd.Series(
        np.abs(shap_values).mean(axis=0), index=pretty_names
    ).sort_values(ascending=False)
    print("\n  Top 15 features by mean |SHAP value|:")
    print(mean_abs_shap.head(15).to_string())

    importance_path = PROCESSED / "feature_importance.csv"
    mean_abs_shap.rename("mean_abs_shap").rename_axis("feature").reset_index().to_csv(
        importance_path, index=False
    )
    print(f"  Saved feature importance table to {importance_path}")

    plt.figure()
    shap.summary_plot(
        shap_values, X_test_t, feature_names=pretty_names, show=False, max_display=15
    )
    plt.tight_layout()
    shap_path = PROCESSED / "shap_summary.png"
    plt.savefig(shap_path, dpi=150)
    plt.close()
    print(f"\n  Saved SHAP summary plot to {shap_path}")

    model_path = PROCESSED / "retention_model.joblib"
    joblib.dump(
        {"preprocessor": preprocessor, "model": clf, "feature_names": feature_names}, model_path
    )
    print(f"  Saved trained pipeline to {model_path}")


if __name__ == "__main__":
    main()
