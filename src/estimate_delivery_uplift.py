"""Estimate the causal effect of late delivery on repeat purchase (uplift).

train_retention_model.py fit a correlational model: it can tell us that late
delivery and low repeat-purchase rates co-occur, but not how much of that is
delivery's own doing vs. confounding (e.g. cheap/heavy items from far-away
sellers are both more likely to arrive late AND attract different customers
in the first place). This script estimates the causal effect properly using
AIPW (augmented inverse propensity weighting, a.k.a. doubly-robust
estimation) with cross-fitted nuisance models -- standard practice for
observational treatment-effect estimation.

Treatment: T=1 if the customer's first order arrived after the estimated
delivery date ("late"), T=0 otherwise ("on-time"). This is chosen as the
treatment (rather than delivery_delay as a continuous variable, or review
score) because "eliminate late deliveries" is an actual operational lever,
which is what a product/delivery impact simulator needs to speak to.

Outcome: Y = repeat_purchase (0/1).

Covariates (confounders) adjusted for: first_order_value,
first_order_freight_ratio, first_order_installments, first_order_n_items,
first_order_n_distinct_products, first_order_category, customer_state.
Note review_score is deliberately EXCLUDED as a covariate: it is a
consequence of the delivery experience itself (a post-treatment mediator),
and adjusting for it would bias the delivery effect towards zero.

Population: restricted to delivered orders (delivery_delay is only defined
for delivered orders) -- so these estimates describe "among orders that did
get delivered, what if the late ones had been on-time," not orders that
were canceled/never fulfilled.

Causal assumptions this relies on (typical for observational uplift
modeling, cannot be verified from the data alone):
  - Unconfoundedness: no unmeasured confounder affects both delivery
    timing and repeat-purchase propensity beyond what's in `covariates`.
  - Overlap/positivity: every covariate profile has a realistic chance of
    both being late and on-time (checked via propensity score range below).
  - SUTVA: one customer's delivery outcome doesn't affect another's.
"""

import matplotlib

matplotlib.use("Agg")

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"

NUMERIC_COVARIATES = [
    "first_order_value",
    "first_order_freight_ratio",
    "first_order_installments",
    "first_order_n_items",
    "first_order_n_distinct_products",
]
CATEGORICAL_COVARIATES = ["customer_state", "first_order_category"]
OUTCOME = "repeat_purchase"
N_FOLDS = 5
N_BOOTSTRAP = 1000
PROPENSITY_CLIP = 0.02
RANDOM_STATE = 42


def load_population():
    df = pd.read_csv(PROCESSED / "modeling_table.csv")
    df = df[df["first_order_delivery_delay"].notna()].reset_index(drop=True)
    df["late"] = (df["first_order_delivery_delay"] > 0).astype(int)
    return df


def print_covariate_balance(df):
    print("\n" + "=" * 60)
    print("COVARIATE BALANCE: late vs on-time (before adjustment)")
    print("=" * 60)
    print("  |SMD| > 0.1 flags a meaningfully imbalanced covariate,")
    print("  i.e. a naive late-vs-on-time comparison would be confounded.\n")

    treated = df[df["late"] == 1]
    control = df[df["late"] == 0]

    rows = []
    for col in NUMERIC_COVARIATES:
        m1, m0 = treated[col].mean(), control[col].mean()
        s1, s0 = treated[col].std(), control[col].std()
        pooled_std = np.sqrt((s1**2 + s0**2) / 2)
        smd = (m1 - m0) / pooled_std if pooled_std > 0 else np.nan
        rows.append((col, m1, m0, smd))

    balance = pd.DataFrame(rows, columns=["covariate", "mean_late", "mean_on_time", "smd"])
    balance["flag"] = np.where(balance["smd"].abs() > 0.1, "IMBALANCED", "")
    print(balance.to_string(index=False))
    return balance


def build_preprocessor():
    numeric_pipeline = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_COVARIATES),
            ("cat", categorical_pipeline, CATEGORICAL_COVARIATES),
        ]
    )


def cross_fitted_nuisances(X, T, Y, n_folds=N_FOLDS, random_state=RANDOM_STATE):
    """Returns out-of-fold propensity e(x), mu1(x), mu0(x) for every unit,
    each unit's nuisance estimates coming from a model that never saw it."""
    n = X.shape[0]
    e_hat = np.zeros(n)
    mu1_hat = np.zeros(n)
    mu0_hat = np.zeros(n)

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    for train_idx, test_idx in kf.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        T_train, Y_train = T[train_idx], Y[train_idx]

        propensity_model = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=200, random_state=random_state
        )
        propensity_model.fit(X_train, T_train)
        e_hat[test_idx] = propensity_model.predict_proba(X_test)[:, 1]

        treated_mask = T_train == 1
        control_mask = T_train == 0

        mu1_model = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=200, random_state=random_state
        )
        mu1_model.fit(X_train[treated_mask], Y_train[treated_mask])
        mu1_hat[test_idx] = mu1_model.predict_proba(X_test)[:, 1]

        mu0_model = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=200, random_state=random_state
        )
        mu0_model.fit(X_train[control_mask], Y_train[control_mask])
        mu0_hat[test_idx] = mu0_model.predict_proba(X_test)[:, 1]

    return e_hat, mu1_hat, mu0_hat


def compute_aipw_scores(T, Y, e_hat, mu1_hat, mu0_hat):
    e_clipped = np.clip(e_hat, PROPENSITY_CLIP, 1 - PROPENSITY_CLIP)
    tau = (
        (mu1_hat - mu0_hat)
        + T * (Y - mu1_hat) / e_clipped
        - (1 - T) * (Y - mu0_hat) / (1 - e_clipped)
    )
    return tau


def bootstrap_ci(tau, n_boot=N_BOOTSTRAP, random_state=RANDOM_STATE):
    rng = np.random.default_rng(random_state)
    n = len(tau)
    boot_means = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        boot_means[b] = tau[idx].mean()
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return lo, hi


def main():
    df = load_population()
    print(f"Population: {len(df)} delivered first-orders")
    print(f"Late share: {df['late'].mean() * 100:.2f}%")

    print_covariate_balance(df)

    naive_late_rate = df.loc[df["late"] == 1, OUTCOME].mean()
    naive_ontime_rate = df.loc[df["late"] == 0, OUTCOME].mean()
    naive_diff = naive_late_rate - naive_ontime_rate
    print(f"\nNaive (unadjusted) repeat rate, late orders:    {naive_late_rate * 100:.2f}%")
    print(f"Naive (unadjusted) repeat rate, on-time orders: {naive_ontime_rate * 100:.2f}%")
    print(f"Naive unadjusted difference (late - on-time):   {naive_diff * 100:+.2f} pp")

    preprocessor = build_preprocessor()
    X = preprocessor.fit_transform(df[NUMERIC_COVARIATES + CATEGORICAL_COVARIATES])
    T = df["late"].to_numpy()
    Y = df[OUTCOME].to_numpy()

    print(f"\nRunning {N_FOLDS}-fold cross-fitted AIPW (propensity + outcome models)...")
    e_hat, mu1_hat, mu0_hat = cross_fitted_nuisances(X, T, Y)

    print("\nPropensity score (P(late | X)) overlap check:")
    print(pd.Series(e_hat).describe().to_string())
    extreme = ((e_hat < PROPENSITY_CLIP) | (e_hat > 1 - PROPENSITY_CLIP)).mean()
    print(f"Share of units with extreme propensity (<{PROPENSITY_CLIP} or >{1 - PROPENSITY_CLIP}): {extreme * 100:.2f}%")

    tau = compute_aipw_scores(T, Y, e_hat, mu1_hat, mu0_hat)
    ate_late = tau.mean()
    ci_lo, ci_hi = bootstrap_ci(tau)

    uplift_of_fixing = -ate_late
    uplift_ci = (-ci_hi, -ci_lo)

    print("\n" + "=" * 60)
    print("AIPW (DOUBLY-ROBUST) CAUSAL ESTIMATE")
    print("=" * 60)
    print(f"  ATE of being late (repeat-purchase pp): {ate_late * 100:+.2f} pp  [95% CI: {ci_lo * 100:+.2f}, {ci_hi * 100:+.2f}]")
    print(f"  Uplift of fixing late -> on-time:        {uplift_of_fixing * 100:+.2f} pp  [95% CI: {uplift_ci[0] * 100:+.2f}, {uplift_ci[1] * 100:+.2f}]")
    print(f"  (naive unadjusted diff was {naive_diff * 100:+.2f} pp -- adjustment changed the estimate by "
          f"{(naive_diff - ate_late) * 100:+.2f} pp)")

    df["tau_late_effect"] = tau

    print("\nHeterogeneous effect (CATE) by customer_state, top 8 by volume:")
    top_states = df["customer_state"].value_counts().head(8).index
    cate_state = (
        df[df["customer_state"].isin(top_states)]
        .groupby("customer_state")["tau_late_effect"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "cate_of_being_late"})
        .sort_values("cate_of_being_late")
    )
    print(cate_state.to_string())

    print("\nHeterogeneous effect (CATE) by product category, top 10 by volume:")
    top_categories = df["first_order_category"].value_counts().head(10).index
    cate_category = (
        df[df["first_order_category"].isin(top_categories)]
        .groupby("first_order_category")["tau_late_effect"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "cate_of_being_late"})
        .sort_values("cate_of_being_late")
    )
    print(cate_category.to_string())

    customer_features = pd.read_csv(PROCESSED / "customer_features.csv")
    repeat_customers = customer_features[customer_features["n_orders"] >= 2]
    avg_repeat_order_value = repeat_customers["avg_order_value"].mean()

    total_customers = len(customer_features)
    n_late_orders_full_pop = int(round(total_customers * df["late"].mean()))
    expected_additional_repeat_customers = n_late_orders_full_pop * uplift_of_fixing
    revenue_impact = expected_additional_repeat_customers * avg_repeat_order_value

    print("\n" + "=" * 60)
    print("REVENUE IMPACT TRANSLATION (extrapolated to full customer base)")
    print("=" * 60)
    print(f"  Total customers in dataset: {total_customers}")
    print(f"  Estimated late-delivery orders at that rate: {n_late_orders_full_pop}")
    print(f"  Uplift per fixed late order: {uplift_of_fixing * 100:.2f} pp repeat-purchase probability")
    print(f"  => Expected additional repeat customers if all late deliveries were on-time: "
          f"{expected_additional_repeat_customers:,.0f}")
    print(f"  Avg order value among actual repeat customers: R$ {avg_repeat_order_value:,.2f}")
    print(f"  => Estimated incremental revenue (one extra order per newly-retained customer): "
          f"R$ {revenue_impact:,.2f}")
    print("\n  (This revenue figure assumes each newly-retained customer places exactly one")
    print("   extra order at the average repeat-customer order value -- a conservative,")
    print("   single-order lower bound, not a full lifetime-value projection.)")

    out_cols = [
        "customer_unique_id",
        "customer_state",
        "first_order_category",
        "first_order_value",
        "first_order_delivery_delay",
        "late",
        "repeat_purchase",
        "tau_late_effect",
    ]
    out_path = PROCESSED / "delivery_uplift_results.csv"
    df[out_cols].to_csv(out_path, index=False)
    print(f"\nSaved per-customer uplift results to {out_path}")

    plt.figure(figsize=(7, 4))
    plt.hist(tau, bins=50)
    plt.axvline(ate_late, color="red", linestyle="--", label=f"ATE = {ate_late * 100:.2f} pp")
    plt.xlabel("Individual treatment effect (tau_i): effect of late delivery on repeat purchase")
    plt.ylabel("Count")
    plt.title("Distribution of estimated delivery-lateness effects")
    plt.legend()
    plt.tight_layout()
    dist_path = PROCESSED / "uplift_distribution.png"
    plt.savefig(dist_path, dpi=150)
    plt.close()
    print(f"Saved effect-distribution plot to {dist_path}")


if __name__ == "__main__":
    main()
