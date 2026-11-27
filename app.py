"""Product Impact Simulator -- Streamlit dashboard.

Three tabs, each backed by artifacts the src/ pipeline already produced (this
app does no model fitting itself -- it only loads and recombines saved
results, so it stays fast and reproducible):

  1. Overview            <- data/processed/customer_features.csv
  2. Retention Drivers    <- data/processed/feature_importance.csv (SHAP)
  3. Delivery Impact Simulator <- data/processed/delivery_uplift_results.csv
                                  (per-customer AIPW treatment effects)

Run with: streamlit run app.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"

BLUE = "#2a78d6"
DIVERGING_SCALE = [[0, "#0d366b"], [0.5, "#f0efec"], [1, "#e34948"]]
CHART_LAYOUT = dict(
    template="plotly_white",
    plot_bgcolor="#fcfcfb",
    paper_bgcolor="#fcfcfb",
    font_color="#0b0b0b",
    margin=dict(l=10, r=10, t=40, b=10),
)


@st.cache_data
def load_customer_features():
    return pd.read_csv(PROCESSED / "customer_features.csv")


@st.cache_data
def load_feature_importance():
    return pd.read_csv(PROCESSED / "feature_importance.csv")


@st.cache_data
def load_uplift_results():
    return pd.read_csv(PROCESSED / "delivery_uplift_results.csv")


@st.cache_data
def bootstrap_mean_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 42):
    if len(values) == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    n = len(values)
    boot_means = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        boot_means[b] = values[idx].mean()
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return values.mean(), lo, hi


st.set_page_config(page_title="Product Impact Simulator", layout="wide")
st.title("Product Impact Simulator")
st.caption(
    "Olist Brazilian E-Commerce -- how product/delivery changes affect customer "
    "retention and revenue."
)

tab_overview, tab_drivers, tab_simulator = st.tabs(
    ["Overview", "Retention Drivers", "Delivery Impact Simulator"]
)

# ---------------------------------------------------------------------------
# Tab 1: Overview
# ---------------------------------------------------------------------------
with tab_overview:
    cf = load_customer_features()

    total_customers = len(cf)
    repeat_rate = (cf["n_orders"] >= 2).mean() * 100
    avg_order_value = cf["avg_order_value"].mean()
    avg_review = cf["avg_review_score"].mean()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total customers", f"{total_customers:,}")
    c2.metric("Repeat-purchase rate", f"{repeat_rate:.2f}%")
    c3.metric("Avg order value", f"R$ {avg_order_value:,.2f}")
    c4.metric("Avg review score", f"{avg_review:.2f} / 5")

    st.divider()
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Orders per customer")
        order_counts = cf["n_orders"].clip(upper=4).value_counts().sort_index()
        order_counts.index = order_counts.index.map({1: "1", 2: "2", 3: "3", 4: "4+"})
        fig = px.bar(
            x=order_counts.index,
            y=order_counts.values,
            labels={"x": "Orders placed", "y": "Customers"},
            color_discrete_sequence=[BLUE],
        )
        fig.update_layout(**CHART_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.subheader("Repeat-purchase rate by state (top 10 by volume)")
        top_states = cf["customer_state"].value_counts().head(10).index
        state_stats = (
            cf[cf["customer_state"].isin(top_states)]
            .groupby("customer_state")
            .apply(lambda g: (g["n_orders"] >= 2).mean() * 100)
            .sort_values(ascending=True)
        )
        fig = px.bar(
            x=state_stats.values,
            y=state_stats.index,
            orientation="h",
            labels={"x": "Repeat-purchase rate (%)", "y": "State"},
            color_discrete_sequence=[BLUE],
        )
        fig.update_layout(**CHART_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("View customer feature table"):
        st.dataframe(cf.head(500))

# ---------------------------------------------------------------------------
# Tab 2: Retention Drivers
# ---------------------------------------------------------------------------
with tab_drivers:
    st.subheader("What predicts a customer coming back?")
    st.caption(
        "From a gradient-boosted classifier trained on each customer's FIRST "
        "order only (to avoid leaking later-order data into the prediction). "
        "**This ranks association, not causation** -- a feature can rank highly "
        "here just by correlating with retention, without causing it. The "
        "Delivery Impact Simulator tab handles the one lever (delivery "
        "lateness) we've separately estimated a causal effect for."
    )

    importance = load_feature_importance().head(15).sort_values("mean_abs_shap")
    fig = px.bar(
        importance,
        x="mean_abs_shap",
        y="feature",
        orientation="h",
        labels={"mean_abs_shap": "Mean |SHAP value|", "feature": ""},
        color_discrete_sequence=[BLUE],
    )
    fig.update_layout(**CHART_LAYOUT, height=500)
    st.plotly_chart(fig, use_container_width=True)

    st.image(str(PROCESSED / "shap_summary.png"), caption="SHAP summary (direction of effect per feature)")

# ---------------------------------------------------------------------------
# Tab 3: Delivery Impact Simulator
# ---------------------------------------------------------------------------
with tab_simulator:
    st.subheader("Simulate fixing late deliveries")
    st.caption(
        "Built on a doubly-robust (AIPW) causal estimate, not a raw correlation -- "
        "see src/estimate_delivery_uplift.py for the full method and assumptions. "
        "Scoped to the ~51.6k first orders that were actually delivered, since "
        "delivery lateness is only observable for those."
    )

    uplift = load_uplift_results()

    col_filters, col_kpis = st.columns([1, 2])
    with col_filters:
        state_options = ["All"] + sorted(uplift["customer_state"].dropna().unique().tolist())
        category_options = ["All"] + sorted(uplift["first_order_category"].dropna().unique().tolist())
        selected_state = st.selectbox("Filter: customer state", state_options)
        selected_category = st.selectbox("Filter: product category", category_options)
        fix_fraction = st.slider("% of late deliveries fixed", 0, 100, 100, step=5) / 100

    filtered = uplift.copy()
    if selected_state != "All":
        filtered = filtered[filtered["customer_state"] == selected_state]
    if selected_category != "All":
        filtered = filtered[filtered["first_order_category"] == selected_category]

    n_late = (filtered["late"] == 1).sum()

    with col_kpis:
        if n_late == 0 or len(filtered) < 30:
            st.warning("No late orders (or too small a sample) in this segment -- nothing to simulate.")
        else:
            # tau_late_effect is an AIPW pseudo-outcome: a valid individual
            # treatment-effect estimate for EVERY unit, not just late ones.
            # The segment's average causal effect averages over all units in
            # the segment (matching estimate_delivery_uplift.py's CATE
            # tables) -- averaging over late-only units would estimate a
            # different, noisier quantity (something closer to ATT) and is
            # not what n_late * effect below assumes.
            tau_values = filtered["tau_late_effect"].to_numpy()
            mean_tau, ci_lo, ci_hi = bootstrap_mean_ci(tau_values)
            # Uplift per fixed late order: the slider changes how many orders
            # are fixed (n_fixed below), not the gain from fixing each one.
            uplift_pp = -mean_tau
            uplift_pp_lo, uplift_pp_hi = -ci_hi, -ci_lo

            n_fixed = n_late * fix_fraction
            additional_repeat = n_fixed * (-mean_tau)
            additional_repeat_lo = n_fixed * (-ci_hi)
            additional_repeat_hi = n_fixed * (-ci_lo)

            repeat_customers = load_customer_features()
            repeat_customers = repeat_customers[repeat_customers["n_orders"] >= 2]
            avg_repeat_value = repeat_customers["avg_order_value"].mean()

            revenue = additional_repeat * avg_repeat_value
            revenue_lo = additional_repeat_lo * avg_repeat_value
            revenue_hi = additional_repeat_hi * avg_repeat_value

            k1, k2, k3 = st.columns(3)
            k1.metric("Late orders in segment", f"{n_late:,}")
            k2.metric(
                "Additional repeat customers",
                f"{additional_repeat:,.0f}",
                help=f"95% CI: {additional_repeat_lo:,.0f} to {additional_repeat_hi:,.0f}",
            )
            k3.metric(
                "Est. incremental revenue",
                f"R$ {revenue:,.0f}",
                help=f"95% CI: R$ {revenue_lo:,.0f} to R$ {revenue_hi:,.0f}",
            )
            st.caption(
                f"Uplift per fixed late order: {uplift_pp * 100:.2f} pp "
                f"(95% CI: {uplift_pp_lo * 100:.2f} to {uplift_pp_hi * 100:.2f} pp). "
                "Revenue assumes one extra order per newly-retained customer at the "
                "average repeat-customer order value -- a conservative lower bound, "
                "not full lifetime value."
            )

    st.divider()
    st.subheader("Where the effect concentrates")
    st.caption(
        "Reference view across the full delivered-order population (not affected by "
        "the filters/slider above) -- negative means late delivery hurts retention "
        "more in that segment."
    )

    col_cat, col_state = st.columns(2)
    with col_cat:
        cat_cate = (
            uplift.groupby("first_order_category")["tau_late_effect"]
            .mean()
            .sort_values()
        ) * 100
        top_n = pd.concat([cat_cate.head(6), cat_cate.tail(6)]).drop_duplicates()
        fig = px.bar(
            x=top_n.values,
            y=top_n.index,
            orientation="h",
            labels={"x": "Effect of lateness on repeat purchase (pp)", "y": ""},
            color=top_n.values,
            color_continuous_scale=DIVERGING_SCALE,
            color_continuous_midpoint=0,
        )
        fig.update_layout(**CHART_LAYOUT, coloraxis_showscale=False, title="By product category")
        st.plotly_chart(fig, use_container_width=True)

    with col_state:
        state_cate = (
            uplift.groupby("customer_state")["tau_late_effect"].mean().sort_values()
        ) * 100
        fig = px.bar(
            x=state_cate.values,
            y=state_cate.index,
            orientation="h",
            labels={"x": "Effect of lateness on repeat purchase (pp)", "y": ""},
            color=state_cate.values,
            color_continuous_scale=DIVERGING_SCALE,
            color_continuous_midpoint=0,
        )
        fig.update_layout(**CHART_LAYOUT, coloraxis_showscale=False, title="By customer state")
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("View segment data as a table"):
        st.dataframe(filtered)
