# Product Impact Simulator

Estimates how delivery and product changes affect customer retention and revenue on the Olist Brazilian e-commerce marketplace, using a leakage-safe ML pipeline, doubly-robust causal (uplift) estimation, and an interactive Streamlit dashboard.

![Delivery Impact Simulator](docs/screenshots/simulator.png)

## Why this project

Most "does X affect retention" analyses on this kind of dataset stop at a correlation from a classifier's feature importances. That's misleading: a classifier can rank "late delivery" as a top predictor of churn purely because late orders and low-retention customers share confounders (e.g. late orders skew toward higher-value purchases), not because lateness *causes* churn. This project deliberately separates the two questions:

1. **What predicts retention?** (a correlational classifier + SHAP — useful for ranking/targeting)
2. **What, if fixed, would actually change retention?** (a doubly-robust causal estimate of one specific lever: delivery lateness — useful for deciding where to invest)

and ships both, plus a dashboard that turns the causal estimate into a "move this slider, see the projected revenue impact" simulator.

## Key results

| Metric | Value |
|---|---|
| Unique customers (`customer_unique_id`, not the per-order `customer_id`) | 96,096 |
| Raw repeat-purchase rate | 3.12% |
| Repeat-purchase rate, censoring-corrected | 4.08% |
| Retention model ROC-AUC / top-decile lift | 0.61 / 1.76x |
| Causal effect of late delivery on repeat purchase (AIPW, 95% CI) | **-0.94pp** [-1.55, -0.26] |
| Naive (unadjusted) late-vs-on-time difference | -1.01pp *(confounded, don't use)* |
| Est. incremental revenue if all late deliveries were on-time (full customer base) | R$ 9,058 |
| Same estimator under 11 alternative specifications ([robustness checks](#robustness-checks)) | Negative in all 11; 95% CI excludes zero in 7; most conservative **-0.67pp** [-1.16, -0.05] |

The headline confidence interval excludes zero, and the adjusted estimate lands close to the naive one because the measured confounders are only mildly imbalanced (late orders skew toward higher order values). The robustness checks below show that the direction of the effect holds under every specification tried, while its size and significance depend on two choices the headline doesn't make: counting only re-orders placed after the first delivery, and adjusting for the month of the first order.

## Robustness checks

`src/robustness_checks.py` re-runs the stage-4 AIPW estimator (same covariates, cross-fitted nuisance models, propensity clipping and bootstrap) under alternative analysis choices, each motivated by something found in the data:

- **Re-orders placed before the first delivery.** 693 of the 2,090 repeat customers in the causal population (33%) placed all of their later orders *before* their first order was delivered, most of them on the same day (likely split baskets). Lateness can't cause those, so the stricter outcome counts only re-orders placed after the first order arrived.
- **Order month as a confounder.** Late deliveries cluster in particular months (November 2017, Black Friday: 14.4% late vs. roughly 3-5% in mid-2017), and customers from later months also had less time to re-order (monthly late share vs. monthly repeat rate: r = -0.61). Adding the first-order month to the covariates adjusts for both.
- **Fixed follow-up window.** Counting only re-orders within 247 days of the first purchase gives every customer the same observation window.
- **Calendar-day lateness.** `order_estimated_delivery_date` is always midnight, so the stage-4 flag (`delay > 0`) counts 503 parcels delivered *on* the promised day as late. The calendar-day definition treats them as on time.

| Outcome | Specification | Base rate | AIPW effect | 95% CI |
|---|---|---|---|---|
| Any 2nd order | As built (headline) | 4.05% | -0.94pp | [-1.55, -0.26] |
| Any 2nd order | + first-order month | 4.05% | -0.64pp | [-1.29, +0.11] |
| Any 2nd order | Fixed 247-day window | 3.50% | -0.59pp | [-1.17, +0.10] |
| Any 2nd order | Fixed window + month | 3.50% | -0.39pp | [-1.02, +0.35] |
| Any 2nd order | Calendar-day lateness | 4.05% | -1.06pp | [-1.74, -0.31] |
| Any 2nd order | Calendar-day lateness + window + month | 3.50% | -0.44pp | [-1.19, +0.44] |
| 2nd order after first delivery | Otherwise as built | 2.71% | -0.96pp | [-1.40, -0.45] |
| 2nd order after first delivery | + first-order month | 2.71% | -0.87pp | [-1.36, -0.27] |
| 2nd order after first delivery | + window + month | 2.15% | -0.61pp | [-1.04, -0.07] |
| 2nd order after first delivery | Calendar-day lateness + month | 2.71% | -0.94pp | [-1.47, -0.28] |
| 2nd order after first delivery | Calendar-day lateness + window + month | 2.15% | **-0.67pp** | **[-1.16, -0.05]** |

What this shows:

- The effect is negative in all 11 specifications. Relative to each specification's base rate, the drop in returning customers ranges from about 11% to 35%.
- With the original outcome, significance doesn't survive adjusting for the first-order month: part of the headline gap is timing, since Black Friday-era customers were both more often late and had less time to come back.
- With the stricter outcome (the only re-orders lateness could plausibly influence), the effect stays significant under every adjustment and is a 28-35% relative drop. The most conservative specification gives -0.67pp [-1.16, -0.05].
- The dashboard and the revenue figure use the headline specification. Under the most conservative one, the full-base revenue estimate would be roughly R$ 5,500 instead of R$ 9,058.
- From the same nuisance models, the doubly robust effect on the treated (ATT, the quantity "fix the late orders" strictly asks for) is -0.96pp, close to the -0.94pp ATE the simulator multiplies by the number of late orders.

Results are saved to `data/processed/robustness_results.csv`.

## Methodology

The pipeline runs in four stages, each a separate script in `src/`, each writing its output to `data/processed/` for the next stage (and for the dashboard) to consume. A fifth script stress-tests the stage-4 estimate.

### 1. Customer feature table (`build_customer_table.py`)
Joins `customers` + `orders` + `order_items` + `payments` + `reviews`, grouped by **`customer_unique_id`** rather than `customer_id` — in this dataset `customer_id` is a per-order surrogate key, so grouping by it would make every customer look like a first-time buyer. Also prints data-quality diagnostics (missing delivery dates, duplicate `review_id`s reused across orders, order-status breakdown, date-range sanity checks).

### 2. Leakage-free modeling table (`build_modeling_table.py`)
The table from step 1 averages a customer's *entire* order history — fine for descriptive segmentation, unusable for predicting repeat purchase, since a repeat customer's 2nd/3rd order data would leak the outcome. This script rebuilds features from each customer's **first order only**, and handles **censoring**: a customer whose first order happened recently hasn't had a fair chance to reorder yet. The script measures the actual first→second order gap among known repeat customers (90th percentile = 247 days) and drops anyone whose first order is more recent than that, rather than wrongly labeling them "not retained."

### 3. Retention model + SHAP (`train_retention_model.py`)
A gradient-boosted classifier (`HistGradientBoostingClassifier` — see note below) predicts repeat purchase from first-order attributes. This is explicitly a **correlational** model: useful for ranking customers by retention risk and surfacing which attributes associate with it, not for claiming any of them causes it.

### 4. Causal uplift estimation (`estimate_delivery_uplift.py`)
Estimates the causal effect of one concrete, actionable lever — **late vs. on-time delivery** — on repeat purchase, using **AIPW (augmented inverse propensity weighting / doubly-robust estimation)** with 5-fold cross-fitted nuisance models. Also reports:
- A covariate-balance check showing *why* a naive comparison is confounded (late orders skew toward higher order values).
- Bootstrap 95% confidence intervals.
- Heterogeneous effects (CATE) by state and product category.
- A revenue translation using the observed average order value of repeat customers.

`review_score` is deliberately excluded from the confounder set here — it's a consequence of the delivery experience (a post-treatment mediator), and adjusting for it would bias the estimate toward zero.

### 5. Robustness checks (`robustness_checks.py`)
Re-runs the stage-4 estimator with a stricter outcome (re-orders placed after the first delivery), the first-order month as an extra confounder, a fixed follow-up window, and a calendar-day definition of lateness. See [Robustness checks](#robustness-checks) for the results.

### 6. Dashboard (`app.py`)
Three tabs, reading only the pre-computed artifacts above (no model fitting at runtime):
- **Overview** — customer base KPIs and distributions.
- **Retention Drivers** — the SHAP feature-importance view, labeled as correlational.
- **Delivery Impact Simulator** — pick a state/category and a "% of late deliveries fixed," get a live projected retention and revenue impact with a confidence interval, built directly from the AIPW per-customer effect estimates.

## Project structure

```
.
├── app.py                          # Streamlit dashboard
├── requirements.txt
├── src/
│   ├── build_customer_table.py     # stage 1: descriptive customer table
│   ├── build_modeling_table.py     # stage 2: leakage-free modeling table
│   ├── train_retention_model.py    # stage 3: correlational retention model + SHAP
│   ├── estimate_delivery_uplift.py # stage 4: causal uplift estimate (AIPW)
│   └── robustness_checks.py        # stress-tests the stage-4 estimate
├── data/
│   ├── raw/                        # Kaggle CSVs (not committed — see Setup)
│   └── processed/                  # pipeline outputs, committed so the dashboard runs out of the box
└── docs/screenshots/
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Dataset**: download the [Kaggle "Brazilian E-Commerce Public Dataset by Olist"](https://www.kaggle.com/) (search that title) and place the CSVs in `data/raw/`. This step is only needed if you want to regenerate `data/processed/` from scratch — the dashboard works immediately using the committed processed outputs.

**Run the pipeline** (only needed to regenerate `data/processed/`; run in order from the repo root):

```bash
python src/build_customer_table.py
python src/build_modeling_table.py
python src/train_retention_model.py
python src/estimate_delivery_uplift.py
python src/robustness_checks.py   # optional, about a minute
```

**Run the dashboard**:

```bash
streamlit run app.py
```

## Limitations & assumptions

- **The causal estimate relies on unconfoundedness**: no unmeasured factor affects both delivery timing and repeat-purchase propensity beyond what's in the observed covariates (order value, freight ratio, installments, item count, category, state). This can't be verified from the data alone — it's a standard, but real, assumption for observational causal inference. The headline specification leaves out the purchase month, which the robustness checks show matters; seller location, seller-to-customer distance and product weight are still not included.
- **Small-segment estimates are noisy.** The dashboard's by-state breakdown will occasionally show a small state with a large, counter-directional effect (e.g. Acre) — that's sampling noise from a small subgroup, not a real reversal. Treat single-segment causal estimates with more caution as the segment shrinks.
- **The revenue estimate is a conservative lower bound**: one extra order per newly-retained customer at the average repeat-customer order value, not a full customer-lifetime-value projection. It is also GMV (item price plus freight paid by the customer), not Olist's commission revenue.
- **The data effectively ends in August 2018.** September and October 2018 contain only 20 orders, but the censoring rule measures time to the last timestamp (17 Oct 2018), so the latest cohorts had about 7 weeks less real follow-up than the 247-day window assumes.
- **`HistGradientBoostingClassifier` instead of XGBoost**: `requirements.txt` doesn't list XGBoost because the development machine had no Homebrew/`libomp`, which XGBoost's compiled library requires on macOS. scikit-learn's `HistGradientBoostingClassifier` is a comparable gradient-boosting model with no extra system dependency, and SHAP's `TreeExplainer` supports it directly.

## Tech stack

pandas, numpy, scikit-learn, SHAP, Streamlit, Plotly, matplotlib, seaborn

## Data source

[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/) (Kaggle, by olistbr) — real, anonymized orders from a Brazilian marketplace, 2016–2018.

## License

MIT — see [LICENSE](LICENSE).
