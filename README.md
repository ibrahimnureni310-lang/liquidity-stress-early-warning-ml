# liquidity-stress-early-warning-ml
End-to-end Machine Learning pipeline predicting 30-day mobile money liquidity stress (ROC-AUC: 0.8905)

# Mobile Money Liquidity Stress Early Warning System

An end-to-end machine learning pipeline predicting whether a mobile money customer will experience **liquidity stress within the next 30 days** (`liquidity_stress_next_30d`) using 6 months (`M6` → `M1`) of telecom and transaction behavior.

## Project Workflow
1. **Business Framing & Data Integrity:** Verified zero missing values and duplicates across 40,000 customer records (`85%` healthy vs. `15%` liquidity-stressed).
2. **Exploratory Data Analysis (EDA):** Identified an `M4 → M3` balance drawdown cliff among stressed users and elevated stress rates in High-Value (`19.0%`) and Low-Value (`17.2%`) segments.
3. **Domain Feature Engineering:** Engineered **40 behavioral features** capturing monthly net cash flow, average merchant ticket size, balance-to-outflow runway, recency ratios, and 6-month chronological slopes (`M6 → M1`).
4. **Zero-Leakage Preprocessing:** Applied `log1p` normalization + Z-score standardization (`StandardScaler`) for skewed financial features and One-Hot Encoding for categorical attributes inside cross-validation folds.
5. **Validation & Modeling:** Evaluated **Logistic Regression** vs. **LightGBM** via 5-Fold Stratified Cross-Validation.
6. **Interpretability & Business Action:** Used **SHAP** to identify key risk drivers (`bal_6m_slope`, recent deposits, and `M3/M4` balance transitions) and mapped risk tiers to proactive micro-liquidity interventions.

## Key Results (5-Fold Out-of-Fold)

| Model | ROC-AUC | Log-Loss |
| :--- | :---: | :---: |
| Logistic Regression (Baseline) | `0.8225` | `0.5126` |
| **LightGBM (Final Model)** | **`0.8905`** | **`0.2683`** |
