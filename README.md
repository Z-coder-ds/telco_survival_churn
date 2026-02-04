# Telco Customer Churn Survival Analysis

Cox Time-Varying model to predict customer churn and calculate Customer Lifetime Value (CLV) for a telecommunications company.

## Key Findings

### Churn Drivers (Hazard Ratios)
| Factor | Hazard Ratio | Impact |
|--------|--------------|--------|
| **Poor Signal (`service_index_Red`)** | **2.09** | 🔴 Customers with poor service quality are **2x more likely to churn** |
| **Out of Contract (`OOC`)** | **1.25** | ⚠️ 25% higher churn risk when contract expires |
| **In Contract** | **0.82** | ✅ 18% lower risk - contracts protect retention |
| **Monthly Charge** | **1.00** | Minimal effect per dollar, but statistically significant |
| **Network Outages** | **1.00** | Small but measurable impact on churn |

### Business Recommendations
1. **Priority #1**: Proactively address "Red" service index customers before they churn
2. **Contract Renewals**: Target OOC customers with renewal campaigns
3. **Service Quality**: Focus on network stability over price promotions

## Project Structure

```
telco_survival_churn/
├── data/
│   ├── telco_customer_snapshots.csv    # Monthly customer records (generated)
│   ├── hazard_ratios.png               # Model coefficient visualization
│   └── survival_curves_by_contract.png # Retention curves by contract status
├── notebooks/
│   └── analysis.ipynb                  # Interactive analysis (⭐ Start here)
├── src/
│   ├── generate_data.py                # Synthetic data generator
│   └── analysis_script.py              # Standalone analysis script
└── README.md
```

## Quick Start

### 1. Setup Environment
```bash
# Install uv (if needed)
pip install uv

# Install dependencies
uv sync
```

### 2. Run Analysis

**Option A: Jupyter Notebook** (Recommended)
```bash
uv run jupyter notebook notebooks/analysis.ipynb
```

**Option B: Python Script**
```bash
uv run python src/analysis_script.py
```

### 3. Generate New Data (Optional)
```bash
uv run python src/generate_data.py
```

## Analysis Details

### Model: Cox Time-Varying Regression
- **Type**: `CoxTimeVaryingFitter` from `lifelines`
- **Timeline**: Customer tenure (days)
- **Time-Varying Covariates**: Contract status, service quality, usage patterns
- **Event**: Customer churn

### What's Included
1. **Model Summary**: Coefficient estimates, p-values, confidence intervals
2. **Survival Curves**: Estimated retention by contract status
3. **Assumptions Check**: Coefficient stability diagnostics
4. **CLV Calculation**: 24-month customer lifetime value estimates

### Interpreting Results

**Coefficient Stability:**
- `|coef| / se(coef)| > 3` → Strong, reliable effect
- `p < 0.05` → Statistically significant

**Survival Curves:**
- Shows how different contract statuses affect retention probability over time
- All other factors held at their mean values

## Model Assumptions

### Proportional Hazards (PH)
- **Assumption**: Coefficient effects are **constant over time**
- **What Varies**: Covariate values (contract status, service quality)
- **Check**: Inspect standard errors and coefficient stability

> **Note**: `CoxTimeVaryingFitter` does not support standard Schoenfeld residual tests. To test time-varying coefficients, create interaction terms like `covariate * log(time)`.

## Dependencies

Managed via `uv` (see `pyproject.toml`):
- `pandas`
- `numpy`
- `matplotlib`
- `lifelines`
- `jupyter`

## License

MIT
