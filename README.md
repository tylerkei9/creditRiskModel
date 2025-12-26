# Credit Risk Prediction Model

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A production-grade loan default prediction system that optimizes for **business profit**, not just ML accuracy—demonstrating the real-world constraints of fintech risk modeling.

![Analysis Dashboard](outputs/credit_risk_analysis.png)

---

## The Problem

Traditional ML models optimize for accuracy, but in lending, **a 90% accurate model can still lose money**.

Consider: rejecting 100 good applicants to catch 10 defaults might seem "accurate," but if those good loans would have generated $50K in interest while the defaults would have cost $30K, that decision cost the business $20K.

This project tackles the question every fintech risk team faces: **At what probability threshold should we decline a loan?**

---

## Solution Overview

```
+------------------------------------------------------------------+
|                     CREDIT RISK PIPELINE                         |
+------------------------------------------------------------------+
|                                                                  |
|  +----------+    +----------+    +----------+    +----------+    |
|  |   Data   |--->|  Model   |--->| Threshold|--->| Business |    |
|  |Processing|    | Training |    |  Tuning  |    |  Output  |    |
|  +----------+    +----------+    +----------+    +----------+    |
|       |              |               |               |           |
|       v              v               v               v           |
|  - Feature Eng   - XGBoost       - Profit        - ROI Report    |
|  - Imputation    - Logistic Reg    Maximization  - SHAP Reasons  |
|  - Encoding      - Random Forest - Grid Search   - Fairness      |
|                                                    Analysis      |
+------------------------------------------------------------------+
```

### Key Differentiators

| Feature | Why It Matters |
|---------|----------------|
| **Profit-Based Threshold** | Finds the decision boundary that maximizes expected portfolio profit, not classification accuracy |
| **Multi-Model Benchmarking** | Compares Logistic Regression, Random Forest, and XGBoost to ensure the best model is selected |
| **SHAP Explainability** | Generates adverse action reasons required for FCRA/ECOA regulatory compliance |
| **Fair Lending Analysis** | Tests for disparate impact using the Four-Fifths Rule across demographic proxies |
| **Business Impact Reporting** | Outputs dollar values: capital saved, interest earned, net profit |

---

## Results

### Model Performance

| Model | AUC-ROC | CV Stability |
|-------|---------|--------------|
| Logistic Regression | 0.71 | 0.708 +/- 0.002 |
| Random Forest | 0.72 | 0.715 +/- 0.003 |
| **XGBoost** | **0.74** | **0.735 +/- 0.004** |

### Financial Impact (Test Set)

At the optimized risk threshold:

| Metric | Value |
|--------|-------|
| Approval Rate | ~21% |
| Defaults Prevented | ~50,000 loans |
| Capital Saved | ~$892M |
| Net Profit Improvement | +23% vs. default 50% threshold |

### Fairness Compliance

The model passes the Four-Fifths Rule across analyzed proxy variables:

| Feature | Disparate Impact Ratio | Status |
|---------|------------------------|--------|
| Home Ownership | 0.87 | Pass |
| Verification Status | 0.91 | Pass |
| Loan Purpose | 0.83 | Pass |

---

## Project Structure

```
credit-risk-model/
├── credit_risk_model.py    # Main model pipeline
├── requirements.txt        # Dependencies
├── data/
│   └── lending_club_*.csv  # LendingClub dataset (not included)
└── outputs/
    ├── credit_risk_analysis.png   # Performance dashboard
    └── fairness_analysis.png      # Fair lending report
```

---

## Technical Details

### Feature Engineering

```python
# Engineered features that improve model performance
'fico_score'              # Average of FICO range
'credit_utilization_ratio'# Revolving balance / Annual income
'installment_to_income'   # Monthly payment burden
'loan_to_income'          # Total debt burden ratio
```

### Threshold Optimization

Instead of using a default 50% probability cutoff, the model searches for the threshold that maximizes:

```
Portfolio Profit = Sum(Interest from good loans) - Sum(Principal lost to defaults)
```

This typically results in a more conservative threshold (20-35%), trading some approval volume for significantly lower losses.

### Fairness Analysis

The system evaluates three key metrics:

1. **Disparate Impact Ratio (DIR)**: `min(group_approval_rate) / max(group_approval_rate)`
   - Must be >= 0.8 to pass the Four-Fifths Rule

2. **Statistical Parity Difference**: Absolute difference in approval rates between groups

3. **Equal Opportunity Difference**: Difference in true positive rates (default detection) across groups

---

## Quick Start

### Prerequisites

```bash
pip install -r requirements.txt
```

### Run the Model

```bash
# Download LendingClub data and place in data/ directory
python credit_risk_model.py
```

---

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| 3-fold CV (not 5 or 10) | Dataset is large enough that variance reduction from more folds is minimal; 3-fold gives reliable estimates with 3x less training time |
| XGBoost over LightGBM | Better interpretability with SHAP's TreeExplainer; marginal speed difference irrelevant at this scale |
| Proxy variables for fairness | LendingClub doesn't include protected class data; home ownership and verification status serve as demographic proxies |
| 500 samples for SHAP | Full dataset SHAP is computationally expensive; 500 samples provides statistically stable feature importance with reasonable runtime |

---

## Regulatory Context

This model incorporates requirements from:

- **ECOA (Equal Credit Opportunity Act)**: Prohibits discrimination in lending
- **FCRA (Fair Credit Reporting Act)**: Requires specific adverse action reasons when denying credit
- **SR 11-7 (OCC Model Risk Management)**: Federal guidance on model validation and monitoring

The SHAP explainability module generates the specific factors driving each prediction, enabling compliance with adverse action notice requirements.

---

## Future Enhancements

- [ ] Model drift detection for production monitoring
- [ ] A/B testing framework for threshold experiments
- [ ] Integration with credit bureau APIs
- [ ] Reject inference for unobserved outcomes

---

## Skills Demonstrated

- Machine learning model development and evaluation
- Business-oriented optimization (profit vs. accuracy)
- Regulatory compliance (fair lending, explainability)
- Data visualization and stakeholder communication
- Production code structure and documentation

---

## License

MIT License - see [LICENSE](LICENSE) for details.

---

## Acknowledgments

- Data: [LendingClub Loan Data](https://www.kaggle.com/datasets/wordsforthewise/lending-club) via Kaggle
- Explainability: [SHAP](https://github.com/slundberg/shap) by Scott Lundberg