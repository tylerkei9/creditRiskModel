"""
Credit Risk Prediction Model
============================
Production-grade loan default prediction with profit optimization,
SHAP explainability, fairness analysis, and business ROI analysis.

Features:
- Multi-model benchmarking (Logistic Regression, Random Forest, XGBoost)
- Profit-based threshold optimization
- SHAP-based explainability for regulatory compliance
- Fair lending analysis with disparate impact testing
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
import shap
import warnings
import os

warnings.filterwarnings('ignore')

# Use a compatible style
try:
    plt.style.use('seaborn-v0_8-whitegrid')
except:
    plt.style.use('ggplot')
sns.set_palette("husl")

# ============================================================
# CONFIGURATION
# ============================================================
DATA_PATH = 'data/lending_club_2007_to_2018.csv'

COLS_TO_USE = [
    'loan_amnt', 'term', 'int_rate', 'installment', 'grade', 'sub_grade',
    'emp_length', 'home_ownership', 'annual_inc', 'verification_status',
    'loan_status', 'purpose', 'dti', 'fico_range_low', 'fico_range_high',
    'open_acc', 'pub_rec', 'revol_bal', 'revol_util', 'total_acc',
    'initial_list_status', 'application_type', 'mort_acc', 'pub_rec_bankruptcies'
]

# Features to analyze for fairness (proxies for protected classes)
FAIRNESS_FEATURES = ['home_ownership', 'verification_status', 'purpose']


def load_data(path):
    """Load and filter LendingClub dataset to completed loans only."""
    print(f"  Looking for data at: {path}")

    if not os.path.exists(path):
        raise FileNotFoundError(f"ERROR: Could not find '{path}'")

    available_cols = pd.read_csv(path, nrows=0).columns.tolist()
    cols_to_load = [c for c in COLS_TO_USE if c in available_cols]

    df = pd.read_csv(path, usecols=cols_to_load)

    df = df[df['loan_status'].isin(['Fully Paid', 'Charged Off'])].copy()
    df['default'] = (df['loan_status'] == 'Charged Off').astype(int)
    df = df.drop('loan_status', axis=1)

    return df


def clean_emp_length(x):
    if pd.isna(x): return np.nan
    x_str = str(x)
    if '<' in x_str: return 0
    if '+' in x_str: return 10
    try:
        return int(x_str.split()[0])
    except:
        return np.nan


def preprocess_data(df, keep_fairness_cols=False):
    """Clean data and engineer features.

    Args:
        df: Raw dataframe
        keep_fairness_cols: If True, preserve original categorical columns for fairness analysis
    """
    df = df.copy()

    # Store original categorical values for fairness analysis before encoding
    fairness_data = {}
    if keep_fairness_cols:
        for col in FAIRNESS_FEATURES:
            if col in df.columns:
                fairness_data[col] = df[col].copy()

    if 'emp_length' in df.columns:
        df['emp_length'] = df['emp_length'].apply(clean_emp_length)

    if 'term' in df.columns:
        df['term'] = df['term'].astype(str).str.extract(r'(\d+)').astype(float)

    # Feature Engineering
    df['fico_score'] = (df['fico_range_low'] + df['fico_range_high']) / 2
    df['credit_utilization_ratio'] = df['revol_bal'] / (df['annual_inc'] + 1)
    df['installment_to_income'] = df['installment'] / (df['annual_inc'] / 12 + 1)
    df['loan_to_income'] = df['loan_amnt'] / (df['annual_inc'] + 1)

    df = df.drop(['fico_range_low', 'fico_range_high'], axis=1, errors='ignore')

    # One-hot encode
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    return df, fairness_data


def split_and_impute(df, fairness_data=None):
    """Split data then impute using training set statistics only."""
    X = df.drop('default', axis=1)
    y = df['default']

    loan_amounts = X['loan_amnt'].copy()
    interest_rates = X['int_rate'].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    test_loan_amnt = loan_amounts.loc[X_test.index]
    test_int_rate = interest_rates.loc[X_test.index]

    # Extract fairness data for test set
    test_fairness_data = {}
    if fairness_data:
        for col, values in fairness_data.items():
            test_fairness_data[col] = values.loc[X_test.index]

    # Impute using ONLY training set means
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns
    train_means = X_train[numeric_cols].mean()
    X_train[numeric_cols] = X_train[numeric_cols].fillna(train_means)
    X_test[numeric_cols] = X_test[numeric_cols].fillna(train_means)

    return X_train, X_test, y_train, y_test, test_loan_amnt, test_int_rate, test_fairness_data


def train_and_compare_models(X_train, y_train, X_test, y_test):
    """Train multiple models and select the best one."""

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=50, class_weight='balanced', random_state=42, n_jobs=-1),
        'XGBoost': xgb.XGBClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=5,
            scale_pos_weight=scale_pos_weight, eval_metric='logloss',
            use_label_encoder=False, random_state=42, n_jobs=-1
        )
    }

    print(f"{'Model':<25} | {'AUC Score':<10} | {'CV Score (Mean ± Std)':<25}")
    print("-" * 65)

    best_auc = 0
    best_model = None
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    for name, model in models.items():
        if name == 'Logistic Regression':
            X_t = X_train_scaled
            X_v = X_test_scaled
        else:
            X_t = X_train
            X_v = X_test

        model.fit(X_t, y_train)
        cv_scores = cross_val_score(model, X_t, y_train, cv=3, scoring='roc_auc')
        probs = model.predict_proba(X_v)[:, 1]
        auc = roc_auc_score(y_test, probs)

        print(f"{name:<25} | {auc:.4f}     | {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

        if auc > best_auc:
            best_auc = auc
            best_model = model

    print("-" * 65)
    print(f"  Champion Model: {type(best_model).__name__}")

    return best_model, scaler


def calculate_portfolio_profit(threshold, data):
    """Calculate portfolio profit at a given risk threshold."""
    df = data.copy()
    df['approved'] = df['pred_prob'] < threshold

    conditions = [
        (df['approved']) & (df['actual_default'] == 0),
        (df['approved']) & (df['actual_default'] == 1)
    ]
    choices = [df['potential_profit'], df['potential_loss']]
    df['pnl'] = np.select(conditions, choices, default=0)

    return df['pnl'].sum(), df['approved'].sum()


def optimize_threshold(xgb_probs, y_test, test_loan_amnt, test_int_rate):
    """Find the threshold that maximizes portfolio profit."""
    test_loans = pd.DataFrame({
        'loan_amnt': test_loan_amnt.values,
        'int_rate': test_int_rate.values,
        'pred_prob': xgb_probs,
        'actual_default': y_test.values
    })

    test_loans['potential_profit'] = test_loans['loan_amnt'] * (test_loans['int_rate'] / 100)
    test_loans['potential_loss'] = -test_loans['loan_amnt']

    thresholds = np.arange(0.05, 0.95, 0.02)
    results = [calculate_portfolio_profit(t, test_loans) for t in thresholds]
    profits = [r[0] for r in results]
    approvals = [r[1] for r in results]

    optimal_idx = np.argmax(profits)

    return {
        'optimal_threshold': thresholds[optimal_idx],
        'max_profit': profits[optimal_idx],
        'approvals_at_optimal': approvals[optimal_idx],
        'thresholds': thresholds,
        'profits': profits,
        'test_loans': test_loans
    }


# ============================================================
# FAIRNESS ANALYSIS MODULE
# ============================================================

def analyze_fairness(predictions, pred_probs, threshold, test_fairness_data, y_test):
    """
    Comprehensive fair lending analysis using regulatory metrics.

    Analyzes:
    1. Disparate Impact Ratio (Four-Fifths Rule) - ECOA/FCRA compliance
    2. Statistical Parity Difference
    3. Equal Opportunity Difference (True Positive Rate parity)
    4. Predictive Equality (False Positive Rate parity)

    Args:
        predictions: Binary predictions (0=approve, 1=reject)
        pred_probs: Prediction probabilities
        threshold: Decision threshold used
        test_fairness_data: Dict of protected attribute values for test set
        y_test: Actual outcomes

    Returns:
        Dict containing fairness metrics and compliance status
    """
    results = {
        'threshold_used': threshold,
        'features_analyzed': [],
        'overall_compliance': True,
        'warnings': []
    }

    # Convert predictions to approval decisions (0 = approve, 1 = reject)
    approvals = (pred_probs < threshold).astype(int)  # 1 = approved

    for feature_name, feature_values in test_fairness_data.items():
        if feature_values is None or len(feature_values) == 0:
            continue

        feature_results = {
            'feature': feature_name,
            'groups': {},
            'disparate_impact_ratio': None,
            'passes_four_fifths_rule': None,
            'statistical_parity_difference': None,
            'equal_opportunity_difference': None,
            'group_details': []
        }

        # Clean the feature values
        clean_values = feature_values.fillna('Unknown')
        unique_groups = clean_values.unique()

        if len(unique_groups) < 2:
            continue

        # Calculate metrics per group
        group_approval_rates = {}
        group_tpr = {}  # True Positive Rate (among actual defaults, how many correctly identified)
        group_fpr = {}  # False Positive Rate (among non-defaults, how many incorrectly rejected)

        for group in unique_groups:
            mask = clean_values == group
            group_size = mask.sum()

            if group_size < 100:  # Skip groups too small for statistical significance
                continue

            group_approvals = approvals[mask]
            group_actuals = y_test.values[mask]

            # Approval rate
            approval_rate = group_approvals.mean()
            group_approval_rates[group] = approval_rate

            # True Positive Rate (sensitivity for detecting defaults)
            actual_defaults = group_actuals == 1
            if actual_defaults.sum() > 0:
                # For defaults, a "correct" prediction means we rejected them (pred=1)
                rejections = (pred_probs[mask] >= threshold)
                group_tpr[group] = rejections[actual_defaults].mean()

            # False Positive Rate (good borrowers incorrectly rejected)
            actual_good = group_actuals == 0
            if actual_good.sum() > 0:
                rejections = (pred_probs[mask] >= threshold)
                group_fpr[group] = rejections[actual_good].mean()

            feature_results['group_details'].append({
                'group': group,
                'size': int(group_size),
                'approval_rate': round(approval_rate, 4),
                'default_rate': round(group_actuals.mean(), 4)
            })

        if len(group_approval_rates) < 2:
            continue

        # Calculate Disparate Impact Ratio (Four-Fifths Rule)
        max_approval = max(group_approval_rates.values())
        min_approval = min(group_approval_rates.values())

        if max_approval > 0:
            dir_ratio = min_approval / max_approval
            feature_results['disparate_impact_ratio'] = round(dir_ratio, 4)
            feature_results['passes_four_fifths_rule'] = dir_ratio >= 0.8

            if dir_ratio < 0.8:
                results['overall_compliance'] = False
                # Find which groups
                min_group = min(group_approval_rates, key=group_approval_rates.get)
                max_group = max(group_approval_rates, key=group_approval_rates.get)
                results['warnings'].append(
                    f"ALERT: {feature_name} fails Four-Fifths Rule. "
                    f"'{min_group}' approval rate ({min_approval:.1%}) is only "
                    f"{dir_ratio:.1%} of '{max_group}' rate ({max_approval:.1%})"
                )

        # Statistical Parity Difference
        feature_results['statistical_parity_difference'] = round(max_approval - min_approval, 4)

        # Equal Opportunity Difference (TPR parity)
        if len(group_tpr) >= 2:
            tpr_diff = max(group_tpr.values()) - min(group_tpr.values())
            feature_results['equal_opportunity_difference'] = round(tpr_diff, 4)

        # Store group-level approval rates
        feature_results['groups'] = {k: round(v, 4) for k, v in group_approval_rates.items()}

        results['features_analyzed'].append(feature_results)

    return results


def print_fairness_report(fairness_results):
    """Print a formatted fairness analysis report."""
    print("\n" + "=" * 70)
    print("FAIR LENDING ANALYSIS REPORT")
    print("=" * 70)
    print(f"Decision Threshold: {fairness_results['threshold_used']:.2%}")
    print("-" * 70)

    if fairness_results['overall_compliance']:
        print("✓ COMPLIANT: All analyzed features pass the Four-Fifths Rule")
    else:
        print("⚠ ATTENTION REQUIRED: Potential disparate impact detected")
        for warning in fairness_results['warnings']:
            print(f"  • {warning}")

    print("\n" + "-" * 70)
    print("DETAILED BREAKDOWN BY FEATURE")
    print("-" * 70)

    for feature in fairness_results['features_analyzed']:
        print(f"\n► {feature['feature'].upper().replace('_', ' ')}")
        print(f"  Disparate Impact Ratio: {feature['disparate_impact_ratio']:.2%}", end="")
        if feature['passes_four_fifths_rule']:
            print(" ✓ (passes ≥80% threshold)")
        else:
            print(" ✗ (FAILS <80% threshold)")

        print(f"  Statistical Parity Diff: {feature['statistical_parity_difference']:.2%}")
        if feature['equal_opportunity_difference']:
            print(f"  Equal Opportunity Diff:  {feature['equal_opportunity_difference']:.2%}")

        print("\n  Group Approval Rates:")
        for detail in sorted(feature['group_details'], key=lambda x: x['approval_rate'], reverse=True):
            bar_length = int(detail['approval_rate'] * 30)
            bar = "█" * bar_length + "░" * (30 - bar_length)
            print(f"    {detail['group']:<20} {bar} {detail['approval_rate']:.1%} (n={detail['size']:,})")

    print("\n" + "=" * 70)
    print("REGULATORY NOTES")
    print("=" * 70)
    print("""
  • Four-Fifths Rule: Under ECOA/FCRA, approval rates for any protected
    group should be at least 80% of the highest-approved group's rate.
    
  • This analysis uses proxy variables (home ownership, verification status)
    as the dataset doesn't contain protected class information directly.
    
  • Production systems require analysis of actual protected classes
    (race, gender, age, national origin) per federal fair lending laws.
    
  • Disparate impact ≠ discrimination. Business necessity and model
    validity can justify differences, but require documentation.
""")


def create_fairness_visualization(fairness_results):
    """Create visualization for fairness analysis."""
    n_features = len(fairness_results['features_analyzed'])
    if n_features == 0:
        return None

    fig, axes = plt.subplots(1, n_features, figsize=(6 * n_features, 5))
    if n_features == 1:
        axes = [axes]

    for idx, feature in enumerate(fairness_results['features_analyzed']):
        ax = axes[idx]

        groups = [d['group'] for d in feature['group_details']]
        rates = [d['approval_rate'] for d in feature['group_details']]

        # Sort by approval rate
        sorted_data = sorted(zip(groups, rates), key=lambda x: x[1], reverse=True)
        groups, rates = zip(*sorted_data)

        colors = ['#2ecc71' if r >= max(rates) * 0.8 else '#e74c3c' for r in rates]

        bars = ax.barh(range(len(groups)), rates, color=colors)
        ax.set_yticks(range(len(groups)))
        ax.set_yticklabels([str(g)[:20] for g in groups])
        ax.set_xlabel('Approval Rate')
        ax.set_title(f"{feature['feature'].replace('_', ' ').title()}\n"
                     f"DIR: {feature['disparate_impact_ratio']:.1%} "
                     f"({'Pass' if feature['passes_four_fifths_rule'] else 'FAIL'})")

        # Add 80% threshold line
        ax.axvline(x=max(rates) * 0.8, color='orange', linestyle='--',
                   label='80% threshold', linewidth=2)
        ax.legend(loc='lower right')

        # Add percentage labels on bars
        for i, (bar, rate) in enumerate(zip(bars, rates)):
            ax.text(rate + 0.01, i, f'{rate:.1%}', va='center', fontsize=9)

    plt.suptitle('Fair Lending Analysis: Approval Rates by Group', fontsize=14, y=1.02)
    plt.tight_layout()

    return fig


# ============================================================
# VISUALIZATION
# ============================================================

def print_business_impact(results):
    """Print detailed business metrics."""
    df = results['test_loans']
    threshold = results['optimal_threshold']

    df['pred_default'] = (df['pred_prob'] >= threshold).astype(int)

    tp = len(df[(df['pred_default'] == 1) & (df['actual_default'] == 1)])
    tn = len(df[(df['pred_default'] == 0) & (df['actual_default'] == 0)])
    fp = len(df[(df['pred_default'] == 1) & (df['actual_default'] == 0)])
    fn = len(df[(df['pred_default'] == 0) & (df['actual_default'] == 1)])

    defaults_prevented_value = df[(df['pred_default'] == 1) & (df['actual_default'] == 1)]['loan_amnt'].sum()
    interest_earned = df[(df['pred_default'] == 0) & (df['actual_default'] == 0)]['potential_profit'].sum()
    money_lost = df[(df['pred_default'] == 0) & (df['actual_default'] == 1)]['loan_amnt'].sum()

    print("\n" + "=" * 60)
    print("BUSINESS IMPACT ANALYSIS")
    print("=" * 60)
    print(f"  Optimal Risk Threshold: {threshold:.2%}")
    print(f"  Loans Processed:        {len(df):,}")
    print(f"  Approval Rate:          {(tn+fn)/len(df):.1%}")
    print("-" * 60)
    print(f"  1. LOSS PREVENTION")
    print(f"     Defaults Prevented:  {tp:,}")
    print(f"     Capital Saved:       ${defaults_prevented_value/1e6:.1f}M")
    print(f"  2. REVENUE GENERATION")
    print(f"     Good Loans Funded:   {tn:,}")
    print(f"     Interest Earned:     ${interest_earned/1e6:.1f}M")
    print(f"  3. REMAINING RISK")
    print(f"     Defaults Missed:     {fn:,}")
    print(f"     Capital Lost:        ${money_lost/1e6:.1f}M")
    print("-" * 60)
    print(f"  NET PROFIT:             ${results['max_profit']/1e6:.1f}M")
    print("=" * 60)


def create_visualizations(y_test, xgb_probs, optimization_results, shap_values, X_sample,
                          feature_importance, fairness_results=None):
    """Generate analysis dashboard including fairness metrics."""
    os.makedirs('outputs', exist_ok=True)

    # Main dashboard: 2x2 grid
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # 1. ROC Curve
    ax1 = axes[0, 0]
    fpr_xgb, tpr_xgb, _ = roc_curve(y_test, xgb_probs)
    ax1.plot(fpr_xgb, tpr_xgb, color='#2ecc71', linewidth=2,
             label=f'Model (AUC={roc_auc_score(y_test, xgb_probs):.3f})')
    ax1.plot([0, 1], [0, 1], 'k--', label='Random')
    ax1.set_xlabel('False Positive Rate')
    ax1.set_ylabel('True Positive Rate')
    ax1.set_title('ROC Curve')
    ax1.legend()

    # 2. Profit Curve
    ax2 = axes[0, 1]
    profits_scaled = np.array(optimization_results['profits']) / 1e6
    ax2.plot(optimization_results['thresholds'], profits_scaled, 'b-', linewidth=2)
    ax2.axvline(optimization_results['optimal_threshold'], color='r', linestyle='--',
                label=f"Optimal: {optimization_results['optimal_threshold']:.2f}")
    ax2.fill_between(optimization_results['thresholds'], profits_scaled, alpha=0.3)
    ax2.set_xlabel('Risk Threshold')
    ax2.set_ylabel('Portfolio Profit ($M)')
    ax2.set_title('Profit Optimization Curve')
    ax2.legend()

    # 3. Confusion Matrix
    ax3 = axes[1, 0]
    optimal_preds = (xgb_probs >= optimization_results['optimal_threshold']).astype(int)
    cm = confusion_matrix(y_test, optimal_preds)
    sns.heatmap(cm, annot=True, fmt=',d', cmap='Blues', ax=ax3,
                xticklabels=['Approve', 'Reject'],
                yticklabels=['Paid', 'Default'])
    ax3.set_title(f'Confusion Matrix (Threshold: {optimization_results["optimal_threshold"]:.0%})')
    ax3.set_xlabel('Model Decision')
    ax3.set_ylabel('Actual Outcome')

    # 4. Feature Importance (SHAP)
    ax4 = axes[1, 1]
    top_n = min(10, len(feature_importance))
    top_features = feature_importance.head(top_n)['feature'].tolist()
    shap_df = pd.DataFrame(shap_values, columns=X_sample.columns)
    shap_means = shap_df[top_features].abs().mean().sort_values(ascending=True)
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(shap_means)))
    ax4.barh(range(len(shap_means)), shap_means.values, color=colors)
    ax4.set_yticks(range(len(shap_means)))
    ax4.set_yticklabels([f.replace('_', ' ').title()[:25] for f in shap_means.index])
    ax4.set_xlabel('Mean |SHAP Value|')
    ax4.set_title('Top Risk Drivers (SHAP Importance)')

    plt.tight_layout()
    plt.savefig('outputs/credit_risk_analysis.png', dpi=150, bbox_inches='tight')
    print("  Saved: outputs/credit_risk_analysis.png")

    # Fairness visualization (separate figure)
    if fairness_results and fairness_results['features_analyzed']:
        fairness_fig = create_fairness_visualization(fairness_results)
        if fairness_fig:
            fairness_fig.savefig('outputs/fairness_analysis.png', dpi=150, bbox_inches='tight')
            print("  Saved: outputs/fairness_analysis.png")
            plt.close(fairness_fig)

    plt.close(fig)


def main():
    print("=" * 60)
    print("CREDIT RISK MODEL (PRODUCTION MODE)")
    print("=" * 60)

    # 1. Load & Preprocess (keep fairness columns)
    df = load_data(DATA_PATH)
    df, fairness_data = preprocess_data(df, keep_fairness_cols=True)

    # 2. Split
    X_train, X_test, y_train, y_test, test_loan_amnt, test_int_rate, test_fairness_data = \
        split_and_impute(df, fairness_data)
    print(f"\nData loaded: {len(X_train):,} training samples, {len(X_test):,} test samples")

    # 3. Train & Compare Models
    print("\n[TRAINING & EVALUATION]")
    best_model, scaler = train_and_compare_models(X_train, y_train, X_test, y_test)

    if isinstance(best_model, LogisticRegression):
        X_test_trans = scaler.transform(X_test)
    else:
        X_test_trans = X_test

    xgb_probs = best_model.predict_proba(X_test_trans)[:, 1]

    # 4. Optimize & Analyze Business Impact
    results = optimize_threshold(xgb_probs, y_test, test_loan_amnt, test_int_rate)
    print_business_impact(results)

    # 5. Fairness Analysis
    print("\n[FAIRNESS ANALYSIS]")
    predictions = (xgb_probs >= results['optimal_threshold']).astype(int)
    fairness_results = analyze_fairness(
        predictions, xgb_probs, results['optimal_threshold'],
        test_fairness_data, y_test
    )
    print_fairness_report(fairness_results)

    # 6. SHAP Explanations
    print("\n[EXPLAINABILITY]")
    print("  Generating SHAP values (this may take a moment)...")

    if hasattr(best_model, 'get_booster'):
        explainer = shap.TreeExplainer(best_model)
        X_sample = X_test.iloc[:500]
        shap_values = explainer.shap_values(X_sample)
    else:
        explainer = shap.LinearExplainer(best_model, X_train) if isinstance(best_model, LogisticRegression) \
            else shap.KernelExplainer(best_model.predict_proba, X_train.iloc[:50])
        X_sample = X_test.iloc[:100]
        shap_values = explainer.shap_values(X_sample)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

    feature_importance = pd.DataFrame({
        'feature': X_test.columns,
        'importance': np.abs(shap_values).mean(0)
    }).sort_values('importance', ascending=False)

    # 7. Create Visualizations
    create_visualizations(y_test, xgb_probs, results, shap_values, X_sample,
                          feature_importance, fairness_results)

    print("\n" + "=" * 60)
    print("DONE! Check the 'outputs' folder for visualizations.")
    print("=" * 60)


if __name__ == "__main__":
    main()