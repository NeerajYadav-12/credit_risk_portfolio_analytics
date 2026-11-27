import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CAT_FEATURES = ["loan_type", "employment_type", "region", "city_tier", "housing_type", "education_level"]
NUM_FEATURES = [
    "log_loan_amount", "interest_rate_pct", "tenure_months", "collateral_flag",
    "age", "years_employed", "log_annual_income", "num_dependents", "years_at_residence",
    "cust_active_loans", "loan_to_income", "total_exposure_to_income", "emi_to_monthly_income", "total_dti_ratio",
    "has_bureau_file", "bureau_total_lines", "bureau_active_lines", "bureau_written_off_lines",
    "bureau_has_writeoff", "bureau_writeoff_ratio", "bureau_nbfc_fintech_lines",
    "bureau_max_dpd", "bureau_mean_dpd", "bureau_mean_util", "bureau_agg_utilization",
    "repay_mean_pay_ratio", "repay_min_pay_ratio", "repay_max_dpd", "repay_mean_dpd", "repay_std_dpd",
    "repay_late_months", "repay_missed_months", "repay_delinq_months", "repay_dpd30_months",
    "repay_max_delinq_streak", "repay_dpd_trend", "repay_bal_paydown_pct",
]

LGD_MAP = {
    "Mortgage": 0.25,
    "Auto Loan": 0.40,
    "Business Loan": 0.65,
    "Personal Loan": 0.75,
    "Credit Card": 0.80,
}


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    auc = float(roc_auc_score(y_true, y_prob))
    gini = float(2.0 * auc - 1.0)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    ks = float(np.max(tpr - fpr))
    pr_auc = float(average_precision_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))
    return {
        "roc_auc": round(auc, 4),
        "ks_stat": round(ks, 4),
        "ks_pct": round(ks * 100, 2),
        "gini": round(gini, 4),
        "gini_pct": round(gini * 100, 2),
        "pr_auc": round(pr_auc, 4),
        "brier_score": round(brier, 4),
    }


def train_and_score_models(df: pd.DataFrame, models_dir: Path, processed_dir: Path) -> pd.DataFrame:
    """Train Logistic Regression baseline + Gradient Boosting challenger using customer-grouped split."""
    models_dir.mkdir(parents=True, exist_ok=True)
    features = CAT_FEATURES + NUM_FEATURES
    X = df[features]
    y = df["target_default"].to_numpy()
    groups = df["customer_id"].to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(sgkf.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # 1. Baseline: L2-regularized Logistic Regression
    pre_lr = ColumnTransformer(
        [
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CAT_FEATURES),
        ]
    )
    lr_pipe = Pipeline([("pre", pre_lr), ("clf", LogisticRegression(max_iter=1000, C=0.2, random_state=42))])
    lr_pipe.fit(X_train, y_train)
    lr_test_prob = lr_pipe.predict_proba(X_test)[:, 1]
    lr_metrics = compute_metrics(y_test, lr_test_prob)

    # 2. ML Challenger: Gradient Boosting Classifier
    pre_gb = ColumnTransformer(
        [
            ("num", "passthrough", NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        ]
    )
    gb_pipe = Pipeline(
        [
            ("pre", pre_gb),
            (
                "clf",
                GradientBoostingClassifier(
                    n_estimators=120,
                    learning_rate=0.04,
                    max_depth=3,
                    min_samples_leaf=60,
                    subsample=0.8,
                    random_state=42,
                ),
            ),
        ]
    )
    gb_pipe.fit(X_train, y_train)
    gb_test_prob = gb_pipe.predict_proba(X_test)[:, 1]
    gb_metrics = compute_metrics(y_test, gb_test_prob)

    # Permutation importance on held-out test set
    perm_lr = permutation_importance(lr_pipe, X_test, y_test, n_repeats=10, scoring="roc_auc", random_state=42, n_jobs=-1)
    perm_gb = permutation_importance(gb_pipe, X_test, y_test, n_repeats=10, scoring="roc_auc", random_state=42, n_jobs=-1)

    imp_df = (
        pd.DataFrame(
            {
                "feature": features,
                "lr_auc_drop": np.round(perm_lr.importances_mean, 5),
                "gb_auc_drop": np.round(perm_gb.importances_mean, 5),
            }
        )
        .sort_values("lr_auc_drop", ascending=False)
        .reset_index(drop=True)
    )

    # Score full portfolio using Champion (Logistic Regression) + Challenger (Gradient Boosting)
    scored = df.copy()
    scored["pd_score"] = lr_pipe.predict_proba(X)[:, 1]
    scored["pd_challenger"] = gb_pipe.predict_proba(X)[:, 1]
    scored["risk_tier"] = pd.cut(
        scored["pd_score"],
        bins=[-0.001, 0.10, 0.18, 0.30, 1.001],
        labels=["Low (<10%)", "Moderate (10-18%)", "Elevated (18-30%)", "High (>=30%)"],
    ).astype(str)
    scored["lgd_assumed"] = scored["loan_type"].map(LGD_MAP).fillna(0.65)
    scored["expected_loss"] = scored["pd_score"] * scored["lgd_assumed"] * scored["loan_amount"]

    # Account-level local log-odds attribution for explainable driver cards
    scaler = lr_pipe.named_steps["pre"].named_transformers_["num"]
    ohe = lr_pipe.named_steps["pre"].named_transformers_["cat"]
    coefs = lr_pipe.named_steps["clf"].coef_[0]
    num_coefs = coefs[: len(NUM_FEATURES)]
    cat_coefs = coefs[len(NUM_FEATURES) :]
    cat_names = ohe.get_feature_names_out(CAT_FEATURES)

    X_num_scaled = scaler.transform(scored[NUM_FEATURES])
    num_contribs = X_num_scaled * num_coefs  # shape: (N, len(NUM_FEATURES))
    X_cat_enc = ohe.transform(scored[CAT_FEATURES]).toarray()
    cat_contribs = X_cat_enc * cat_coefs

    all_names = list(NUM_FEATURES) + list(cat_names)
    all_contribs = np.hstack([num_contribs, cat_contribs])

    top_drivers = []
    for row_vals in all_contribs:
        idx_sorted = np.argsort(np.abs(row_vals))[::-1][:5]
        drivers = [
            {"feature": all_names[i], "log_odds_impact": round(float(row_vals[i]), 3)}
            for i in idx_sorted
        ]
        top_drivers.append(json.dumps(drivers))
    scored["top_risk_drivers_json"] = top_drivers

    model_report = {
        "split_method": "StratifiedGroupKFold(n_splits=5, group=customer_id, random_state=42) -> 80/20 holdout",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "champion_model": "Logistic Regression (L2, C=0.2)",
        "metrics": {
            "logistic_regression_baseline": lr_metrics,
            "gradient_boosting_challenger": gb_metrics,
        },
        "feature_importance": imp_df.head(15).to_dict(orient="records"),
    }

    joblib.dump({"lr_pipe": lr_pipe, "gb_pipe": gb_pipe, "features": features}, models_dir / "pd_models.joblib")
    with open(processed_dir / "model_report.json", "w") as f:
        json.dump(model_report, f, indent=2)

    return scored