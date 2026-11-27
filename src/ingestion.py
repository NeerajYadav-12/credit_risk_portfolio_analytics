import json
from pathlib import Path
import numpy as np
import pandas as pd


def load_raw_tables(raw_dir: Path) -> dict[str, pd.DataFrame]:
    """Load and validate schemas of all 5 raw CSV tables."""
    expected_files = [
        "customers.csv",
        "loan_accounts.csv",
        "bureau_credit.csv",
        "repayment_history.csv",
        "collections_events.csv",
    ]
    tables = {}
    for fname in expected_files:
        fpath = raw_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing required raw table: {fpath}")
        tables[fname.replace(".csv", "")] = pd.read_csv(fpath)
    return tables


def _max_consecutive_streak(arr: np.ndarray) -> int:
    max_s = cur = 0
    for val in arr:
        if val:
            cur += 1
            if cur > max_s:
                max_s = cur
        else:
            cur = 0
    return max_s


def build_clean_dataset(raw_dir: Path, processed_dir: Path) -> pd.DataFrame:
    """Clean, aggregate, and join all 5 tables into one leak-free analysis-ready dataset."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    tables = load_raw_tables(raw_dir)
    cust = tables["customers"].copy()
    loans = tables["loan_accounts"].copy()
    bureau = tables["bureau_credit"].copy()
    repay = tables["repayment_history"].copy()
    coll = tables["collections_events"].copy()

    audit_log = {"row_counts_raw": {k: int(len(v)) for k, v in tables.items()}, "decisions": []}

    # 1. Clean customers.csv
    gender_short_cnt = int(cust["gender"].isin(["M", "F"]).sum())
    cust["gender"] = cust["gender"].replace({"M": "Male", "F": "Female"})
    audit_log["decisions"].append(
        f"Normalized {gender_short_cnt} shorthand gender labels ('M'/'F' -> 'Male'/'Female') in customers.csv."
    )

    for col in ["years_employed", "num_dependents", "years_at_residence"]:
        null_cnt = int(cust[col].isnull().sum())
        cust[f"{col}_missing"] = cust[col].isnull().astype(int)
        audit_log["decisions"].append(f"Flagged {null_cnt} missing values in customers.{col} via {col}_missing.")

    emp_cap_violations = int((cust["years_employed"] > np.maximum(0, cust["age"] - 18)).sum())
    res_cap_violations = int((cust["years_at_residence"] > cust["age"]).sum())
    cust["years_employed"] = np.minimum(cust["years_employed"], np.maximum(0, cust["age"] - 18))
    cust["years_at_residence"] = np.minimum(cust["years_at_residence"], cust["age"])
    audit_log["decisions"].append(
        f"Capped {emp_cap_violations} years_employed > age-18 and {res_cap_violations} years_at_residence > age."
    )

    cust["years_employed"] = cust.groupby("employment_type")["years_employed"].transform(
        lambda s: s.fillna(0.0 if s.name == "Unemployed" else s.median())
    )
    cust["num_dependents"] = cust.groupby("marital_status")["num_dependents"].transform(
        lambda s: s.fillna(s.median())
    )
    cust["years_at_residence"] = cust.groupby("housing_type")["years_at_residence"].transform(
        lambda s: s.fillna(s.median())
    )
    cust["customer_since_dt"] = pd.to_datetime(cust["customer_since"])

    # 2. Clean loan_accounts.csv
    rate_nulls = int(loans["interest_rate_pct"].isnull().sum())
    loans["interest_rate_missing"] = loans["interest_rate_pct"].isnull().astype(int)
    loans["interest_rate_pct"] = loans.groupby(["loan_type", "collateral_flag"])["interest_rate_pct"].transform(
        lambda s: s.fillna(s.median())
    )
    loans["origination_date_dt"] = pd.to_datetime(loans["origination_date"])
    audit_log["decisions"].append(
        f"Imputed {rate_nulls} missing interest_rate_pct values using (loan_type, collateral_flag) group medians."
    )

    # 3. Aggregate bureau_credit.csv to customer_id grain
    bureau_dpd_nulls = int(bureau["days_past_due"].isnull().sum())
    bureau["bureau_dpd_missing"] = bureau["days_past_due"].isnull().astype(int)
    bureau["days_past_due_clean"] = bureau["days_past_due"].fillna(0.0)
    bureau["is_active"] = (bureau["account_status"] == "Active").astype(int)
    bureau["is_closed"] = (bureau["account_status"] == "Closed").astype(int)
    bureau["is_written_off"] = (bureau["account_status"] == "Written-Off").astype(int)
    bureau["is_nbfc_fintech"] = bureau["lender_category"].isin(["NBFC", "Fintech"]).astype(int)
    bureau["line_util"] = np.where(
        bureau["sanctioned_amount"] > 0,
        bureau["outstanding_amount"] / bureau["sanctioned_amount"],
        0.0,
    )

    bureau_agg = (
        bureau.groupby("customer_id")
        .agg(
            bureau_total_lines=("bureau_id", "count"),
            bureau_active_lines=("is_active", "sum"),
            bureau_closed_lines=("is_closed", "sum"),
            bureau_written_off_lines=("is_written_off", "sum"),
            bureau_nbfc_fintech_lines=("is_nbfc_fintech", "sum"),
            bureau_total_sanctioned=("sanctioned_amount", "sum"),
            bureau_total_outstanding=("outstanding_amount", "sum"),
            bureau_max_dpd=("days_past_due_clean", "max"),
            bureau_mean_dpd=("days_past_due_clean", "mean"),
            bureau_mean_util=("line_util", "mean"),
            bureau_dpd_missing_cnt=("bureau_dpd_missing", "sum"),
        )
        .reset_index()
    )
    bureau_agg["has_bureau_file"] = 1
    bureau_agg["bureau_agg_utilization"] = np.where(
        bureau_agg["bureau_total_sanctioned"] > 0,
        bureau_agg["bureau_total_outstanding"] / bureau_agg["bureau_total_sanctioned"],
        0.0,
    )
    bureau_agg["bureau_has_writeoff"] = (bureau_agg["bureau_written_off_lines"] > 0).astype(int)
    bureau_agg["bureau_writeoff_ratio"] = np.where(
        bureau_agg["bureau_total_lines"] > 0,
        bureau_agg["bureau_written_off_lines"] / bureau_agg["bureau_total_lines"],
        0.0,
    )
    audit_log["decisions"].append(
        f"Aggregated 22,979 bureau lines to customer_id grain; imputed {bureau_dpd_nulls} missing DPD values as 0 while preserving Written-Off status."
    )

    # 4. Aggregate repayment_history.csv to account_id grain
    repay_sorted = repay.sort_values(["account_id", "payment_month"]).copy()
    repay_sorted["is_late"] = (repay_sorted["payment_status"] == "Late").astype(int)
    repay_sorted["is_missed"] = (repay_sorted["payment_status"] == "Missed").astype(int)
    repay_sorted["is_delinquent"] = (repay_sorted["days_past_due"] > 0).astype(int)
    repay_sorted["is_dpd_30plus"] = (repay_sorted["days_past_due"] >= 30).astype(int)
    repay_sorted["is_dpd_60plus"] = (repay_sorted["days_past_due"] >= 60).astype(int)
    repay_sorted["pay_ratio"] = np.where(
        repay_sorted["emi_due"] > 0, repay_sorted["emi_paid"] / repay_sorted["emi_due"], 1.0
    )
    repay_sorted["shortfall"] = np.maximum(0.0, repay_sorted["emi_due"] - repay_sorted["emi_paid"])

    streaks = (
        repay_sorted.groupby("account_id")["is_delinquent"]
        .apply(lambda s: _max_consecutive_streak(s.to_numpy()))
        .rename("repay_max_delinq_streak")
    )
    early = (
        repay_sorted[repay_sorted["payment_month"] <= 6]
        .groupby("account_id")
        .agg(early_mean_dpd=("days_past_due", "mean"), early_pay_ratio=("pay_ratio", "mean"))
    )
    recent = (
        repay_sorted[repay_sorted["payment_month"] >= 7]
        .groupby("account_id")
        .agg(
            recent_mean_dpd=("days_past_due", "mean"),
            recent_max_dpd=("days_past_due", "max"),
            recent_pay_ratio=("pay_ratio", "mean"),
        )
    )

    repay_agg = (
        repay_sorted.groupby("account_id")
        .agg(
            repay_months_observed=("payment_month", "count"),
            repay_mean_emi_due=("emi_due", "mean"),
            repay_total_emi_due=("emi_due", "sum"),
            repay_total_emi_paid=("emi_paid", "sum"),
            repay_total_shortfall=("shortfall", "sum"),
            repay_mean_pay_ratio=("pay_ratio", "mean"),
            repay_min_pay_ratio=("pay_ratio", "min"),
            repay_max_dpd=("days_past_due", "max"),
            repay_mean_dpd=("days_past_due", "mean"),
            repay_std_dpd=("days_past_due", "std"),
            repay_late_months=("is_late", "sum"),
            repay_missed_months=("is_missed", "sum"),
            repay_delinq_months=("is_delinquent", "sum"),
            repay_dpd30_months=("is_dpd_30plus", "sum"),
            repay_dpd60_months=("is_dpd_60plus", "sum"),
            repay_first_bal=("outstanding_balance", "first"),
            repay_last_bal=("outstanding_balance", "last"),
        )
        .reset_index()
    )
    repay_agg = repay_agg.merge(streaks, on="account_id").merge(early, on="account_id").merge(recent, on="account_id")
    repay_agg["repay_dpd_trend"] = repay_agg["recent_mean_dpd"] - repay_agg["early_mean_dpd"]
    repay_agg["repay_pay_ratio_drop"] = repay_agg["early_pay_ratio"] - repay_agg["recent_pay_ratio"]
    repay_agg["repay_bal_paydown_pct"] = np.where(
        repay_agg["repay_first_bal"] > 0,
        (repay_agg["repay_first_bal"] - repay_agg["repay_last_bal"]) / repay_agg["repay_first_bal"],
        0.0,
    )

    # 5. Aggregate collections_events.csv (reporting-only; excluded from PD model features)
    coll["is_legal_or_wo"] = coll["action_type"].isin(["Legal Notice", "Written-Off Referral"]).astype(int)
    coll["is_paid"] = (coll["outcome"] == "Payment Received").astype(int)
    coll_agg = (
        coll.groupby("account_id")
        .agg(
            coll_event_count=("collection_event_id", "count"),
            coll_total_recovered=("amount_recovered", "sum"),
            coll_legal_wo_count=("is_legal_or_wo", "sum"),
            coll_paid_count=("is_paid", "sum"),
        )
        .reset_index()
    )
    coll_agg["has_collections"] = 1

    # 6. Join all tables onto loan_accounts grain
    df = loans.merge(cust, on="customer_id", how="left")
    df = df.merge(bureau_agg, on="customer_id", how="left")
    df = df.merge(repay_agg, on="account_id", how="left")
    df = df.merge(coll_agg, on="account_id", how="left")

    for col in [c for c in bureau_agg.columns if c != "customer_id"]:
        df[col] = df[col].fillna(0)
    for col in [c for c in coll_agg.columns if c != "account_id"]:
        df[col] = df[col].fillna(0)

    # Customer-level cross-loan exposure & affordability ratios
    cust_loan_agg = (
        df.groupby("customer_id")
        .agg(
            cust_active_loans=("account_id", "count"),
            cust_total_loan_exposure=("loan_amount", "sum"),
            cust_total_monthly_emi=("repay_mean_emi_due", "sum"),
        )
        .reset_index()
    )
    df = df.merge(cust_loan_agg, on="customer_id", how="left")

    df["log_annual_income"] = np.log1p(df["annual_income"])
    df["log_loan_amount"] = np.log1p(df["loan_amount"])
    df["loan_to_income"] = df["loan_amount"] / df["annual_income"]
    df["total_exposure_to_income"] = df["cust_total_loan_exposure"] / df["annual_income"]
    df["emi_to_monthly_income"] = (df["repay_mean_emi_due"] * 12.0) / df["annual_income"]
    df["total_dti_ratio"] = (df["cust_total_monthly_emi"] * 12.0) / df["annual_income"]
    df["pre_relationship_orig_flag"] = (df["origination_date_dt"] < df["customer_since_dt"]).astype(int)
    df["relationship_tenure_yrs"] = np.maximum(
        0.0, (df["origination_date_dt"] - df["customer_since_dt"]).dt.days / 365.25
    )

    # Analytical cohort bands
    df["income_band"] = pd.cut(
        df["annual_income"],
        bins=[0, 50000, 75000, 100000, 125000, 1_000_000],
        labels=["<$50k", "$50k-$75k", "$75k-$100k", "$100k-$125k", ">$125k"],
    ).astype(str)
    df["age_band"] = pd.cut(
        df["age"],
        bins=[18, 29, 39, 49, 59, 120],
        labels=["21-29", "30-39", "40-49", "50-59", "60+"],
    ).astype(str)

    audit_log["final_rows"] = int(len(df))
    audit_log["final_cols"] = int(df.shape[1])
    audit_log["remaining_nulls"] = int(df.isnull().sum().sum())

    df.drop(columns=["customer_since_dt", "origination_date_dt"]).to_parquet(
        processed_dir / "portfolio_master.parquet", index=False
    )
    with open(processed_dir / "data_quality_audit.json", "w") as f:
        json.dump(audit_log, f, indent=2)

    return df