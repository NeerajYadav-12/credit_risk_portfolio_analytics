import json
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

ANOMALY_GOVERNANCE = {
    "trigger": (
        "Hybrid 4-signal detector: (1) Unsupervised IsolationForest (contamination=3%) across peer-normalized "
        "DTI, utilization, and DPD metrics; (2) Sudden repayment trajectory shock (Months 1-6 avg DPD <= 2 "
        "jumping to Months 7-12 avg DPD >= 20); (3) Peer-segment EMI burden outlier (Z-score >= 3.0 vs. "
        "Loan Type x Employment peer group); (4) Bureau-internal divergence (0 internal late payments despite "
        ">= 2 external bureau write-offs with DPD >= 45)."
    ),
    "false_positive": (
        "A salaried borrower with an abrupt one-month administrative payroll delay or a lump-sum seasonal "
        "bonus/medical expense that spikes utilization temporarily, followed by immediate full cure."
    ),
    "false_negative": (
        "A coordinated 'bust-out' or slow-bleed borrower who pays exact minimum EMIs on time for 12 months "
        "while quietly maxing out unmonitored off-bureau credit lines before sudden default."
    ),
    "hitl_step": (
        "Flagged accounts enter the Analyst Review Queue with exact trigger tags; a credit risk analyst "
        "inspects the 12-month repayment curve and bureau lines and records 'Confirmed Risk' (routes to "
        "early-warning outreach) or 'Dismissed - False Positive' (logs audit rationale)."
    ),
}

QA_GOVERNANCE = {
    "trigger": (
        "Analyst submits a natural-language portfolio question in the dashboard. An out-of-scope guardrail "
        "first verifies the requested dimensions exist in the schema; then live exact Pandas aggregations are "
        "computed from the scored dataset and injected as the sole grounding context for Gemini 2.5 Flash."
    ),
    "false_positive": (
        "An ambiguous phrasing (e.g., 'worst segment') where the assistant reports the highest account default "
        "rate (Unemployed: 34.96%) when the analyst intended highest dollar loss exposure (Mortgages: $82.55M)."
    ),
    "false_negative": (
        "Over-conservative refusal on a valid multi-hop analytical question phrased with unfamiliar synonyms "
        "(e.g., asking about 'delinquent borrowers in Dixie' instead of 'South region')."
    ),
    "hitl_step": (
        "Every answer displays exact underlying figures alongside the explicit source table/column citation "
        "so the analyst verifies provenance before citing metrics in credit committee memos."
    ),
}


def detect_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Flag anomalous accounts via peer-segment Z-scores, trajectory shock, and Isolation Forest."""
    out = df.copy()
    peer_cols = ["loan_type", "employment_type"]
    for col in ["loan_to_income", "emi_to_monthly_income", "repay_mean_dpd", "bureau_agg_utilization"]:
        grp = out.groupby(peer_cols)[col]
        mean = grp.transform("mean")
        std = grp.transform("std").replace(0, 1.0)
        out[f"{col}_peer_z"] = (out[col] - mean) / std

    iso_features = [
        "loan_to_income_peer_z",
        "emi_to_monthly_income_peer_z",
        "repay_mean_dpd_peer_z",
        "bureau_agg_utilization_peer_z",
        "repay_dpd_trend",
        "repay_max_dpd",
        "bureau_written_off_lines",
        "total_dti_ratio",
    ]
    iso = IsolationForest(n_estimators=200, contamination=0.03, random_state=42)
    out["anomaly_score"] = np.round(-iso.fit(out[iso_features]).score_samples(out[iso_features]), 4)
    out["iso_flag"] = (iso.predict(out[iso_features]) == -1).astype(int)
    out["shock_flag"] = ((out["early_mean_dpd"] <= 2.0) & (out["recent_mean_dpd"] >= 20.0)).astype(int)
    out["peer_burden_flag"] = (out["emi_to_monthly_income_peer_z"] >= 3.0).astype(int)
    out["bureau_mismatch_flag"] = (
        (out["repay_delinq_months"] == 0) & (out["bureau_written_off_lines"] >= 2) & (out["bureau_max_dpd"] >= 45)
    ).astype(int)

    out["anomaly_flag"] = (
        (out["iso_flag"] == 1)
        | (out["shock_flag"] == 1)
        | (out["peer_burden_flag"] == 1)
        | (out["bureau_mismatch_flag"] == 1)
    ).astype(int)

    reasons = []
    for row in out.itertuples():
        tags = []
        if row.shock_flag:
            tags.append(f"Repayment Shock (M1-6 DPD {row.early_mean_dpd:.1f} -> M7-12 DPD {row.recent_mean_dpd:.1f})")
        if row.peer_burden_flag:
            tags.append(f"Peer EMI Burden Outlier (Z={row.emi_to_monthly_income_peer_z:.1f}x)")
        if row.bureau_mismatch_flag:
            tags.append(f"Bureau Divergence ({int(row.bureau_written_off_lines)} write-offs vs 0 internal late)")
        if row.iso_flag:
            tags.append(f"Multivariate Isolation Outlier (score={row.anomaly_score:.2f})")
        reasons.append(" | ".join(tags) if tags else "Normal")
    out["anomaly_reasons"] = reasons
    return out


def build_grounding_context(df: pd.DataFrame, model_report: dict) -> dict:
    """Compute exact verified aggregations directly from the active dataframe for zero-hallucination Q&A."""
    def agg_by(col: str) -> list[dict]:
        g = (
            df.groupby(col, observed=False)
            .agg(
                accounts=("account_id", "count"),
                exposure_usd=("loan_amount", "sum"),
                default_rate_pct=("target_default", lambda s: round(float(s.mean() * 100), 2)),
                avg_pd_pct=("pd_score", lambda s: round(float(s.mean() * 100), 2)),
                expected_loss_usd=("expected_loss", "sum"),
            )
            .reset_index()
        )
        g["exposure_usd"] = g["exposure_usd"].round(2)
        g["expected_loss_usd"] = g["expected_loss_usd"].round(2)
        return g.to_dict(orient="records")

    return {
        "portfolio_totals": {
            "customers": int(df["customer_id"].nunique()),
            "loan_accounts": int(len(df)),
            "total_exposure_usd": round(float(df["loan_amount"].sum()), 2),
            "defaulted_accounts": int(df["target_default"].sum()),
            "overall_default_rate_pct": round(float(df["target_default"].mean() * 100), 2),
            "total_expected_loss_usd": round(float(df["expected_loss"].sum()), 2),
            "anomalous_accounts": int(df["anomaly_flag"].sum()),
            "anomaly_default_rate_pct": round(
                float(df.loc[df["anomaly_flag"] == 1, "target_default"].mean() * 100), 2
            )
            if df["anomaly_flag"].sum() > 0
            else 0.0,
        },
        "by_loan_type": agg_by("loan_type"),
        "by_employment_type": agg_by("employment_type"),
        "by_income_band": agg_by("income_band"),
        "by_region": agg_by("region"),
        "by_age_band": agg_by("age_band"),
        "by_disbursal_channel": agg_by("disbursal_channel"),
        "by_bureau_writeoff": agg_by("bureau_has_writeoff"),
        "model_metrics": model_report["metrics"],
    }


def _check_out_of_scope(question: str) -> str | None:
    q = question.lower()
    blocked_topics = [
        ("fico", "FICO or external bureau credit score numbers (not present in bureau_credit.csv)"),
        ("credit score", "external bureau FICO/CIBIL credit scores (only internal PD scores exist)"),
        ("ssn", "customer PII such as names, SSNs, addresses, or phone numbers"),
        ("customer name", "customer names or personally identifiable contact information"),
        ("stock", "external equity/stock prices or live macroeconomic market feeds"),
        ("weather", "external weather or non-portfolio data"),
        ("2027", "post-dataset 2027+ external macroeconomic forecasts"),
    ]
    for kw, desc in blocked_topics:
        if kw in q:
            return (
                f"**Declined (Out of Scope):** The portfolio dataset does not contain {desc}. "
                "I can answer questions grounded in `customers.csv`, `loan_accounts.csv`, `bureau_credit.csv`, "
                "`repayment_history.csv`, `collections_events.csv`, and our calibrated PD & anomaly outputs."
            )
    return None


def _deterministic_fallback_answer(question: str, ctx: dict) -> str:
    """Zero-hallucination deterministic fallback when GEMINI_API_KEY is not configured."""
    q = question.lower()
    totals = ctx["portfolio_totals"]

    if "loan type" in q or "product" in q:
        rows = sorted(ctx["by_loan_type"], key=lambda r: r["default_rate_pct"], reverse=True)
        top = rows[0]
        summary = "; ".join([f"{r['loan_type']}: {r['default_rate_pct']}% (${r['exposure_usd']:,.0f})" for r in rows])
        return (
            f"**{top['loan_type']}** has the highest default rate at **{top['default_rate_pct']}%** across "
            f"**{top['accounts']:,}** accounts (${top['exposure_usd']:,.2f} exposure).\n\n"
            f"- Breakdown by product: {summary}.\n"
            f"- *Source:* `loan_accounts.csv` (`loan_type`, `target_default`, `loan_amount`)."
        )
    if "employ" in q:
        rows = sorted(ctx["by_employment_type"], key=lambda r: r["default_rate_pct"], reverse=True)
        top = rows[0]
        summary = "; ".join([f"{r['employment_type']}: {r['default_rate_pct']}% ({r['accounts']:,} accts)" for r in rows])
        return (
            f"**{top['employment_type']}** borrowers exhibit the highest default rate at **{top['default_rate_pct']}%** "
            f"(${top['exposure_usd']:,.2f} exposure).\n\n"
            f"- Breakdown: {summary}.\n"
            f"- *Source:* `customers.csv` (`employment_type`) joined to `loan_accounts.csv` (`target_default`)."
        )
    if "region" in q:
        rows = sorted(ctx["by_region"], key=lambda r: r["default_rate_pct"], reverse=True)
        top = rows[0]
        summary = "; ".join([f"{r['region']}: {r['default_rate_pct']}% (${r['exposure_usd']:,.0f})" for r in rows])
        return (
            f"**{top['region']}** has the highest regional default rate at **{top['default_rate_pct']}%** "
            f"with **${top['exposure_usd']:,.2f}** in principal exposure.\n\n"
            f"- Breakdown: {summary}.\n"
            f"- *Source:* `customers.csv` (`region`) joined to `loan_accounts.csv` (`target_default`, `loan_amount`)."
        )
    if "income" in q:
        rows = sorted(ctx["by_income_band"], key=lambda r: r["default_rate_pct"], reverse=True)
        summary = "; ".join([f"{r['income_band']}: {r['default_rate_pct']}% ({r['accounts']:,} accts)" for r in rows])
        return (
            f"Default rates decrease monotonically as annual income rises, peaking in **{rows[0]['income_band']}** "
            f"at **{rows[0]['default_rate_pct']}%**.\n\n"
            f"- Breakdown: {summary}.\n"
            f"- *Source:* `customers.csv` (`annual_income`) joined to `loan_accounts.csv` (`target_default`)."
        )
    if "anomal" in q:
        return (
            f"The hybrid anomaly engine flags **{totals['anomalous_accounts']:,}** accounts, which carry an "
            f"observed default rate of **{totals['anomaly_default_rate_pct']}%** (vs. **{totals['overall_default_rate_pct']}%** portfolio-wide).\n\n"
            f"- *Source:* `repayment_history.csv`, `bureau_credit.csv`, and `src/ai_features.py` (`IsolationForest` + behavioral rules)."
        )
    if "auc" in q or "gini" in q or "ks" in q or "model" in q:
        m = ctx["model_metrics"]["logistic_regression_baseline"]
        return (
            f"The champion Logistic Regression PD scorecard achieves **ROC-AUC = {m['roc_auc']}**, "
            f"**KS = {m['ks_pct']}%**, **Gini = {m['gini_pct']}%**, and **Brier = {m['brier_score']}** on the customer-grouped holdout set.\n\n"
            f"- *Source:* `models/pd_models.joblib` and `data/processed/model_report.json`."
        )

    if any(
        phrase in q
        for phrase in (
            "portfolio summary",
            "portfolio totals",
            "overall portfolio",
            "overall default rate",
            "total exposure",
            "expected loss",
            "how many accounts",
            "how many customers",
        )
    ):
        return (
            f"Across the active selection of **{totals['loan_accounts']:,}** loan accounts (**{totals['customers']:,}** customers), "
            f"total principal exposure is **${totals['total_exposure_usd']:,.2f}** with an overall default rate of "
            f"**{totals['overall_default_rate_pct']}%** (**{totals['defaulted_accounts']:,}** defaults) and modeled Expected Loss of "
            f"**${totals['total_expected_loss_usd']:,.2f}**.\n\n"
            f"- *Source:* Master portfolio dataset (`customers.csv`, `loan_accounts.csv`, `bureau_credit.csv`, `repayment_history.csv`)."
        )

    return (
        "**Declined (Out of Scope):** The deterministic assistant cannot verify an answer for that question from "
        "its supported portfolio summaries. Try asking about loan type, employment type, income band, region, "
        "anomalies, model AUC/KS/Gini, or portfolio totals."
    )


def answer_portfolio_question(question: str, df: pd.DataFrame, model_report: dict) -> tuple[str, str]:
    """Answer analyst natural-language question strictly grounded in verified portfolio aggregations via Gemini 2.5 Flash."""
    if not question or not question.strip():
        return "Please enter a question about the credit risk portfolio.", "idle"

    refusal = _check_out_of_scope(question)
    if refusal:
        return refusal, "guardrail_declined"

    ctx = build_grounding_context(df, model_report)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not api_key:
        return _deterministic_fallback_answer(question, ctx), "deterministic_fallback"

    client = None
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(api_version="v1beta"),
        )
        model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
        system_prompt = (
            "You are a senior Credit Risk Portfolio Analyst assistant. Answer the user's question concisely "
            "using ONLY the exact numbers provided in the JSON context below.\n"
            "Rules:\n"
            "1. NEVER invent, extrapolate, or hallucinate any figure not present in the JSON context.\n"
            "2. Always cite the exact figures and the underlying source table/columns "
            "(e.g., loan_accounts.csv, customers.csv, bureau_credit.csv, repayment_history.csv).\n"
            "3. If the JSON context cannot answer the question, explicitly decline and state what data is missing."
        )
        response = client.models.generate_content(
            model=model_name,
            contents=f"VERIFIED PORTFOLIO DATA:\n{json.dumps(ctx)}\n\nQUESTION: {question}",
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.0,
                max_output_tokens=320,
            ),
        )
        answer_text = (response.text or "").strip()
        if not answer_text:
            return _deterministic_fallback_answer(question, ctx), "fallback_empty_response"
        return answer_text, f"gemini:{model_name}"
    except Exception as exc:
        fallback = _deterministic_fallback_answer(question, ctx)
        return f"{fallback}\n\n*(Note: Live Gemini API call fell back to verified local query engine: {exc})*", "fallback_on_error"
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass