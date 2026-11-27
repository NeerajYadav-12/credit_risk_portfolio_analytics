import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")
for secret_key in ("GEMINI_API_KEY", "GEMINI_MODEL"):
    if secret_key in st.secrets and not os.getenv(secret_key):
        os.environ[secret_key] = str(st.secrets[secret_key])

from src.ai_features import ANOMALY_GOVERNANCE, QA_GOVERNANCE, answer_portfolio_question
from src.pipeline import run_full_pipeline

st.set_page_config(page_title="Credit Risk Portfolio Intelligence", page_icon="🏦", layout="wide")
st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background: #f4f7fb;
    }
    [data-testid="stHeader"] {
        background: rgba(244, 247, 251, 0.85);
    }
    [data-testid="stSidebar"] {
        background: #eef2f8;
        border-right: 1px solid #dfe6f0;
    }
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2rem;
    }
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e1e8f0;
        border-radius: 0.8rem;
        padding: 1rem 1.1rem;
        box-shadow: 0 2px 8px rgba(29, 48, 77, 0.05);
    }
    [data-testid="stMetricLabel"] {
        color: #53647b;
        font-size: 0.9rem;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.6rem;
    }
    h1, h2, h3 {
        color: #17324d;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PROCESSED_DIR = ROOT / "data" / "processed"
RAW_DIR = ROOT / "data" / "raw"
DECISIONS_PATH = PROCESSED_DIR / "anomaly_decisions.json"


@st.cache_data(show_spinner="Loading portfolio intelligence data...")
def load_artifacts():
    required_artifacts = [
        "scored_portfolio.parquet",
        "portfolio_insights.json",
        "model_report.json",
        "data_quality_audit.json",
    ]
    if any(not (PROCESSED_DIR / artifact).exists() for artifact in required_artifacts):
        run_full_pipeline(ROOT)
    df = pd.read_parquet(PROCESSED_DIR / "scored_portfolio.parquet")
    with open(PROCESSED_DIR / "portfolio_insights.json") as f:
        insights = json.load(f)
    with open(PROCESSED_DIR / "model_report.json") as f:
        model_report = json.load(f)
    with open(PROCESSED_DIR / "data_quality_audit.json") as f:
        dq_audit = json.load(f)
    repay = pd.read_csv(RAW_DIR / "repayment_history.csv")
    bureau = pd.read_csv(RAW_DIR / "bureau_credit.csv")
    coll = pd.read_csv(RAW_DIR / "collections_events.csv")
    return df, insights, model_report, dq_audit, repay, bureau, coll


df_all, insights, model_report, dq_audit, repay_raw, bureau_raw, coll_raw = load_artifacts()

if "anomaly_decisions" not in st.session_state:
    if DECISIONS_PATH.exists():
        with open(DECISIONS_PATH) as f:
            st.session_state["anomaly_decisions"] = json.load(f)
    else:
        st.session_state["anomaly_decisions"] = {}

# --- SIDEBAR FILTERS ---
st.sidebar.title("Portfolio Filters")
sel_regions = st.sidebar.multiselect("Region", sorted(df_all["region"].unique()), default=sorted(df_all["region"].unique()))
sel_loans = st.sidebar.multiselect("Loan Type", sorted(df_all["loan_type"].unique()), default=sorted(df_all["loan_type"].unique()))
sel_emp = st.sidebar.multiselect("Employment Type", sorted(df_all["employment_type"].unique()), default=sorted(df_all["employment_type"].unique()))
sel_tiers = st.sidebar.multiselect("Predicted Risk Tier", sorted(df_all["risk_tier"].unique()), default=sorted(df_all["risk_tier"].unique()))

df = df_all[
    df_all["region"].isin(sel_regions)
    & df_all["loan_type"].isin(sel_loans)
    & df_all["employment_type"].isin(sel_emp)
    & df_all["risk_tier"].isin(sel_tiers)
].copy()

st.sidebar.markdown("---")
llm_configured = bool(os.getenv("GEMINI_API_KEY", "").strip())
st.sidebar.info(
    f"**LLM Engine:** {'Live Gemini API' if llm_configured else 'Verified Deterministic Fallback (No API Key Set)'}"
)

# --- HEADER & KPI RIBBON ---
st.title("Credit Risk Portfolio Intelligence")
st.caption("Portfolio monitoring | PD scorecard | Grounded AI Q&A | Behavioral early warning")

if df.empty:
    st.warning("No accounts match the selected filters.")
    st.info("Choose at least one value in each sidebar filter to view the portfolio.")
    st.stop()

k1, k2, k3 = st.columns(3)
k1.metric("Accounts", f"{len(df):,}")
k1.caption(f"{df['customer_id'].nunique():,} customers in view")
k2.metric("Exposure", f"${df['loan_amount'].sum() / 1e6:,.1f}M", help="Total principal exposure in USD.")
k3.metric("Default Rate", f"{df['target_default'].mean() * 100:.2f}%")
k3.caption(f"{int(df['target_default'].sum()):,} observed defaults")

k4, k5 = st.columns(2)
k4.metric("Expected Loss", f"${df['expected_loss'].sum() / 1e6:,.1f}M")
k4.caption(f"Average PD: {df['pd_score'].mean() * 100:.2f}%")
k5.metric("Flagged Anomalies", f"{int(df['anomaly_flag'].sum()):,}")
k5.caption(f"{df['anomaly_flag'].mean() * 100:.2f}% of current slice")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Overview",
        "Account Detail",
        "Ask the Portfolio",
        "Anomaly Review",
        "Model & Data",
    ]
)

# === TAB 1: PORTFOLIO OVERVIEW ===
with tab1:
    c1, c2 = st.columns(2)
    with c1:
        prod_df = (
            df.groupby("loan_type", as_index=False)
            .agg(Exposure=("loan_amount", "sum"), Default_Rate=("target_default", lambda s: s.mean() * 100), Accounts=("account_id", "count"))
        )
        fig_prod = px.bar(
            prod_df,
            x="loan_type",
            y="Exposure",
            color="Default_Rate",
            hover_data={"Exposure": ":$,.0f", "Default_Rate": ":.2f", "Accounts": ":,"},
            text_auto=".2s",
            color_continuous_scale="RdYlGn_r",
            title="Exposure ($ USD) & Default Rate (%) by Loan Product",
        )
        fig_prod.update_layout(
            template="plotly_white",
            coloraxis_colorbar_title="Default<br>rate (%)",
            yaxis_title="Principal exposure",
            xaxis_title=None,
            margin=dict(t=65, r=20, b=20, l=20),
        )
        fig_prod.update_yaxes(tickprefix="$", tickformat="~s", gridcolor="#edf1f6")
        st.plotly_chart(fig_prod, use_container_width=True)

    with c2:
        emp_df = (
            df.groupby("employment_type", as_index=False)
            .agg(Default_Rate=("target_default", lambda s: s.mean() * 100), Avg_PD=("pd_score", lambda s: s.mean() * 100))
        )
        fig_emp = px.bar(
            emp_df.melt(id_vars="employment_type", var_name="Metric", value_name="Pct"),
            x="employment_type",
            y="Pct",
            color="Metric",
            barmode="group",
            title="Realized Default Rate vs. Predicted PD by Employment Type",
        )
        fig_emp.update_layout(
            template="plotly_white",
            yaxis_title="Rate",
            xaxis_title=None,
            legend_title=None,
            margin=dict(t=65, r=20, b=20, l=20),
        )
        fig_emp.update_yaxes(ticksuffix="%", gridcolor="#edf1f6")
        st.plotly_chart(fig_emp, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        ct = pd.crosstab(df["employment_type"], df["loan_type"], values=df["target_default"] * 100, aggfunc="mean").round(1)
        fig_hm = px.imshow(
            ct,
            text_auto=True,
            color_continuous_scale="Reds",
            title="Cross-Dimensional Default Rate (%): Employment Type x Loan Type",
            aspect="auto",
        )
        fig_hm.update_layout(
            template="plotly_white",
            coloraxis_colorbar_title="Default<br>rate (%)",
            xaxis_title=None,
            yaxis_title=None,
            margin=dict(t=65, r=20, b=20, l=20),
        )
        st.plotly_chart(fig_hm, use_container_width=True)

    with c4:
        repay_sub = repay_raw[repay_raw["account_id"].isin(df["account_id"])].merge(
            df[["account_id", "target_default"]], on="account_id"
        )
        repay_sub["Cohort"] = repay_sub["target_default"].map({0: "Performing", 1: "Defaulted"})
        trend = repay_sub.groupby(["payment_month", "Cohort"], as_index=False)["days_past_due"].mean()
        fig_tr = px.line(
            trend,
            x="payment_month",
            y="days_past_due",
            color="Cohort",
            markers=True,
            title="12-Month Average Days Past Due (DPD) Trajectory by Outcome",
        )
        fig_tr.update_layout(
            template="plotly_white",
            yaxis_title="Average days past due",
            xaxis_title=None,
            legend_title=None,
            margin=dict(t=65, r=20, b=20, l=20),
        )
        fig_tr.update_yaxes(gridcolor="#edf1f6")
        st.plotly_chart(fig_tr, use_container_width=True)

    st.subheader("Executive Portfolio Insights & Actionable 'So What'")
    for item in insights["insights"]:
        with st.expander(item["title"], expanded=True):
            st.markdown(f"**Finding:** {item['finding']}")
            st.markdown(f"**So What (Policy Action):** {item['so_what']}")

# === TAB 2: ACCOUNT DRILL-DOWN ===
with tab2:
    st.subheader("Individual Account Credit Risk Assessment & Explainability")
    sort_high_risk = df.sort_values("pd_score", ascending=False)
    account_labels = {
        row.account_id: (
            f"{row.account_id} | {row.loan_type} | PD: {row.pd_score*100:.1f}% | "
            f"Status: {'DEFAULT' if row.target_default == 1 else 'Performing'}"
        )
        for row in df_all[["account_id", "loan_type", "pd_score", "target_default"]].itertuples(index=False)
    }
    sel_acct = st.selectbox(
        "Select Loan Account (sorted by Predicted PD descending):",
        options=sort_high_risk["account_id"].tolist(),
        format_func=account_labels.__getitem__,
    )
    acc_row = df_all[df_all["account_id"] == sel_acct].iloc[0]

    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Predicted PD", f"{acc_row['pd_score']*100:.2f}%", acc_row["risk_tier"])
    a2.metric("Loan Exposure", f"${acc_row['loan_amount']:,.2f}", f"{acc_row['loan_type']} ({acc_row['interest_rate_pct']:.2f}%)")
    a3.metric("Annual Income / DTI", f"${acc_row['annual_income']:,.0f}", f"Total DTI: {acc_row['total_dti_ratio']*100:.1f}%")
    a4.metric("Expected Loss (EL)", f"${acc_row['expected_loss']:,.2f}", f"Anomaly: {'YES' if acc_row['anomaly_flag']==1 else 'No'}")

    col_left, col_right = st.columns(2)
    with col_left:
        drivers = pd.DataFrame(json.loads(acc_row["top_risk_drivers_json"]))
        drivers["Direction"] = drivers["log_odds_impact"].apply(lambda v: "Increases Risk (+)" if v > 0 else "Mitigates Risk (-)")
        fig_drv = px.bar(
            drivers,
            x="log_odds_impact",
            y="feature",
            color="Direction",
            orientation="h",
            color_discrete_map={"Increases Risk (+)": "#d62728", "Mitigates Risk (-)": "#2ca02c"},
            title="Top Account Risk Drivers (Log-Odds Contribution)",
        )
        st.plotly_chart(fig_drv, use_container_width=True)

    with col_right:
        acc_rep = repay_raw[repay_raw["account_id"] == sel_acct].sort_values("payment_month")
        fig_rep = go.Figure()
        fig_rep.add_trace(go.Bar(x=acc_rep["payment_month"], y=acc_rep["days_past_due"], name="Days Past Due"))
        fig_rep.update_layout(title=f"12-Month Repayment Delinquency History ({sel_acct})", xaxis_title="Month", yaxis_title="DPD")
        st.plotly_chart(fig_rep, use_container_width=True)

    st.markdown("**Customer & Bureau Snapshot**")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Customer ID": acc_row["customer_id"],
                    "Age": acc_row["age"],
                    "Employment": f"{acc_row['employment_type']} ({acc_row['years_employed']:.1f} yrs)",
                    "Region / Tier": f"{acc_row['region']} / {acc_row['city_tier']}",
                    "Bureau Lines (Active / W-Off)": f"{int(acc_row['bureau_total_lines'])} ({int(acc_row['bureau_active_lines'])} / {int(acc_row['bureau_written_off_lines'])})",
                    "Bureau Max DPD": int(acc_row["bureau_max_dpd"]),
                    "Internal Late / Missed Months": f"{int(acc_row['repay_late_months'])} / {int(acc_row['repay_missed_months'])}",
                    "Collections Events": int(acc_row["coll_event_count"]),
                }
            ]
        ),
        use_container_width=True,
    )

# === TAB 3: ASK THE PORTFOLIO (LLM Q&A) ===
with tab3:
    st.subheader("Ask the Portfolio — Grounded Natural-Language Q&A")
    with st.expander("AI Governance & Guardrail Disclosure (Trigger, False Positive, False Negative, Human-in-the-Loop)", expanded=True):
        g1, g2 = st.columns(2)
        g1.markdown(f"**Trigger:** {QA_GOVERNANCE['trigger']}\n\n**False Positive:** {QA_GOVERNANCE['false_positive']}")
        g2.markdown(f"**False Negative:** {QA_GOVERNANCE['false_negative']}\n\n**Human-in-the-Loop Step:** {QA_GOVERNANCE['hitl_step']}")

    sample_qs = [
        "Which loan type has the highest default rate?",
        "How do default rates vary by employment type?",
        "What is the default rate and exposure by region?",
        "How many anomalies were flagged and what is their default rate?",
        "What is the customer's external FICO credit score?",
    ]
    st.caption("Sample prompts (including an out-of-scope guardrail test):")
    btn_cols = st.columns(len(sample_qs))
    selected_prompt = ""
    for i, sq in enumerate(sample_qs):
        if btn_cols[i].button(sq, key=f"sq_{i}"):
            selected_prompt = sq

    user_q = st.text_input("Ask a question grounded in the active portfolio slice:", value=selected_prompt)
    if user_q:
        ans, mode = answer_portfolio_question(user_q, df, model_report)
        st.markdown(f"#### Analyst Response (`{mode}`)")
        st.info(ans)

# === TAB 4: ANOMALY DETECTION & HUMAN-IN-THE-LOOP REVIEW ===
with tab4:
    st.subheader("Behavioral & Peer-Segment Anomaly Detection Queue")
    with st.expander("AI Governance & Guardrail Disclosure (Trigger, False Positive, False Negative, Human-in-the-Loop)", expanded=True):
        a_g1, a_g2 = st.columns(2)
        a_g1.markdown(f"**Trigger:** {ANOMALY_GOVERNANCE['trigger']}\n\n**False Positive:** {ANOMALY_GOVERNANCE['false_positive']}")
        a_g2.markdown(f"**False Negative:** {ANOMALY_GOVERNANCE['false_negative']}\n\n**Human-in-the-Loop Step:** {ANOMALY_GOVERNANCE['hitl_step']}")

    anom_df = df[df["anomaly_flag"] == 1].sort_values("anomaly_score", ascending=False).copy()
    anom_df["analyst_decision"] = anom_df["account_id"].map(st.session_state["anomaly_decisions"]).fillna("Pending Review")

    m1, m2, m3 = st.columns(3)
    m1.metric("Flagged Anomalies in View", f"{len(anom_df):,}")
    m2.metric("Anomaly Default Rate", f"{anom_df['target_default'].mean()*100:.2f}%" if len(anom_df) else "0.00%")
    m3.metric("Reviewed Decisions Logged", f"{sum(v != 'Pending Review' for v in anom_df['analyst_decision']):,}")

    if len(anom_df) > 0:
        r_col1, r_col2, r_col3 = st.columns([2, 2, 1])
        target_anom = r_col1.selectbox("Select Flagged Account to Review:", anom_df["account_id"].tolist())
        decision_choice = r_col2.selectbox("Analyst Disposition:", ["Confirmed Risk", "Dismissed - False Positive", "Pending Review"])
        if r_col3.button("Record Decision"):
            st.session_state["anomaly_decisions"][target_anom] = decision_choice
            try:
                with open(DECISIONS_PATH, "w") as f:
                    json.dump(st.session_state["anomaly_decisions"], f, indent=2)
            except OSError as exc:
                st.error(f"Decision is in this session but could not be saved to disk: {exc}")
            else:
                st.success(f"Saved '{decision_choice}' for {target_anom}.")
                st.rerun()

        display_cols = [
            "account_id", "customer_id", "loan_type", "employment_type", "loan_amount",
            "pd_score", "anomaly_score", "anomaly_reasons", "analyst_decision", "target_default",
        ]
        st.dataframe(anom_df[display_cols].head(100), use_container_width=True)

# === TAB 5: MODEL & DATA GOVERNANCE ===
with tab5:
    st.subheader("Model Validation Metrics (Customer-Grouped 80/20 Holdout) & Data Quality Audit")
    st.json(model_report["metrics"])
    imp_df = pd.DataFrame(model_report["feature_importance"])
    fig_imp = px.bar(
        imp_df.head(12),
        x="lr_auc_drop",
        y="feature",
        orientation="h",
        title="Top 12 Features by Held-Out Test ROC-AUC Permutation Importance",
    )
    st.plotly_chart(fig_imp, use_container_width=True)
    st.subheader("Ingestion & Data Quality Audit Log")
    st.json(dq_audit)