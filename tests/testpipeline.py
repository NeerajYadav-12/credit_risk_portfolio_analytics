from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from src.ai_features import _deterministic_fallback_answer, answer_portfolio_question, detect_anomalies
from src.ingestion import build_clean_dataset
from src.modeling import train_and_score_models


def test_end_to_end_pipeline(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "raw"
    proc_dir = tmp_path / "processed"
    mod_dir = tmp_path / "models"

    df_clean = build_clean_dataset(raw_dir, proc_dir)
    assert len(df_clean) == 14685
    assert df_clean.isnull().sum().sum() == 0
    assert set(df_clean["gender"].unique()) == {"Male", "Female"}

    df_scored = train_and_score_models(df_clean, mod_dir, proc_dir)
    assert "pd_score" in df_scored.columns
    assert df_scored["pd_score"].between(0, 1).all()

    df_final = detect_anomalies(df_scored)
    assert df_final["anomaly_flag"].sum() > 0

    # Verify guardrail declines out-of-scope FICO question
    refusal, status = answer_portfolio_question("What is the average FICO credit score?", df_final, {"metrics": {}})
    assert status == "guardrail_declined"
    assert "Declined" in refusal


def test_deterministic_fallback_declines_unsupported_questions():
    context = {
        "portfolio_totals": {
            "customers": 1,
            "loan_accounts": 1,
            "total_exposure_usd": 1000.0,
            "defaulted_accounts": 0,
            "overall_default_rate_pct": 0.0,
            "total_expected_loss_usd": 10.0,
            "anomalous_accounts": 0,
            "anomaly_default_rate_pct": 0.0,
        },
        "by_loan_type": [],
        "by_employment_type": [],
        "by_region": [],
        "by_income_band": [],
        "model_metrics": {"logistic_regression_baseline": {}},
    }

    answer = _deterministic_fallback_answer("What will interest rates be next year?", context)

    assert answer.startswith("**Declined (Out of Scope):**")


def test_live_gemini_client_uses_v1beta(monkeypatch):
    from google import genai

    client_options = {}

    class FakeModels:
        def generate_content(self, **kwargs):
            return SimpleNamespace(text="Verified test answer")

    class FakeClient:
        def __init__(self, **kwargs):
            client_options.update(kwargs)
            self.models = FakeModels()

        def close(self):
            pass

    monkeypatch.setattr(genai, "Client", FakeClient)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    df = pd.DataFrame(
        [
            {
                "account_id": "A1",
                "customer_id": "C1",
                "loan_amount": 1000.0,
                "target_default": 0,
                "pd_score": 0.05,
                "expected_loss": 10.0,
                "anomaly_flag": 0,
                "loan_type": "Auto Loan",
                "employment_type": "Salaried",
                "income_band": "$50k-$75k",
                "region": "North",
                "age_band": "30-39",
                "disbursal_channel": "Online",
                "bureau_has_writeoff": 0,
            }
        ]
    )

    answer, mode = answer_portfolio_question(
        "Which loan type has the highest default rate?",
        df,
        {"metrics": {"logistic_regression_baseline": {}}},
    )

    assert mode == "gemini:gemini-2.5-flash"
    assert answer == "Verified test answer"
    assert client_options["http_options"].api_version == "v1beta"