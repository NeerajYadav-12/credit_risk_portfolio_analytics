# Credit Risk Portfolio Analytics

Interactive credit-risk monitoring dashboard built for the take-home assessment. It profiles the portfolio, scores accounts with a probability-of-default model, explains account-level drivers, and includes a grounded Q&A assistant and an analyst-reviewable anomaly queue.

All provided data is synthetic. The app is an assessment prototype, not a credit-decisioning system.

## Run locally

Python **3.12** was used for development. From the repository root, run:

```powershell
python -m pip install -r requirements.txt
python -m src.pipeline
streamlit run app/app.py
```

The pipeline reads the five CSVs in `data/raw/`, writes the cleaned/scored artifacts to `data/processed/`, and saves fitted models under `models/`. The dashboard also runs the pipeline automatically if its required processed artifacts are missing.

## Data preparation decisions

The analysis grain is one row per loan account. `customers.csv` and `loan_accounts.csv` are joined on `customer_id`; bureau lines are first aggregated to `customer_id`, while repayment months and collections events are first aggregated to `account_id`. These aggregates are left-joined to the loan table, preserving loan accounts without bureau or collection records. Collections features are reporting-only and are excluded from PD model inputs.

`src/ingestion.py` records the row counts and applied decisions in the generated `data_quality_audit.json`. In summary, shorthand gender values are standardized; missingness indicators are retained for customer tenure/dependent fields and interest rates; implausible employment/residence durations are capped; customer fields are imputed using employment, marital-status, or housing-type group medians (unemployed tenure uses zero); missing interest rates use loan-type/collateral-group medians; missing bureau DPD is flagged and set to zero while written-off status remains explicit; absent bureau/collection aggregates are set to zero. Repayment features aggregate payment ratios, shortfalls, delinquency counts, DPD trends, and early-versus-recent behavior before joining. The audit output also records final row/column counts and any remaining nulls.

## LLM key and hosted deployment

The Q&A feature uses Gemini 2.5 Flash when `GEMINI_API_KEY` is configured. For local use, add the key to a root `.env` file (see `.env.example`). For Streamlit Community Cloud, add `GEMINI_API_KEY` and optionally `GEMINI_MODEL` in the app's **Settings → Secrets**; never commit either key file. Without a key, the app uses a deterministic, data-grounded fallback and declines unsupported questions.

To deploy, push this repository to GitHub and create a Streamlit Community Cloud app pointing to `app/app.py`; select Python 3.12 in the app's advanced settings. Add the Gemini key through the Cloud secrets UI if live LLM responses are required.

## Where to find the assessment work

| Assessment item | Location |
|---|---|
| Ingestion, data-quality decisions, and join logic | `src/ingestion.py`; audit output: `data/processed/data_quality_audit.json` |
| Portfolio analytics and executive insights | `src/analytics.py`; surfaced in dashboard tab 1 |
| Default model, evaluation, and permutation importance | `src/modeling.py`; dashboard tab 5 |
| Dashboard, account drill-down, filters, and visualizations | `app/app.py` |
| Grounded Q&A and deterministic fallback | `src/ai_features.py`; dashboard tab 3 |
| Anomaly detection and analyst review queue | `src/ai_features.py`; dashboard tab 4 |
| Tests | `tests/testpipeline.py` |
| One-page architecture and solution overview | `docs/architecture.pdf`; `docs/solution_overview.pdf` |

Model metrics are calculated on a customer-grouped holdout set. The app displays the selected portfolio slice; it does not make or approve lending decisions.