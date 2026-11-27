from pathlib import Path
from src.ai_features import detect_anomalies
from src.analytics import generate_portfolio_insights
from src.ingestion import build_clean_dataset
from src.modeling import train_and_score_models


def run_full_pipeline(base_dir: Path | None = None) -> None:
    root = base_dir or Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    models_dir = root / "models"

    print("[1/4] Ingesting & cleaning 5 raw bank tables...")
    df_clean = build_clean_dataset(raw_dir, processed_dir)

    print("[2/4] Generating portfolio profiling & cross-dimensional insights...")
    generate_portfolio_insights(df_clean, processed_dir)

    print("[3/4] Training PD models (Logistic Regression + Gradient Boosting) & scoring accounts...")
    df_scored = train_and_score_models(df_clean, models_dir, processed_dir)

    print("[4/4] Running hybrid anomaly detection & saving final scored dataset...")
    df_final = detect_anomalies(df_scored)
    df_final.to_parquet(processed_dir / "scored_portfolio.parquet", index=False)
    print(f"Pipeline complete! Scored {len(df_final):,} accounts -> {processed_dir / 'scored_portfolio.parquet'}")


if __name__ == "__main__":
    run_full_pipeline()