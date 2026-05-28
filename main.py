# =============================================================================
# main.py — Single entry point for the full ML pipeline.
#
# Usage:
#   python main.py           # full run (generate → train → evaluate → predict)
#   python main.py --predict # inference only (requires saved models)
# =============================================================================

from config import MODELS_TO_RUN
from src.predictor import Predictor
from src.evaluator import (evaluate_model,
                           compare_models,
                           plot_feature_importance)
from src.trainer import Trainer
from src.preprocessor import Preprocessor
from src.data_loader import generate_dataset, load_raw
import argparse
import sys
import os

# ── Make src imports work from project root ───────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# =============================================================================
# Pipeline Stages
# =============================================================================

def run_pipeline():
    """Execute the full end-to-end ML pipeline."""

    print("\n" + "=" * 58)
    print("  ⚽  SPORTS MATCH OUTCOME PREDICTOR")
    print("  Premier League — End-to-End ML Pipeline")
    print("=" * 58)

    # ── Stage 1: Data ──────────────────────────────────────────────────────
    print("\n[1/5] DATA LOADING")
    df = load_raw()
    print(f"      Seasons    : {df['season'].nunique()}")
    print(f"      Teams      : {df['home_team'].nunique()}")
    print(f"      Matches    : {len(df):,}")
    print(f"      Result dist:\n"
          f"{df['result'].value_counts(normalize=True).round(3).to_string()}")

    # ── Stage 2: Preprocessing ─────────────────────────────────────────────
    print("\n[2/5] PREPROCESSING & FEATURE ENGINEERING")
    preprocessor = Preprocessor()
    (X_train, X_val, X_test,
     y_train, y_val, y_test,
     feature_names) = preprocessor.fit_transform(df)

    # ── Stage 3: Training ──────────────────────────────────────────────────
    print("\n[3/5] MODEL TRAINING & HYPERPARAMETER TUNING")
    trainer = Trainer()
    train_summary = trainer.train_all(
        X_train, y_train, X_val, y_val)

    # ── Stage 4: Evaluation ────────────────────────────────────────────────
    print("\n[4/5] EVALUATION ON HELD-OUT TEST SET")
    test_results = {}

    for name in MODELS_TO_RUN:
        model = trainer.trained_models[name]
        result = evaluate_model(
            model, X_test, y_test,
            encoder=preprocessor.encoder,
            name=name)
        test_results[name] = result
        plot_feature_importance(model, name)

    # Comparison table + bar chart
    df_cmp = compare_models(test_results, train_summary)

    # ── Stage 5: Demo Inference ────────────────────────────────────────────
    print("\n[5/5] DEMO PREDICTION")
    demo_prediction()

    # ── Summary ───────────────────────────────────────────────────────────
    best_name = trainer.best_model_name
    best_acc = test_results[best_name]["accuracy"]
    print("\n" + "=" * 58)
    print("  ✅  PIPELINE COMPLETE")
    print("=" * 58)
    print(f"  Best model : "
          f"{best_name.replace('_', ' ').title()}")
    print(f"  Test acc   : {best_acc:.4f}")
    print(f"  Reports    : reports/figures/")
    print(f"  Models     : models/")
    print("=" * 58 + "\n")


def demo_prediction():
    """
    Show how to use the Predictor for a single match.
    Simulates: Man City (home, strong form) vs Burnley (away, poor form).
    """
    predictor = Predictor()

    match_features = {
        # Home team (Man City — strong)
        "home_form": 2.8,
        "home_goals_scored_avg": 2.6,
        "home_goals_conceded_avg": 0.7,
        "home_shots_avg": 18.4,
        "home_shots_on_target_avg": 7.2,
        "home_possession_avg": 63.5,
        # Away team (Burnley — poor)
        "away_form": 0.8,
        "away_goals_scored_avg": 0.9,
        "away_goals_conceded_avg": 2.1,
        "away_shots_avg": 8.3,
        "away_shots_on_target_avg": 2.7,
        "away_possession_avg": 36.5,
        # Match context
        "matchweek": 22,
        "is_derby": 0,
    }

    result = predictor.predict_match(match_features)

    print(f"\n  Demo: Man City (H) vs Burnley (A)  — MW22")
    print(f"  ─────────────────────────────────────────")
    print(f"  Prediction  : {result['prediction']}")
    print(f"  Confidence  : {result['confidence']:.1%}")
    print(f"  Probabilities:")
    for outcome, prob in result["probabilities"].items():
        bar = "█" * int(prob * 30)
        print(f"    {outcome:<12}: {prob:.3f}  {bar}")


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Sports Match Outcome Predictor")
    parser.add_argument(
        "--predict", action="store_true",
        help="Run inference only (requires pre-trained models)")
    args = parser.parse_args()

    if args.predict:
        demo_prediction()
    else:
        run_pipeline()


if __name__ == "__main__":
    main()
# next time i will add the data about the teams and the players and the coaches and the stadiums and the fans and the sponsors and the media and the history and the culture and the rivalries and the controversies and the scandals and the legends and the records and the trophies and the awards and the statistics and the analytics and the predictions and the betting odds and the fantasy football and the video games and the merchandise and the social media and the memes and the jokes and the gifs and the stickers and the emojis and the fan art and the fan fiction and the fan theories and the fan clubs and the fan events and the fan merchandise and the fan experiences
