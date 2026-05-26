# =============================================================================
# src/predictor.py
# Production inference interface.
# Given home team + away team stats, returns predicted result + probabilities.
# =============================================================================

import os
import numpy as np
import pandas as pd
import joblib

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODELS_DIR, CLASS_NAMES, ALL_FEATURES


class Predictor:
    """
    Single-match and batch inference using a saved model.

    Usage:
        predictor = Predictor()
        result    = predictor.predict_match({...})
        print(result)
    """

    def __init__(self, model_name: str = "best_model"):
        model_path   = os.path.join(MODELS_DIR, f"{model_name}.pkl")
        scaler_path  = os.path.join(MODELS_DIR, "scaler.pkl")
        encoder_path = os.path.join(MODELS_DIR, "label_encoder.pkl")

        for path in [model_path, scaler_path, encoder_path]:
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Required artifact not found: {path}\n"
                    "Run  python main.py  first.")

        self.model   = joblib.load(model_path)
        self.scaler  = joblib.load(scaler_path)
        self.encoder = joblib.load(encoder_path)

    # ── Public API ────────────────────────────────────────────────────────────

    def predict_match(self, features: dict) -> dict:
        """
        Predict the outcome of a single match.

        Args:
            features: Dict with keys matching ALL_FEATURES.
                      Example:
                        {
                          "home_form"                : 2.0,
                          "home_goals_scored_avg"    : 1.8,
                          "home_goals_conceded_avg"  : 0.9,
                          "home_shots_avg"           : 14.2,
                          "home_shots_on_target_avg" : 5.1,
                          "home_possession_avg"      : 56.0,
                          "away_form"                : 1.4,
                          "away_goals_scored_avg"    : 1.2,
                          "away_goals_conceded_avg"  : 1.3,
                          "away_shots_avg"           : 10.5,
                          "away_shots_on_target_avg" : 3.8,
                          "away_possession_avg"      : 44.0,
                          "matchweek"                : 15,
                          "is_derby"                 : 0,
                        }

        Returns:
            Dict with:
              "prediction"   : str  — "Home Win" / "Draw" / "Away Win"
              "probabilities": dict — {outcome: probability}
              "confidence"   : float
        """
        X     = self._to_array(features)
        X_sc  = self.scaler.transform(X)
        pred  = self.model.predict(X_sc)[0]
        probs = self.model.predict_proba(X_sc)[0]

        label_str = self.encoder.inverse_transform([pred])[0]
        classes   = self.encoder.classes_

        return {
            "prediction"   : CLASS_NAMES[label_str],
            "probabilities": {
                CLASS_NAMES[cls]: round(float(p), 4)
                for cls, p in zip(classes, probs)
            },
            "confidence"   : round(float(probs.max()), 4),
        }

    def predict_batch(self,
                      df: pd.DataFrame) -> pd.DataFrame:
        """
        Predict outcomes for a batch of matches.

        Args:
            df: DataFrame with ALL_FEATURES columns.

        Returns:
            Original DataFrame with appended prediction columns.
        """
        X_sc   = self.scaler.transform(df[ALL_FEATURES].values)
        preds  = self.model.predict(X_sc)
        probs  = self.model.predict_proba(X_sc)
        labels = self.encoder.inverse_transform(preds)

        df = df.copy()
        df["predicted_result"]     = labels
        df["predicted_outcome"]    = [CLASS_NAMES[l] for l in labels]
        df["confidence"]           = probs.max(axis=1).round(4)
        df["prob_home_win"]        = probs[:, list(
            self.encoder.classes_).index("H")].round(4)
        df["prob_draw"]            = probs[:, list(
            self.encoder.classes_).index("D")].round(4)
        df["prob_away_win"]        = probs[:, list(
            self.encoder.classes_).index("A")].round(4)
        return df

    # ── Internal ──────────────────────────────────────────────────────────────

    def _to_array(self, features: dict) -> np.ndarray:
        """Validate and order features into a (1, n_features) array."""
        missing = [f for f in ALL_FEATURES if f not in features]
        if missing:
            raise ValueError(
                f"Missing features: {missing}\n"
                f"Required: {ALL_FEATURES}")
        return np.array([[features[f] for f in ALL_FEATURES]])
