# =============================================================================
# src/preprocessor.py
# Feature engineering pipeline: rolling form, encoding, scaling.
# Uses only past data when computing features (no leakage).
# =============================================================================

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (DATA_PROC, MODELS_DIR, ALL_FEATURES,
                    TARGET_COL, TEST_SIZE, VAL_SIZE,
                    RANDOM_STATE, FORM_WINDOW)


# ── Rolling Form Helpers ──────────────────────────────────────────────────────

def _points(result: str, side: str) -> int:
    """Return points earned for a given side ('home'/'away')."""
    if result == "H":
        return 3 if side == "home" else 0
    if result == "A":
        return 3 if side == "away" else 0
    return 1


def _rolling_stat(series: pd.Series,
                  window: int = FORM_WINDOW) -> pd.Series:
    """Compute rolling mean with min_periods=1 (no NaN at start)."""
    return series.rolling(window=window, min_periods=1).mean()


def build_form_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each match, compute rolling averages of the last N matches
    for both the home team and the away team — using only past data.

    New columns added:
        home_form, home_goals_scored_avg, home_goals_conceded_avg,
        home_shots_avg, home_shots_on_target_avg, home_possession_avg,
        away_form, away_goals_scored_avg, away_goals_conceded_avg,
        away_shots_avg, away_shots_on_target_avg, away_possession_avg

    Args:
        df: Raw match DataFrame sorted by (season, matchweek).

    Returns:
        DataFrame with form feature columns appended.
    """
    df = df.sort_values(["season", "matchweek"]).reset_index(drop=True)

    # ── Build per-team match history ───────────────────────────────────────
    team_stats: dict = {}   # team → list of dicts

    form_rows = []   # will align 1-to-1 with df rows

    for _, row in df.iterrows():
        home, away = row["home_team"], row["away_team"]

        def get_history(team):
            return team_stats.get(team, [])

        def rolling_mean(history, key, window=FORM_WINDOW):
            vals = [h[key] for h in history[-window:]]
            return float(np.mean(vals)) if vals else 0.0

        h_hist = get_history(home)
        a_hist = get_history(away)

        feat = {
            # Home form
            "home_form": rolling_mean(
                h_hist, "points"),
            "home_goals_scored_avg": rolling_mean(
                h_hist, "goals_scored"),
            "home_goals_conceded_avg": rolling_mean(
                h_hist, "goals_conceded"),
            "home_shots_avg": rolling_mean(
                h_hist, "shots"),
            "home_shots_on_target_avg": rolling_mean(
                h_hist, "shots_on_target"),
            "home_possession_avg": rolling_mean(
                h_hist, "possession"),
            # Away form
            "away_form": rolling_mean(
                a_hist, "points"),
            "away_goals_scored_avg": rolling_mean(
                a_hist, "goals_scored"),
            "away_goals_conceded_avg": rolling_mean(
                a_hist, "goals_conceded"),
            "away_shots_avg": rolling_mean(
                a_hist, "shots"),
            "away_shots_on_target_avg": rolling_mean(
                a_hist, "shots_on_target"),
            "away_possession_avg": rolling_mean(
                a_hist, "possession"),
        }
        form_rows.append(feat)

        # ── Update histories AFTER extracting features (no leakage) ───────
        result = row["result"]
        team_stats.setdefault(home, []).append({
            "points"          : _points(result, "home"),
            "goals_scored"    : row["home_goals"],
            "goals_conceded"  : row["away_goals"],
            "shots"           : row["home_shots"],
            "shots_on_target" : row["home_sot"],
            "possession"      : row["home_poss"],
        })
        team_stats.setdefault(away, []).append({
            "points"          : _points(result, "away"),
            "goals_scored"    : row["away_goals"],
            "goals_conceded"  : row["home_goals"],
            "shots"           : row["away_shots"],
            "shots_on_target" : row["away_sot"],
            "possession"      : row["away_poss"],
        })

    form_df = pd.DataFrame(form_rows)
    return pd.concat([df.reset_index(drop=True), form_df], axis=1)


# ── Main Preprocessing Pipeline ───────────────────────────────────────────────

class Preprocessor:
    """
    End-to-end preprocessing pipeline.

    Steps:
        1. Build rolling form features (no data leakage).
        2. Select final feature columns.
        3. Encode target label.
        4. Train / val / test split.
        5. Scale features (fit on train only).
        6. Persist scaler and encoder for inference.
    """

    def __init__(self):
        self.scaler  = StandardScaler()
        self.encoder = LabelEncoder()
        self._fitted = False

    # ── Public API ────────────────────────────────────────────────────────────

    def fit_transform(self, df: pd.DataFrame):
        """
        Full preprocessing on raw data.

        Returns:
            X_train, X_val, X_test  (np.ndarray)
            y_train, y_val, y_test  (np.ndarray)
            feature_names           (list[str])
        """
        print("[preprocessor] Building form features …")
        df = build_form_features(df)

        # Drop early matches where form has no history yet
        df = df[df["matchweek"] > FORM_WINDOW].reset_index(drop=True)
        print(f"[preprocessor] {len(df):,} matches after form warm-up")

        X = df[ALL_FEATURES].values
        y = self.encoder.fit_transform(df[TARGET_COL].values)

        # ── Chronological split (no shuffle — respect time order) ──────────
        X_train_full, X_test, y_train_full, y_test = train_test_split(
            X, y,
            test_size=TEST_SIZE,
            shuffle=False          # keep temporal order
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_full, y_train_full,
            test_size=VAL_SIZE,
            shuffle=False
        )

        # ── Scale (fit ONLY on train) ──────────────────────────────────────
        X_train = self.scaler.fit_transform(X_train)
        X_val   = self.scaler.transform(X_val)
        X_test  = self.scaler.transform(X_test)

        self._fitted = True
        self._save_artifacts()

        print(f"[preprocessor] Splits → "
              f"train:{len(X_train):,}  "
              f"val:{len(X_val):,}  "
              f"test:{len(X_test):,}")
        print(f"[preprocessor] Classes: "
              f"{list(self.encoder.classes_)}")

        return (X_train, X_val, X_test,
                y_train, y_val, y_test,
                ALL_FEATURES)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Transform new data for inference (after fit_transform was called).

        Args:
            df: DataFrame containing ALL_FEATURES columns.

        Returns:
            Scaled feature matrix.
        """
        if not self._fitted:
            raise RuntimeError(
                "Preprocessor not fitted yet. Call fit_transform() first.")
        return self.scaler.transform(df[ALL_FEATURES].values)

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save_artifacts(self):
        os.makedirs(MODELS_DIR, exist_ok=True)
        joblib.dump(self.scaler,
                    os.path.join(MODELS_DIR, "scaler.pkl"))
        joblib.dump(self.encoder,
                    os.path.join(MODELS_DIR, "label_encoder.pkl"))
        print("[preprocessor] Saved scaler & encoder to models/")

    @classmethod
    def load_artifacts(cls):
        """Load a previously saved Preprocessor from disk."""
        instance = cls()
        instance.scaler  = joblib.load(
            os.path.join(MODELS_DIR, "scaler.pkl"))
        instance.encoder = joblib.load(
            os.path.join(MODELS_DIR, "label_encoder.pkl"))
        instance._fitted = True
        return instance
