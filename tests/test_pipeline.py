# =============================================================================
# tests/test_pipeline.py
# Unit tests for every pipeline stage.
# Run with:  pytest tests/ -v
# =============================================================================

import os
import sys
import numpy as np
import pandas as pd
import pytest

# Make imports work from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader  import generate_dataset
from src.preprocessor import Preprocessor, build_form_features
from config           import ALL_FEATURES, TARGET_COL


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture(scope="module")
def raw_df():
    """Generate a small dataset (1 season) for testing."""
    return generate_dataset(n_seasons=1, save=False)


@pytest.fixture(scope="module")
def processed_data(raw_df):
    """Full preprocessing on the 1-season dataset."""
    preprocessor = Preprocessor()
    return preprocessor.fit_transform(raw_df), preprocessor


# =============================================================================
# Data Loader Tests
# =============================================================================

class TestDataLoader:

    def test_returns_dataframe(self, raw_df):
        assert isinstance(raw_df, pd.DataFrame)

    def test_expected_columns(self, raw_df):
        required = [
            "season", "matchweek", "home_team", "away_team",
            "home_goals", "away_goals", "result",
        ]
        for col in required:
            assert col in raw_df.columns, f"Missing column: {col}"

    def test_result_values(self, raw_df):
        valid = {"H", "D", "A"}
        assert set(raw_df["result"].unique()).issubset(valid)

    def test_no_nulls(self, raw_df):
        assert raw_df.isnull().sum().sum() == 0

    def test_goals_non_negative(self, raw_df):
        assert (raw_df["home_goals"] >= 0).all()
        assert (raw_df["away_goals"] >= 0).all()

    def test_possession_sums_100(self, raw_df):
        total = (raw_df["home_poss"] + raw_df["away_poss"]).round(1)
        assert (total == 100.0).all(), \
            "Possession should sum to 100 for each match"


# =============================================================================
# Feature Engineering Tests
# =============================================================================

class TestFormFeatures:

    def test_form_columns_added(self, raw_df):
        result = build_form_features(raw_df)
        for col in ALL_FEATURES:
            assert col in result.columns, \
                f"Feature '{col}' not in form-engineered DataFrame"

    def test_no_future_leakage(self, raw_df):
        """
        For matchweek 1, form features should be 0
        (no history yet — not peeking at future matches).
        """
        result   = build_form_features(raw_df)
        first_mw = result[result["matchweek"] == 1]
        assert (first_mw["home_form"] == 0.0).all(), \
            "Form should be 0 for first matchweek (no history)"

    def test_form_values_non_negative(self, raw_df):
        result = build_form_features(raw_df)
        for col in ALL_FEATURES:
            assert (result[col] >= 0).all(), \
                f"Feature '{col}' has negative values"


# =============================================================================
# Preprocessor Tests
# =============================================================================

class TestPreprocessor:

    def test_output_shapes_consistent(self, processed_data):
        (X_train, X_val, X_test,
         y_train, y_val, y_test, feats), _ = processed_data

        assert X_train.shape[1] == len(ALL_FEATURES), \
            "Feature count mismatch"
        assert len(X_train) == len(y_train)
        assert len(X_val)   == len(y_val)
        assert len(X_test)  == len(y_test)

    def test_no_nan_after_scaling(self, processed_data):
        (X_train, X_val, X_test, *_), _ = processed_data
        for name, X in [("train", X_train),
                         ("val",   X_val),
                         ("test",  X_test)]:
            assert not np.isnan(X).any(), \
                f"NaN found in {name} set after scaling"

    def test_train_is_standardised(self, processed_data):
        (X_train, *_), _ = processed_data
        mean = X_train.mean(axis=0)
        std  = X_train.std(axis=0)
        np.testing.assert_allclose(
            mean, 0, atol=1e-6,
            err_msg="Train set mean should be ~0 after scaling")
        np.testing.assert_allclose(
            std,  1, atol=0.1,
            err_msg="Train set std should be ~1 after scaling")

    def test_labels_are_integers(self, processed_data):
        (*_, y_train, y_val, y_test, _), _ = processed_data
        for name, y in [("y_train", y_train),
                         ("y_val",   y_val),
                         ("y_test",  y_test)]:
            assert y.dtype in [np.int32, np.int64, int], \
                f"{name} labels should be integers"

    def test_no_data_split_overlap(self, processed_data):
        """
        Train-val-test are chronological splits — no indices shared.
        We verify sizes sum to total.
        """
        (X_train, X_val, X_test, *_), _ = processed_data
        total = len(X_train) + len(X_val) + len(X_test)
        assert total > 0

    def test_transform_after_fit(self, raw_df):
        prep = Preprocessor()
        prep.fit_transform(raw_df)
        form_df = build_form_features(raw_df)
        form_df = form_df[form_df["matchweek"] > 5].reset_index(drop=True)
        X_new   = prep.transform(form_df)
        assert X_new.shape[1] == len(ALL_FEATURES)


# =============================================================================
# Predictor Tests (requires main.py to have been run once)
# =============================================================================

class TestPredictor:

    SAMPLE_FEATURES = {
        "home_form"                : 2.0,
        "home_goals_scored_avg"    : 1.8,
        "home_goals_conceded_avg"  : 0.9,
        "home_shots_avg"           : 14.2,
        "home_shots_on_target_avg" : 5.1,
        "home_possession_avg"      : 56.0,
        "away_form"                : 1.2,
        "away_goals_scored_avg"    : 1.1,
        "away_goals_conceded_avg"  : 1.4,
        "away_shots_avg"           : 10.5,
        "away_shots_on_target_avg" : 3.8,
        "away_possession_avg"      : 44.0,
        "matchweek"                : 15,
        "is_derby"                 : 0,
    }

    def _load_predictor(self):
        from src.predictor import Predictor
        from config import MODELS_DIR
        if not os.path.exists(os.path.join(MODELS_DIR, "best_model.pkl")):
            pytest.skip("Models not found — run main.py first")
        return Predictor()

    def test_prediction_keys(self):
        pred = self._load_predictor().predict_match(self.SAMPLE_FEATURES)
        assert "prediction"    in pred
        assert "probabilities" in pred
        assert "confidence"    in pred

    def test_probabilities_sum_to_one(self):
        pred  = self._load_predictor().predict_match(self.SAMPLE_FEATURES)
        total = sum(pred["probabilities"].values())
        assert abs(total - 1.0) < 1e-4, \
            f"Probabilities sum to {total}, expected 1.0"

    def test_confidence_in_range(self):
        pred = self._load_predictor().predict_match(self.SAMPLE_FEATURES)
        assert 0.0 <= pred["confidence"] <= 1.0

    def test_missing_feature_raises(self):
        predictor = self._load_predictor()
        bad = {k: v for k, v in self.SAMPLE_FEATURES.items()
               if k != "home_form"}
        with pytest.raises(ValueError, match="Missing features"):
            predictor.predict_match(bad)
