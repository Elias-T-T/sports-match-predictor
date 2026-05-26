# =============================================================================
# src/trainer.py
# Builds, tunes, and persists all ML models.
# Each model lives in its own method → easy to extend.
# =============================================================================

import os
import time
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (RandomForestClassifier,
                               GradientBoostingClassifier)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
import xgboost as xgb
import warnings
warnings.filterwarnings("ignore")

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (MODELS_DIR, PARAM_GRIDS, N_ITER_SEARCH,
                    CV_FOLDS, SCORING_METRIC, RANDOM_STATE,
                    MODELS_TO_RUN)


class Trainer:
    """
    Trains and tunes multiple classifiers with RandomizedSearchCV.

    Usage:
        trainer = Trainer()
        results = trainer.train_all(X_train, y_train, X_val, y_val)
        best    = trainer.best_model_name
    """

    def __init__(self):
        self.trained_models: dict  = {}
        self.cv_results    : dict  = {}
        self.best_model_name: str  = None

    # ── Model Factories ───────────────────────────────────────────────────────

    @staticmethod
    def _logistic_regression() -> LogisticRegression:
        return LogisticRegression(
            random_state=RANDOM_STATE,
            max_iter=1000,
        )

    @staticmethod
    def _random_forest() -> RandomForestClassifier:
        return RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    @staticmethod
    def _gradient_boosting() -> GradientBoostingClassifier:
        return GradientBoostingClassifier(
            random_state=RANDOM_STATE,
        )

    @staticmethod
    def _xgboost() -> xgb.XGBClassifier:
        return xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            verbosity=0,
            n_jobs=-1,
        )

    _FACTORIES = {
        "logistic_regression": _logistic_regression.__func__,
        "random_forest"      : _random_forest.__func__,
        "gradient_boosting"  : _gradient_boosting.__func__,
        "xgboost"            : _xgboost.__func__,
    }

    # ── Core Training ─────────────────────────────────────────────────────────

    def _tune_model(self,
                    name: str,
                    X_train: np.ndarray,
                    y_train: np.ndarray) -> object:
        """
        Run RandomizedSearchCV for a single model.

        Args:
            name:    Model key from MODELS_TO_RUN.
            X_train: Scaled training features.
            y_train: Encoded labels.

        Returns:
            Best estimator after tuning.
        """
        estimator  = self._FACTORIES[name]()
        param_grid = PARAM_GRIDS[name]

        cv = StratifiedKFold(
            n_splits=CV_FOLDS, shuffle=True,
            random_state=RANDOM_STATE)

        search = RandomizedSearchCV(
            estimator,
            param_distributions=param_grid,
            n_iter=N_ITER_SEARCH,
            cv=cv,
            scoring=SCORING_METRIC,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=0,
            refit=True,
        )
        search.fit(X_train, y_train)

        self.cv_results[name] = {
            "best_score" : search.best_score_,
            "best_params": search.best_params_,
        }
        return search.best_estimator_

    def train_all(self,
                  X_train: np.ndarray,
                  y_train: np.ndarray,
                  X_val  : np.ndarray,
                  y_val  : np.ndarray) -> dict:
        """
        Train and tune every model in MODELS_TO_RUN.
        Evaluate each on the validation set.
        Persist the best model to disk.

        Args:
            X_train, y_train: Training data.
            X_val,   y_val  : Validation data (for reporting only).

        Returns:
            Dict: model_name → {val_accuracy, cv_score, best_params}
        """
        summary = {}
        print("\n" + "=" * 58)
        print("  MODEL TRAINING")
        print("=" * 58)

        for name in MODELS_TO_RUN:
            print(f"\n  → {name.replace('_', ' ').title()} …")
            t0    = time.time()
            model = self._tune_model(name, X_train, y_train)
            elapsed = time.time() - t0

            val_acc = model.score(X_val, y_val)
            cv_info = self.cv_results[name]

            summary[name] = {
                "val_accuracy": val_acc,
                "cv_score"    : cv_info["best_score"],
                "best_params" : cv_info["best_params"],
                "train_time_s": round(elapsed, 1),
            }
            self.trained_models[name] = model

            print(f"     CV Score  : {cv_info['best_score']:.4f}")
            print(f"     Val Acc   : {val_acc:.4f}")
            print(f"     Time      : {elapsed:.1f}s")

        # ── Select best model by validation accuracy ───────────────────────
        self.best_model_name = max(
            summary, key=lambda k: summary[k]["val_accuracy"])

        print(f"\n  🏆 Best model: "
              f"{self.best_model_name.replace('_', ' ').title()}")
        print(f"     Val Acc  : "
              f"{summary[self.best_model_name]['val_accuracy']:.4f}")

        self._save_all()
        return summary

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save_all(self):
        os.makedirs(MODELS_DIR, exist_ok=True)
        for name, model in self.trained_models.items():
            path = os.path.join(MODELS_DIR, f"{name}.pkl")
            joblib.dump(model, path)
        # Mark the best model
        best_path = os.path.join(MODELS_DIR, "best_model.pkl")
        joblib.dump(self.trained_models[self.best_model_name],
                    best_path)
        print(f"\n  Saved {len(self.trained_models)} models "
              f"to {MODELS_DIR}/")

    @classmethod
    def load_model(cls, name: str = "best_model") -> object:
        """Load a saved model from disk by name."""
        path = os.path.join(MODELS_DIR, f"{name}.pkl")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Model '{name}' not found at {path}. "
                "Run main.py first.")
        return joblib.load(path)
