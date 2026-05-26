# =============================================================================
# config.py — Central configuration for Sports Match Predictor
# All hyperparameters, paths, and settings live here.
# To change anything about the project, only edit this file.
# =============================================================================

import os

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
DATA_RAW      = os.path.join(BASE_DIR, "data", "raw")
DATA_PROC     = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR    = os.path.join(BASE_DIR, "models")
REPORTS_DIR   = os.path.join(BASE_DIR, "reports", "figures")

# ── Dataset ───────────────────────────────────────────────────────────────────
DATASET_NAME  = "premier_league_matches.csv"
TARGET_COL    = "result"           # 'H' = Home win, 'D' = Draw, 'A' = Away win
RANDOM_STATE  = 42

# ── Train / Test Split ────────────────────────────────────────────────────────
TEST_SIZE     = 0.20
VAL_SIZE      = 0.15               # fraction of training set used for validation

# ── Feature Groups ────────────────────────────────────────────────────────────
FORM_WINDOW   = 5                  # last N matches for rolling form features
HOME_FEATURES = [
    "home_form",
    "home_goals_scored_avg",
    "home_goals_conceded_avg",
    "home_shots_avg",
    "home_shots_on_target_avg",
    "home_possession_avg",
]
AWAY_FEATURES = [
    "away_form",
    "away_goals_scored_avg",
    "away_goals_conceded_avg",
    "away_shots_avg",
    "away_shots_on_target_avg",
    "away_possession_avg",
]
MATCH_FEATURES = ["matchweek", "is_derby"]
ALL_FEATURES   = HOME_FEATURES + AWAY_FEATURES + MATCH_FEATURES

# ── Models to Train ───────────────────────────────────────────────────────────
MODELS_TO_RUN = [
    "logistic_regression",
    "random_forest",
    "xgboost",
]

# ── Hyperparameter Grids (RandomizedSearchCV) ─────────────────────────────────
PARAM_GRIDS = {
    "logistic_regression": {
        "C"          : [0.1, 1, 10],
        "solver"     : ["lbfgs"],
        "max_iter"   : [1000],
    },
    "random_forest": {
        "n_estimators"     : [50, 100],
        "max_depth"        : [5, 10],
        "min_samples_split": [2, 5],
        "max_features"     : ["sqrt"],
    },
    "gradient_boosting": {
        "n_estimators" : [50, 100],
        "learning_rate": [0.05, 0.1],
        "max_depth"    : [3, 5],
    },
    "xgboost": {
        "n_estimators"     : [50, 100],
        "learning_rate"    : [0.05, 0.1],
        "max_depth"        : [3, 5],
        "subsample"        : [0.8, 0.9],
    },
}

# ── Tuning ────────────────────────────────────────────────────────────────────
N_ITER_SEARCH = 10                 # RandomizedSearchCV iterations
CV_FOLDS      = 3

# ── Evaluation ────────────────────────────────────────────────────────────────
SCORING_METRIC = "accuracy"        # primary metric
CLASSES        = ["A", "D", "H"]  # Away win, Draw, Home win
CLASS_NAMES    = {
    "H": "Home Win",
    "D": "Draw",
    "A": "Away Win",
}

# ── Plot Style ────────────────────────────────────────────────────────────────
PLOT_STYLE    = "seaborn-v0_8-whitegrid"
PLOT_DPI      = 150
FIGURE_SIZE   = (10, 6)
COLOR_PALETTE = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0"]
