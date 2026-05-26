# =============================================================================
# src/data_loader.py
# Handles data generation and loading.
# In a real project, replace generate_dataset() with pd.read_csv(path).
# =============================================================================

import os
import numpy as np
import pandas as pd

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_RAW, DATASET_NAME, RANDOM_STATE


# ── Constants ─────────────────────────────────────────────────────────────────
PREMIER_LEAGUE_TEAMS = [
    "Arsenal", "Aston Villa", "Brentford", "Brighton",
    "Burnley", "Chelsea", "Crystal Palace", "Everton",
    "Fulham", "Liverpool", "Luton", "Man City",
    "Man United", "Newcastle", "Nottm Forest", "Sheffield Utd",
    "Tottenham", "West Ham", "Wolves", "Bournemouth",
]

DERBIES = {
    frozenset({"Arsenal",   "Tottenham"}),
    frozenset({"Liverpool", "Everton"}),
    frozenset({"Man City",  "Man United"}),
    frozenset({"Chelsea",   "Arsenal"}),
    frozenset({"Chelsea",   "Tottenham"}),
}


def generate_dataset(n_seasons: int = 5,
                     save: bool = True) -> pd.DataFrame:
    """
    Generates a realistic synthetic Premier League dataset.

    Each row = one match with:
      - Team names, matchweek, season
      - Match stats (goals, shots, possession)
      - Pre-match rolling form features
      - Result label: H / D / A

    Args:
        n_seasons: Number of seasons to simulate.
        save:      Whether to save CSV to data/raw/.

    Returns:
        DataFrame with all matches.
    """
    rng    = np.random.default_rng(RANDOM_STATE)
    rows   = []

    # Assign a hidden "quality" score per team (stable across seasons)
    quality = {team: rng.uniform(0.3, 1.0)
               for team in PREMIER_LEAGUE_TEAMS}

    for season in range(1, n_seasons + 1):
        # Double round-robin: each pair plays home & away
        for mw in range(1, 39):
            # Sample 10 non-overlapping matches per matchweek
            teams_mw = rng.permutation(PREMIER_LEAGUE_TEAMS)
            for i in range(0, 20, 2):
                home, away = teams_mw[i], teams_mw[i + 1]

                hq = quality[home]
                aq = quality[away]

                # Home advantage
                h_attack  = rng.normal(hq * 1.15, 0.15)
                a_attack  = rng.normal(aq * 0.95, 0.15)
                h_defense = rng.normal(hq * 1.10, 0.10)
                a_defense = rng.normal(aq * 0.90, 0.10)

                # Goals — Poisson-ish
                h_goals = max(0, int(rng.normal(
                    h_attack * 2.0 - a_defense, 0.8)))
                a_goals = max(0, int(rng.normal(
                    a_attack * 1.7 - h_defense, 0.8)))

                # Shots
                h_shots = max(1, int(rng.normal(
                    h_attack * 14, 3)))
                a_shots = max(1, int(rng.normal(
                    a_attack * 11, 3)))

                h_sot = max(0, int(h_shots *
                                   rng.uniform(0.3, 0.6)))
                a_sot = max(0, int(a_shots *
                                   rng.uniform(0.25, 0.5)))

                # Possession (correlated with quality)
                h_poss = round(
                    np.clip(rng.normal(hq * 55, 7), 30, 70), 1)
                a_poss = round(100 - h_poss, 1)

                # Result
                if h_goals > a_goals:
                    result = "H"
                elif a_goals > h_goals:
                    result = "A"
                else:
                    result = "D"

                rows.append({
                    "season"        : season,
                    "matchweek"     : mw,
                    "home_team"     : home,
                    "away_team"     : away,
                    "home_goals"    : h_goals,
                    "away_goals"    : a_goals,
                    "home_shots"    : h_shots,
                    "away_shots"    : a_shots,
                    "home_sot"      : h_sot,
                    "away_sot"      : a_sot,
                    "home_poss"     : h_poss,
                    "away_poss"     : a_poss,
                    "is_derby"      : int(
                        frozenset({home, away}) in DERBIES),
                    "result"        : result,
                })

    df = pd.DataFrame(rows)

    if save:
        os.makedirs(DATA_RAW, exist_ok=True)
        path = os.path.join(DATA_RAW, DATASET_NAME)
        df.to_csv(path, index=False)
        print(f"[data_loader] Saved {len(df):,} matches → {path}")

    return df


def load_raw() -> pd.DataFrame:
    """
    Loads the raw CSV. Generates it first if it doesn't exist.

    Returns:
        Raw DataFrame.
    """
    path = os.path.join(DATA_RAW, DATASET_NAME)
    if not os.path.exists(path):
        print("[data_loader] Raw data not found — generating …")
        generate_dataset(save=True)
    df = pd.read_csv(path)
    print(f"[data_loader] Loaded {len(df):,} rows, "
          f"{df.shape[1]} columns")
    return df
