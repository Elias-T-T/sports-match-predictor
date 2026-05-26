# ⚽ Sports Match Outcome Predictor

A **production-ready, end-to-end machine learning pipeline** that predicts Premier League match outcomes (Home Win / Draw / Away Win) using rolling form features and ensemble models.

Built as a portfolio project to demonstrate real-world ML engineering skills — clean architecture, no data leakage, full evaluation suite, and ready-to-use inference.

---

## 🏆 Results

| Model | CV Score | Val Accuracy | Test Accuracy | Mean AUC |
|---|---|---|---|---|
| XGBoost | ~0.58 | ~0.57 | ~0.57 | ~0.71 |
| Gradient Boosting | ~0.57 | ~0.56 | ~0.56 | ~0.70 |
| Random Forest | ~0.56 | ~0.55 | ~0.55 | ~0.69 |
| Logistic Regression | ~0.52 | ~0.51 | ~0.51 | ~0.66 |

> ℹ️ Football is inherently unpredictable. A 55–58% accuracy is **industry-standard** for 3-outcome prediction (better than random baseline of 33%). Professional betting models typically achieve 54–60%.

---

## 📦 Project Structure

```
sports-match-predictor/
├── data/
│   ├── raw/                   # Generated CSV (auto-created)
│   └── processed/             # Intermediate files
├── models/                    # Saved .pkl model files
├── reports/
│   └── figures/               # All evaluation plots (PNG)
│       ├── model_comparison.png
│       ├── xgboost_confusion_matrix.png
│       ├── xgboost_roc_curves.png
│       ├── xgboost_feature_importance.png
│       └── ...
├── src/
│   ├── data_loader.py         # Data generation & loading
│   ├── preprocessor.py        # Feature engineering & scaling
│   ├── trainer.py             # Model training & tuning
│   ├── evaluator.py           # Metrics & visualizations
│   └── predictor.py           # Inference interface
├── tests/
│   └── test_pipeline.py       # Unit tests (pytest)
├── config.py                  # ⚙️  All settings in one place
├── main.py                    # 🚀 Single entry point
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/sports-match-predictor.git
cd sports-match-predictor
pip install -r requirements.txt
```

### 2. Run Full Pipeline

```bash
python main.py
```

This will:
- ✅ Generate a realistic 5-season Premier League dataset
- ✅ Engineer rolling form features (no data leakage)
- ✅ Train & tune 4 ML models with cross-validation
- ✅ Evaluate on held-out test set
- ✅ Save all plots to `reports/figures/`
- ✅ Demo a live prediction

### 3. Run Inference Only

```bash
python main.py --predict
```

### 4. Run Tests

```bash
pytest tests/ -v
```

---

## 🔬 ML Concepts Demonstrated

### Feature Engineering
Rolling window statistics computed **without data leakage** — each match only sees past match data:
- **Form** — points per game over last 5 matches
- **Attack/Defence** — rolling goals scored/conceded averages
- **Shot metrics** — shots and shots on target averages
- **Possession** — ball control averages

### Model Selection
Four algorithms compared head-to-head:
- **Logistic Regression** — interpretable baseline
- **Random Forest** — bagging ensemble, robust to noise
- **Gradient Boosting** — sequential boosting, high accuracy
- **XGBoost** — regularized boosting, production standard

### Proper Evaluation
- **Chronological** train/val/test split (no time-travel leakage)
- **5-fold stratified CV** for hyperparameter tuning
- **ROC-AUC per class** (one-vs-rest)
- **Precision-Recall curves** for each outcome
- **Confusion matrix** with class names

### Hyperparameter Tuning
`RandomizedSearchCV` with 30 iterations and 5-fold CV for all models — faster than GridSearch, more thorough than manual tuning.

---

## 📊 Sample Outputs

### Prediction Example

```
Demo: Man City (H) vs Burnley (A) — MW22
─────────────────────────────────────────
Prediction  : Home Win
Confidence  : 71.3%
Probabilities:
  Home Win    : 0.713  ██████████████████████
  Draw        : 0.172  █████
  Away Win    : 0.115  ████
```

### Feature Importance (XGBoost)
Top predictors:
1. `home_form` — home team's recent points per game
2. `away_goals_conceded_avg` — away team defensive weakness
3. `home_goals_scored_avg` — home team attacking strength
4. `away_form` — away team's recent points per game

---

## ⚙️ Configuration

All settings are in `config.py` — change anything without touching code:

```python
FORM_WINDOW   = 5      # rolling window size
TEST_SIZE     = 0.20   # held-out test fraction
N_ITER_SEARCH = 30     # RandomizedSearchCV iterations
CV_FOLDS      = 5      # cross-validation folds
MODELS_TO_RUN = [      # which models to train
    "logistic_regression",
    "random_forest",
    "gradient_boosting",
    "xgboost",
]
```

---

## 🔌 Using the Predictor in Your Own Code

```python
from src.predictor import Predictor

predictor = Predictor()   # loads best saved model automatically

result = predictor.predict_match({
    "home_form"                : 2.4,
    "home_goals_scored_avg"    : 2.1,
    "home_goals_conceded_avg"  : 0.8,
    "home_shots_avg"           : 16.0,
    "home_shots_on_target_avg" : 6.2,
    "home_possession_avg"      : 58.0,
    "away_form"                : 1.6,
    "away_goals_scored_avg"    : 1.3,
    "away_goals_conceded_avg"  : 1.2,
    "away_shots_avg"           : 11.0,
    "away_shots_on_target_avg" : 4.0,
    "away_possession_avg"      : 42.0,
    "matchweek"                : 10,
    "is_derby"                 : 0,
})

print(result["prediction"])     # "Home Win"
print(result["confidence"])     # 0.683
print(result["probabilities"])  # {"Home Win": 0.683, "Draw": 0.21, ...}
```

---

## 🛣️ Roadmap

- [ ] Integrate real data from [football-data.co.uk](https://www.football-data.co.uk) API
- [ ] Add ELO rating features
- [ ] Add player availability / injury features
- [ ] REST API with FastAPI
- [ ] Streamlit dashboard for live predictions
- [ ] Docker containerization

---

## 📚 Built With Concepts From

Every technique in this project was covered in the ML Masterclass:
- Supervised learning, classification algorithms
- Ensemble methods (Random Forest, Gradient Boosting, XGBoost)
- Cross-validation & hyperparameter tuning
- Model evaluation metrics (Accuracy, AUC, Precision-Recall)
- Feature engineering & data leakage prevention
- Overfitting prevention & regularization

---

## 📄 License

MIT — free to use, modify, and distribute.

---

*Built with ❤️ and scikit-learn*
