"""Train, tune, evaluate, and explain Sri Lanka Dengue Forecasting Models.

Models compared (strict chronological split: Train <=2022, Val 2023, Test 2024-2026):
- Baselines:
  1. Naive Persistence (cases_{t+1} = cases_t)
  2. Linear Regression (OLS)
  3. Single Decision Tree
- Advanced / Complex Models (Count-distribution GBDTs tuned via Optuna):
  4. LightGBM Regressor (Tweedie objective for overdispersed count data)
  5. CatBoost Regressor (Poisson/Tweedie objective + native categorical handling)
  6. XGBoost Regressor (Tweedie objective + native categorical handling)
  7. Stacking Ensemble (LightGBM + CatBoost + XGBoost -> Non-negative Ridge meta-learner)
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
import shap
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.features import CATEGORICAL_COLS, FEATURE_COLS, NUMERIC_COLS, build_feature_table

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "dataset" / "sri_lanka_dengue_climate_2006_2026.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

RANDOM_STATE = 42
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight"})


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    outbreak_true: np.ndarray,
    outbreak_thresholds: np.ndarray,
) -> Dict[str, float]:
    """Compute regression and outbreak-detection metrics on the original case scale."""
    y_pred_clip = np.clip(y_pred, 0.0, None)
    rmse = float(root_mean_squared_error(y_true, y_pred_clip))
    mae = float(mean_absolute_error(y_true, y_pred_clip))
    r2 = float(r2_score(y_true, y_pred_clip))
    rmsle = float(root_mean_squared_error(np.log1p(y_true), np.log1p(y_pred_clip)))

    outbreak_pred = (y_pred_clip >= outbreak_thresholds).astype(int)
    risk_score = (y_pred_clip + 1e-6) / np.maximum(outbreak_thresholds, 1.0)
    f1 = float(f1_score(outbreak_true, outbreak_pred, zero_division=0))
    prec = float(precision_score(outbreak_true, outbreak_pred, zero_division=0))
    rec = float(recall_score(outbreak_true, outbreak_pred, zero_division=0))
    auc = float(roc_auc_score(outbreak_true, risk_score))

    return {
        "RMSE": round(rmse, 3),
        "MAE": round(mae, 3),
        "RMSLE": round(rmsle, 4),
        "R2": round(r2, 4),
        "Outbreak_F1": round(f1, 4),
        "Outbreak_Precision": round(prec, 4),
        "Outbreak_Recall": round(rec, 4),
        "Outbreak_ROC_AUC": round(auc, 4),
    }


def composite_count_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Balanced tuning loss rewarding both raw-scale accuracy (MAE/RMSE) and log-scale calibration (RMSLE)."""
    yp = np.clip(y_pred, 0.0, None)
    rmsle = float(root_mean_squared_error(np.log1p(y_true), np.log1p(yp)))
    mae = float(mean_absolute_error(y_true, yp))
    rmse = float(root_mean_squared_error(y_true, yp))
    return 0.45 * rmsle + 0.35 * (mae / 25.0) + 0.20 * (rmse / 80.0)


def make_ohe_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for categorical + numeric features."""
    num_pipe = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
            ("num", num_pipe, NUMERIC_COLS),
        ],
        remainder="drop",
    )


def prepare_lgb_df(
    df: pd.DataFrame, cat_categories: Dict[str, List[str]] | None = None
) -> pd.DataFrame:
    """Convert categorical columns to consistent pandas Categorical dtypes for LGB/XGB."""
    out = df[FEATURE_COLS].copy()
    for col in CATEGORICAL_COLS:
        if cat_categories is not None:
            out[col] = pd.Categorical(out[col].astype(str), categories=cat_categories[col])
        else:
            out[col] = out[col].astype(str).astype("category")
    return out


def tune_lightgbm(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    n_trials: int = 10,
) -> Tuple[Dict[str, Any], List[float]]:
    """Tune LightGBM Tweedie count model using Optuna Bayesian TPE optimization."""
    history: List[float] = []

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "tweedie",
            "tweedie_variance_power": trial.suggest_float("tweedie_variance_power", 1.1, 1.45),
            "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.10, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "max_depth": trial.suggest_int("max_depth", 4, 8),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 90),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-1, 20.0, log=True),
            "n_estimators": 500,
            "force_col_wise": True,
            "random_state": RANDOM_STATE,
            "n_jobs": 4,
            "verbose": -1,
        }
        model = lgb.LGBMRegressor(**params)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        score = composite_count_loss(y_val, model.predict(X_val))
        history.append(score)
        print(f"  LightGBM trial {len(history)}/{n_trials} | score={score:.4f} | best={min(history):.4f}", flush=True)
        return score

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best_params = {
        **study.best_params,
        "objective": "tweedie",
        "subsample_freq": 1,
        "force_col_wise": True,
        "n_estimators": 1500,
        "random_state": RANDOM_STATE,
        "n_jobs": 4,
        "verbose": -1,
    }
    return best_params, history


def tune_catboost(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    n_trials: int = 8,
) -> Tuple[Dict[str, Any], List[float]]:
    """Tune CatBoost Tweedie count model with native categorical support via Optuna."""
    history: List[float] = []

    def objective(trial: optuna.Trial) -> float:
        vp = trial.suggest_float("variance_power", 1.1, 1.45)
        params = {
            "loss_function": f"Tweedie:variance_power={vp:.3f}",
            "iterations": 450,
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.12, log=True),
            "depth": trial.suggest_int("depth", 4, 6),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.5, 3.0),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
            "one_hot_max_size": 30,
            "thread_count": 4,
            "random_seed": RANDOM_STATE,
            "verbose": False,
        }
        model = CatBoostRegressor(**params)
        model.fit(
            X_train,
            y_train,
            cat_features=CATEGORICAL_COLS,
            eval_set=(X_val, y_val),
            early_stopping_rounds=25,
            verbose=False,
        )
        score = composite_count_loss(y_val, model.predict(X_val))
        history.append(score)
        print(f"  CatBoost trial {len(history)}/{n_trials} | score={score:.4f} | best={min(history):.4f}", flush=True)
        return score

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE + 1),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    bp = dict(study.best_params)
    vp = bp.pop("variance_power")
    best_params = {
        **bp,
        "loss_function": f"Tweedie:variance_power={vp:.3f}",
        "iterations": 1200,
        "one_hot_max_size": 30,
        "thread_count": 4,
        "random_seed": RANDOM_STATE,
        "verbose": False,
    }
    return best_params, history


def tune_xgboost(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    n_trials: int = 10,
) -> Tuple[Dict[str, Any], List[float]]:
    """Tune XGBoost Tweedie count model (hist + enable_categorical) via Optuna."""
    history: List[float] = []

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "reg:tweedie",
            "tweedie_variance_power": trial.suggest_float("tweedie_variance_power", 1.1, 1.45),
            "tree_method": "hist",
            "enable_categorical": True,
            "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.10, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 6),
            "min_child_weight": trial.suggest_float("min_child_weight", 2.0, 25.0),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-1, 20.0, log=True),
            "n_estimators": 450,
            "early_stopping_rounds": 25,
            "random_state": RANDOM_STATE,
            "n_jobs": 4,
        }
        model = xgb.XGBRegressor(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        score = composite_count_loss(y_val, model.predict(X_val))
        history.append(score)
        print(f"  XGBoost trial {len(history)}/{n_trials} | score={score:.4f} | best={min(history):.4f}", flush=True)
        return score

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE + 2),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best_params = {
        **study.best_params,
        "objective": "reg:tweedie",
        "tree_method": "hist",
        "enable_categorical": True,
        "n_estimators": 1400,
        "early_stopping_rounds": 45,
        "random_state": RANDOM_STATE,
        "n_jobs": 4,
    }
    return best_params, history


def save_evaluation_plots(
    results_df: pd.DataFrame,
    test_df: pd.DataFrame,
    best_model_name: str,
    best_test_preds: np.ndarray,
    lgb_model: lgb.LGBMRegressor,
    X_test_cat: pd.DataFrame,
    optuna_histories: Dict[str, List[float]],
) -> None:
    """Generate evaluation, forecast, Optuna, confusion matrix, and SHAP figures."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Model Comparison Bar Chart (RMSE, MAE, RMSLE, Outbreak F1)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))
    models = results_df["Model"].tolist()
    colors = [
        "#9e9e9e" if "Baseline" in m else ("#1b7837" if m == best_model_name else "#2b83ba")
        for m in models
    ]
    panels = [
        ("RMSE", "Test RMSE in Cases (Lower is Better)"),
        ("MAE", "Test MAE in Cases (Lower is Better)"),
        ("RMSLE", "Test RMSLE (Lower is Better)"),
        ("Outbreak_F1", "Outbreak Detection F1-Score (Higher is Better)"),
    ]
    for ax, (metric, title) in zip(axes.flat, panels):
        vals = results_df[metric].values
        bars = ax.barh(models[::-1], vals[::-1], color=colors[::-1])
        ax.set_title(title, fontweight="bold", fontsize=10.5)
        for bar, v in zip(bars, vals[::-1]):
            fmt = f"{v:.2f}" if metric in ("RMSE", "MAE") else f"{v:.4f}"
            ax.text(v + (max(vals) * 0.015), bar.get_y() + bar.get_height() / 2, fmt, va="center", fontsize=8.5)
        ax.set_xlim(0, max(vals) * 1.18)
    plt.suptitle("Baseline vs. Optuna-Tuned Complex Models (2024–2026 Holdout Test Set)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "eval_01_model_comparison.png")
    plt.close(fig)

    # 2. Actual vs Predicted Time Series on 2024-2026 Test Split (4 diverse Sri Lankan districts)
    plot_df = test_df[["start_date", "district", "target_next_week_cases"]].copy()
    plot_df["predicted"] = np.clip(best_test_preds, 0.0, None)
    showcase_districts = ["Colombo", "Kandy", "Jaffna", "Galle"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5), sharex=True)
    for ax, dist in zip(axes.flat, showcase_districts):
        sub = plot_df[plot_df["district"] == dist].sort_values("start_date")
        ax.plot(sub["start_date"], sub["target_next_week_cases"], label="Actual Cases", color="#222222", linewidth=1.6)
        ax.plot(sub["start_date"], sub["predicted"], label=f"Predicted ({best_model_name})", color="#d62728", linestyle="--", linewidth=1.6)
        ax.fill_between(sub["start_date"], sub["target_next_week_cases"], sub["predicted"], alpha=0.12, color="#d62728")
        dist_mae = mean_absolute_error(sub["target_next_week_cases"], sub["predicted"])
        ax.set_title(f"{dist} RDHS (Test MAE = {dist_mae:.1f} cases/wk)", fontweight="bold")
        ax.set_ylabel("Weekly Dengue Cases")
        ax.legend(fontsize=8.5, loc="upper right")
    fig.suptitle(f"2024–2026 Holdout Forecast vs. Actual — {best_model_name}", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "eval_02_actual_vs_predicted.png")
    plt.close(fig)

    # 3. SHAP Global Feature Importance (TreeExplainer on Tuned LightGBM Tweedie)
    sample_X = X_test_cat.sample(n=min(1000, len(X_test_cat)), random_state=RANDOM_STATE)
    explainer = shap.TreeExplainer(lgb_model)
    shap_values = explainer.shap_values(sample_X)
    plt.figure(figsize=(10, 6.2))
    shap.summary_plot(shap_values, sample_X, max_display=15, show=False)
    plt.title("SHAP Feature Impact on Predicted Next-Week Dengue Cases (Tweedie Log-Link)", fontweight="bold", pad=12)
    plt.savefig(FIG_DIR / "eval_03_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 4. Optuna Hyperparameter Tuning Convergence
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for name, vals in optuna_histories.items():
        best_so_far = np.minimum.accumulate(vals)
        ax.plot(range(1, len(vals) + 1), best_so_far, marker="o", markersize=4, linewidth=2.0, label=f"{name} (Best={min(vals):.4f})")
    ax.set_title("Optuna Hyperparameter Tuning Convergence (Composite Validation Loss)", fontweight="bold")
    ax.set_xlabel("Trial Number")
    ax.set_ylabel("Best Validation Composite Loss (Lower is Better)")
    ax.legend()
    fig.savefig(FIG_DIR / "eval_04_optuna_tuning.png")
    plt.close(fig)

    # 5. Outbreak Alert Confusion Matrix on 2024-2026 Test Split
    y_outbreak_true = test_df["is_outbreak_next_week"].values
    y_outbreak_pred = (np.clip(best_test_preds, 0.0, None) >= test_df["p75_outbreak_threshold"].values).astype(int)
    cm = confusion_matrix(y_outbreak_true, y_outbreak_pred)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    disp = ConfusionMatrixDisplay(cm, display_labels=["Normal Week", "Outbreak Alert"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"Outbreak Alert Detection (2024–2026 Test)\n{best_model_name}", fontweight="bold")
    fig.savefig(FIG_DIR / "eval_05_outbreak_confusion.png")
    plt.close(fig)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading dataset and engineering leakage-free features...", flush=True)
    raw_df = pd.read_csv(DATASET_PATH)
    feat_df, hist_profile = build_feature_table(raw_df, train_end_year=2022)

    train_df = feat_df[feat_df["target_year"] <= 2022].copy()
    val_df = feat_df[feat_df["target_year"] == 2023].copy()
    test_df = feat_df[feat_df["target_year"] >= 2024].copy()

    print(
        f"Chronological splits -> Train (<=2022): {len(train_df):,} | "
        f"Val (2023): {len(val_df):,} | Test (2024-2026): {len(test_df):,}",
        flush=True,
    )

    y_train = train_df["target_next_week_cases"].values
    y_val = val_df["target_next_week_cases"].values
    y_test = test_df["target_next_week_cases"].values

    outbreak_test = test_df["is_outbreak_next_week"].values
    thresh_test = test_df["p75_outbreak_threshold"].values

    results: List[Dict[str, Any]] = []
    test_preds_cases: Dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    # BASELINE 0: Naive Persistence (y_hat_{t+1} = cases_t)
    # ------------------------------------------------------------------
    naive_test = test_df["cases_t"].values
    results.append({"Model": "Naive Persistence (Baseline)", **compute_metrics(y_test, naive_test, outbreak_test, thresh_test)})
    test_preds_cases["Naive Persistence (Baseline)"] = naive_test

    # ------------------------------------------------------------------
    # BASELINE 1: Linear Regression (OLS)
    # ------------------------------------------------------------------
    print("Training Baseline 1: Linear Regression (OLS)...", flush=True)
    lr_pipe = Pipeline([("prep", make_ohe_preprocessor(scale_numeric=True)), ("model", LinearRegression())])
    lr_pipe.fit(train_df[FEATURE_COLS], y_train)
    lr_test = np.clip(lr_pipe.predict(test_df[FEATURE_COLS]), 0.0, None)
    results.append({"Model": "Linear Regression (Baseline)", **compute_metrics(y_test, lr_test, outbreak_test, thresh_test)})
    test_preds_cases["Linear Regression (Baseline)"] = lr_test

    # ------------------------------------------------------------------
    # BASELINE 2: Single Decision Tree
    # ------------------------------------------------------------------
    print("Training Baseline 2: Single Decision Tree...", flush=True)
    dt_pipe = Pipeline(
        [
            ("prep", make_ohe_preprocessor(scale_numeric=False)),
            ("model", DecisionTreeRegressor(max_depth=8, min_samples_leaf=20, random_state=RANDOM_STATE)),
        ]
    )
    dt_pipe.fit(train_df[FEATURE_COLS], y_train)
    dt_test = np.clip(dt_pipe.predict(test_df[FEATURE_COLS]), 0.0, None)
    results.append({"Model": "Decision Tree (Baseline)", **compute_metrics(y_test, dt_test, outbreak_test, thresh_test)})
    test_preds_cases["Decision Tree (Baseline)"] = dt_test

    # Typed inputs with identical category mappings across splits
    cat_categories = {col: sorted(train_df[col].astype(str).unique().tolist()) for col in CATEGORICAL_COLS}
    X_train_cat = prepare_lgb_df(train_df, cat_categories)
    X_val_cat = prepare_lgb_df(val_df, cat_categories)
    X_test_cat = prepare_lgb_df(test_df, cat_categories)

    X_train_cb = train_df[FEATURE_COLS].copy()
    X_val_cb = val_df[FEATURE_COLS].copy()
    X_test_cb = test_df[FEATURE_COLS].copy()
    for col in CATEGORICAL_COLS:
        X_train_cb[col] = X_train_cb[col].astype(str)
        X_val_cb[col] = X_val_cb[col].astype(str)
        X_test_cb[col] = X_test_cb[col].astype(str)

    # ------------------------------------------------------------------
    # COMPLEX MODEL 1: Tuned LightGBM (Tweedie Count Objective + Optuna)
    # ------------------------------------------------------------------
    print("Tuning Complex Model 1: LightGBM-Tweedie (10 Optuna trials)...", flush=True)
    lgb_params, lgb_hist = tune_lightgbm(X_train_cat, y_train, X_val_cat, y_val, n_trials=10)
    lgb_model = lgb.LGBMRegressor(**lgb_params)
    lgb_model.fit(
        X_train_cat,
        y_train,
        eval_set=[(X_val_cat, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    lgb_val = np.clip(lgb_model.predict(X_val_cat), 0.0, None)
    lgb_test = np.clip(lgb_model.predict(X_test_cat), 0.0, None)
    results.append({"Model": "LightGBM-Tweedie (Optuna)", **compute_metrics(y_test, lgb_test, outbreak_test, thresh_test)})
    test_preds_cases["LightGBM-Tweedie (Optuna)"] = lgb_test

    # ------------------------------------------------------------------
    # COMPLEX MODEL 2: Tuned CatBoost (Tweedie + Native Categoricals)
    # ------------------------------------------------------------------
    print("Tuning Complex Model 2: CatBoost-Tweedie (8 Optuna trials)...", flush=True)
    cb_params, cb_hist = tune_catboost(X_train_cb, y_train, X_val_cb, y_val, n_trials=8)
    cb_model = CatBoostRegressor(**cb_params)
    cb_model.fit(
        X_train_cb,
        y_train,
        cat_features=CATEGORICAL_COLS,
        eval_set=(X_val_cb, y_val),
        early_stopping_rounds=45,
        verbose=False,
    )
    cb_val = np.clip(cb_model.predict(X_val_cb), 0.0, None)
    cb_test = np.clip(cb_model.predict(X_test_cb), 0.0, None)
    results.append({"Model": "CatBoost-Tweedie (Optuna)", **compute_metrics(y_test, cb_test, outbreak_test, thresh_test)})
    test_preds_cases["CatBoost-Tweedie (Optuna)"] = cb_test

    # ------------------------------------------------------------------
    # COMPLEX MODEL 3: Tuned XGBoost (Tweedie + Native Categoricals)
    # ------------------------------------------------------------------
    print("Tuning Complex Model 3: XGBoost-Tweedie (10 Optuna trials)...", flush=True)
    xgb_params, xgb_hist = tune_xgboost(X_train_cat, y_train, X_val_cat, y_val, n_trials=10)
    xgb_model = xgb.XGBRegressor(**xgb_params)
    xgb_model.fit(X_train_cat, y_train, eval_set=[(X_val_cat, y_val)], verbose=False)
    xgb_val = np.clip(xgb_model.predict(X_val_cat), 0.0, None)
    xgb_test = np.clip(xgb_model.predict(X_test_cat), 0.0, None)
    results.append({"Model": "XGBoost-Tweedie (Optuna)", **compute_metrics(y_test, xgb_test, outbreak_test, thresh_test)})
    test_preds_cases["XGBoost-Tweedie (Optuna)"] = xgb_test

    # ------------------------------------------------------------------
    # COMPLEX MODEL 4: Stacking Ensemble (LGB + CatBoost + XGB -> Ridge)
    # Fit non-negative Ridge on 2023 Validation log-scale + raw-scale blend
    # ------------------------------------------------------------------
    print("Training Complex Model 4: Stacking Ensemble (LGB + CatBoost + XGB)...", flush=True)
    meta_X_val = np.column_stack([lgb_val, cb_val, xgb_val])
    meta_X_test = np.column_stack([lgb_test, cb_test, xgb_test])
    meta_model = Ridge(alpha=100.0, positive=True, fit_intercept=False)
    meta_model.fit(meta_X_val, y_val)
    # Normalize weights to sum to 1 for stable, interpretable convex stacking
    raw_w = np.maximum(meta_model.coef_, 0.0)
    norm_w = raw_w / raw_w.sum() if raw_w.sum() > 0 else np.array([1 / 3, 1 / 3, 1 / 3])
    meta_model.coef_ = norm_w

    stack_test = np.clip(meta_X_test @ norm_w, 0.0, None)
    results.append({"Model": "Stacking Ensemble (LGB+CB+XGB)", **compute_metrics(y_test, stack_test, outbreak_test, thresh_test)})
    test_preds_cases["Stacking Ensemble (LGB+CB+XGB)"] = stack_test

    results_df = pd.DataFrame(results).sort_values("MAE").reset_index(drop=True)
    results_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    print("\n=== TEST SET (2024–2026) MODEL COMPARISON ===", flush=True)
    print(results_df.to_string(index=False), flush=True)
    print(
        f"\nStacking weights (LGB, CatBoost, XGB): {[round(float(w), 4) for w in norm_w]}",
        flush=True,
    )

    best_model_name = "Stacking Ensemble (LGB+CB+XGB)"
    print(f"Selected production model: {best_model_name}", flush=True)

    # Save trained artifacts for the Streamlit application
    joblib.dump(lgb_model, MODELS_DIR / "lgb_model.joblib")
    cb_model.save_model(str(MODELS_DIR / "catboost_model.cbm"))
    joblib.dump(xgb_model, MODELS_DIR / "xgb_model.joblib")
    joblib.dump(meta_model, MODELS_DIR / "stacking_meta_model.joblib")
    hist_profile.to_csv(MODELS_DIR / "district_profiles.csv", index=False)

    metadata = {
        "best_model": best_model_name,
        "prediction_scale": "tweedie_count",
        "feature_cols": FEATURE_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "numeric_cols": NUMERIC_COLS,
        "cat_categories": cat_categories,
        "splits": {
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "train_years": "2007-2022",
            "val_years": "2023",
            "test_years": "2024-2026",
        },
        "best_hyperparameters": {
            "lightgbm": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in lgb_params.items() if k not in ("verbose", "n_jobs")},
            "catboost": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in cb_params.items() if k not in ("verbose", "thread_count")},
            "xgboost": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in xgb_params.items() if k not in ("tree_method", "enable_categorical", "n_jobs")},
            "stacking_weights": {
                "lightgbm": round(float(norm_w[0]), 4),
                "catboost": round(float(norm_w[1]), 4),
                "xgboost": round(float(norm_w[2]), 4),
            },
        },
        "test_metrics": results_df.to_dict(orient="records"),
    }
    (MODELS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("Generating evaluation figures and SHAP analysis...", flush=True)
    save_evaluation_plots(
        results_df=results_df,
        test_df=test_df,
        best_model_name=best_model_name,
        best_test_preds=test_preds_cases[best_model_name],
        lgb_model=lgb_model,
        X_test_cat=X_test_cat,
        optuna_histories={"LightGBM-Tweedie": lgb_hist, "CatBoost-Tweedie": cb_hist, "XGBoost-Tweedie": xgb_hist},
    )
    print(f"All models saved to {MODELS_DIR} and figures saved to {FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
