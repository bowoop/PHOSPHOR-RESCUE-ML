"""
PHOSPHOR-RESCUE-ML — Tahap 3 Pipeline
Multi-Model Conservative Tuning (Nested GroupKFold / LeaveOneGroupOut),
Evaluasi Sekunder Interpolasi Selektivitas, Model Persistence (.joblib + metadata),
dan Parity Plots.
"""

import json
import math
import os
import sys
import tempfile
import warnings
from pathlib import Path

# Konfigurasi lingkungan aman sebelum import matplotlib/sklearn
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
_default_mpl_dir = Path.home() / ".matplotlib"
try:
    _default_mpl_dir.mkdir(parents=True, exist_ok=True)
    _probe = _default_mpl_dir / ".write_probe"
    _probe.touch()
    _probe.unlink()
except OSError:
    _fallback_mpl_dir = Path(tempfile.gettempdir()) / "phosphor_rescue_mpl_cache"
    _fallback_mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(_fallback_mpl_dir))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GroupKFold,
    LeaveOneGroupOut,
    RandomizedSearchCV,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# =============================================================================
# KONFIGURASI DIREKTORI & KONSTANTA
# =============================================================================
RANDOM_STATE = 42
ROOT_DIR = Path(__file__).resolve().parent

CLEAN_DIR = ROOT_DIR / "03_Clean_Data"
MODEL_DIR = ROOT_DIR / "04_Model"
ADS_MODEL_DIR = MODEL_DIR / "adsorption_model"
DES_MODEL_DIR = MODEL_DIR / "desorption_model"
SEL_MODEL_DIR = MODEL_DIR / "selectivity_model"
VIZ_DIR = ROOT_DIR / "06_Visualization"

for folder in (MODEL_DIR, ADS_MODEL_DIR, DES_MODEL_DIR, SEL_MODEL_DIR, VIZ_DIR):
    folder.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1. PEMUATAN DATA & VALIDASI ANTI-LEAKAGE
# =============================================================================
def load_clean_csv(path: Path) -> pd.DataFrame:
    """Muat dataset bersih sambil memulihkan kategori literal 'None' pada Acid_Type."""
    df = pd.read_csv(path)
    if "Acid_Type" in df.columns:
        # Stage 2 menulis string literal "None" untuk medium non-asam, yang oleh read_csv dibaca NaN
        df["Acid_Type"] = df["Acid_Type"].fillna("None")
    return df


def assert_no_leakage(feature_cols: list[str], forbidden_cols: set[str], task_name: str) -> None:
    leaked = set(feature_cols).intersection(forbidden_cols)
    if leaked:
        raise ValueError(f"[LEAKAGE DETECTED] Task '{task_name}' mengandung fitur terlarang: {leaked}")


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Bangun ColumnTransformer terisolasi (seluruh imputer/scaler/OHE di dalam pipeline)."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        verbose_feature_names_out=False,
    )


# =============================================================================
# 2. KANDIDAT MODEL & RUANG HYPERPARAMETER KONSERVATIF
# =============================================================================
def get_candidate_specs() -> dict[str, tuple[object, dict]]:
    """Definisikan 8 kandidat model + ruang tuning konservatif anti-overfitting."""
    return {
        "Ridge": (
            Ridge(random_state=RANDOM_STATE),
            {
                "alpha": [0.5, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0],
            },
        ),
        "SVR": (
            SVR(kernel="rbf"),
            {
                "C": [0.1, 1.0, 10.0],
                "epsilon": [0.05, 0.1, 0.2],
                "gamma": ["scale", "auto"],
            },
        ),
        "RandomForest": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1),
            {
                "n_estimators": [30, 60],
                "max_depth": [3, 4, 6],
                "min_samples_leaf": [2, 4, 6],
                "max_features": ["sqrt", 0.6],
            },
        ),
        "ExtraTrees": (
            ExtraTreesRegressor(random_state=RANDOM_STATE, n_jobs=1),
            {
                "n_estimators": [30, 60],
                "max_depth": [3, 4, 6],
                "min_samples_leaf": [2, 4, 6],
                "max_features": ["sqrt", 0.6],
            },
        ),
        "HistGBM": (
            HistGradientBoostingRegressor(random_state=RANDOM_STATE),
            {
                "max_iter": [35, 65],
                "max_depth": [2, 3, 4],
                "learning_rate": [0.03, 0.06],
                "min_samples_leaf": [3, 6, 10],
                "l2_regularization": [0.5, 2.0, 10.0],
                "max_bins": [16, 32],
            },
        ),
        "XGBoost": (
            XGBRegressor(random_state=RANDOM_STATE, n_jobs=1, tree_method="hist", max_bin=16),
            {
                "n_estimators": [30, 50],
                "max_depth": [2, 3, 4],
                "learning_rate": [0.03, 0.06],
                "min_child_weight": [2, 5, 8],
                "subsample": [0.8, 1.0],
                "colsample_bytree": [0.7, 1.0],
                "reg_lambda": [1.0, 5.0],
            },
        ),
        "LightGBM": (
            LGBMRegressor(random_state=RANDOM_STATE, n_jobs=1, verbose=-1),
            {
                "n_estimators": [40, 70],
                "max_depth": [2, 3, 4],
                "num_leaves": [4, 8, 12],
                "learning_rate": [0.03, 0.06],
                "min_child_samples": [3, 6, 10],
                "subsample": [0.8, 1.0],
                "colsample_bytree": [0.7, 1.0],
                "reg_lambda": [1.0, 5.0],
            },
        ),
        "CatBoost": (
            CatBoostRegressor(
                random_seed=RANDOM_STATE,
                allow_writing_files=False,
                thread_count=1,
                verbose=0,
            ),
            {
                "iterations": [40, 80],
                "depth": [2, 3, 4],
                "learning_rate": [0.03, 0.06],
                "l2_leaf_reg": [3.0, 8.0, 15.0],
            },
        ),
    }


def _wrap_estimator_and_grid(
    base_model: object,
    raw_grid: dict,
    log1p_ttr: bool,
) -> tuple[object, dict]:
    """Sesuaikan prefix parameter RandomizedSearchCV untuk Pipeline / TransformedTargetRegressor."""
    est = clone(base_model)
    if log1p_ttr:
        est = TransformedTargetRegressor(
            regressor=est,
            func=np.log1p,
            inverse_func=np.expm1,
        )
        prefixed_grid = {f"model__regressor__{k}": v for k, v in raw_grid.items()}
    else:
        prefixed_grid = {f"model__{k}": v for k, v in raw_grid.items()}
    return est, prefixed_grid


def _grid_size(param_grid: dict) -> int:
    return math.prod(len(v) for v in param_grid.values())


def _safe_clip(pred: np.ndarray, clip_bounds: tuple | None) -> np.ndarray:
    pred = np.where(np.isfinite(pred), pred, np.nanmedian(pred[np.isfinite(pred)]) if np.any(np.isfinite(pred)) else 0.0)
    if clip_bounds is not None:
        pred = np.clip(pred, clip_bounds[0], clip_bounds[1])
    return pred


def _prepare_task_data(
    df: pd.DataFrame,
    target_col: str,
    num_cols: list[str],
    cat_cols: list[str],
    forbidden_cols: set[str],
    task_name: str,
    log10_target: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, int]:
    assert_no_leakage(num_cols + cat_cols, forbidden_cols, task_name)
    sub = df[df[target_col].notna()].copy()
    if log10_target:
        sub = sub[sub[target_col] > 0].copy()
        y = np.log10(sub[target_col].values.astype(float))
    else:
        y = sub[target_col].values.astype(float)
    X = sub[num_cols + cat_cols].copy()
    groups = sub["Study_ID"].values
    n_studies = int(sub["Study_ID"].nunique())
    return X, y, groups, n_studies


# =============================================================================
# 3. NESTED GROUPKFOLD / LEAVE-ONE-GROUP-OUT EVALUATION
# =============================================================================
def evaluate_nested_groupkfold(
    df: pd.DataFrame,
    target_col: str,
    num_cols: list[str],
    cat_cols: list[str],
    forbidden_cols: set[str],
    task_name: str,
    log10_target: bool = False,
    log1p_ttr: bool = False,
    clip_bounds: tuple | None = None,
    n_iter_search: int = 15,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Jalankan Nested GroupKFold (outer = Study_ID, inner = RandomizedSearchCV GroupKFold)."""
    X, y, groups, n_studies = _prepare_task_data(
        df, target_col, num_cols, cat_cols, forbidden_cols, task_name, log10_target=log10_target
    )

    if n_studies <= 5:
        outer_cv = LeaveOneGroupOut()
        cv_folds = n_studies
        cv_label = "LeaveOneGroupOut"
    else:
        cv_folds = min(5, n_studies)
        outer_cv = GroupKFold(n_splits=cv_folds)
        cv_label = f"GroupKFold({cv_folds})"

    preprocessor = build_preprocessor(num_cols, cat_cols)

    summary_rows = []
    study_error_rows = []
    oof_preds_by_model: dict[str, np.ndarray] = {}

    # Evaluasi DummyRegressor (mean) sebagai benchmark wajib
    dummy_oof = np.zeros_like(y, dtype=float)
    dummy_fold_rmses = []
    for tr_idx, va_idx in outer_cv.split(X, y, groups):
        pipe = Pipeline([("prep", clone(preprocessor)), ("model", DummyRegressor(strategy="mean"))])
        pipe.fit(X.iloc[tr_idx], y[tr_idx])
        pred = _safe_clip(pipe.predict(X.iloc[va_idx]), clip_bounds)
        dummy_oof[va_idx] = pred
        dummy_fold_rmses.append(float(np.sqrt(mean_squared_error(y[va_idx], pred))))

    oof_preds_by_model["Dummy (Mean)"] = dummy_oof
    summary_rows.append({
        "Task": task_name,
        "Model": "Dummy (Mean)",
        "CV_Strategy": cv_label,
        "N_Samples": len(y),
        "N_Studies": n_studies,
        "CV_Folds": cv_folds,
        "OOF_R2": round(float(r2_score(y, dummy_oof)), 4),
        "OOF_RMSE": round(float(np.sqrt(mean_squared_error(y, dummy_oof))), 4),
        "OOF_MAE": round(float(mean_absolute_error(y, dummy_oof)), 4),
        "Fold_RMSE_Mean_Std": f"{np.mean(dummy_fold_rmses):.3f} ± {np.std(dummy_fold_rmses):.3f}",
        "Sample_Best_Params": "{}",
    })

    for model_name, (base_model, raw_grid) in get_candidate_specs().items():
        oof_pred = np.zeros_like(y, dtype=float)
        fold_rmses = []
        fold_best_params = []

        for tr_idx, va_idx in outer_cv.split(X, y, groups):
            X_tr, y_tr, g_tr = X.iloc[tr_idx], y[tr_idx], groups[tr_idx]
            X_va = X.iloc[va_idx]

            n_tr_studies = int(pd.Series(g_tr).nunique())
            inner_splits = min(3, n_tr_studies)
            inner_cv = GroupKFold(n_splits=inner_splits)

            est, param_grid = _wrap_estimator_and_grid(base_model, raw_grid, log1p_ttr=log1p_ttr)
            pipe = Pipeline([("prep", clone(preprocessor)), ("model", est)])

            n_iter = min(n_iter_search, _grid_size(param_grid))
            search = RandomizedSearchCV(
                estimator=pipe,
                param_distributions=param_grid,
                n_iter=n_iter,
                cv=inner_cv,
                scoring="neg_root_mean_squared_error",
                random_state=RANDOM_STATE,
                n_jobs=2,
                refit=True,
                error_score="raise",
            )
            with joblib.parallel_backend("threading", n_jobs=2):
                search.fit(X_tr, y_tr, groups=g_tr)
            pred = _safe_clip(search.best_estimator_.predict(X_va), clip_bounds)
            oof_pred[va_idx] = pred
            fold_rmses.append(float(np.sqrt(mean_squared_error(y[va_idx], pred))))
            fold_best_params.append(search.best_params_)

        oof_preds_by_model[model_name] = oof_pred
        oof_rmse = float(np.sqrt(mean_squared_error(y, oof_pred)))
        oof_mae = float(mean_absolute_error(y, oof_pred))
        oof_r2 = float(r2_score(y, oof_pred))
        print(f"    [{task_name}] {model_name:14s} -> OOF R2={oof_r2:+.4f}, RMSE={oof_rmse:.4f}, MAE={oof_mae:.4f}", flush=True)

        summary_rows.append({
            "Task": task_name,
            "Model": model_name,
            "CV_Strategy": cv_label,
            "N_Samples": len(y),
            "N_Studies": n_studies,
            "CV_Folds": cv_folds,
            "OOF_R2": round(oof_r2, 4),
            "OOF_RMSE": round(oof_rmse, 4),
            "OOF_MAE": round(oof_mae, 4),
            "Fold_RMSE_Mean_Std": f"{np.mean(fold_rmses):.3f} ± {np.std(fold_rmses):.3f}",
            "Sample_Best_Params": json.dumps(fold_best_params[0]),
        })

        err_df = pd.DataFrame({"Study_ID": groups, "y_true": y, "y_pred": oof_pred})
        for sid, grp in err_df.groupby("Study_ID"):
            study_error_rows.append({
                "Task": task_name,
                "Model": model_name,
                "Study_ID": sid,
                "N_Study": len(grp),
                "Mean_Actual": round(float(grp["y_true"].mean()), 4),
                "Mean_Pred": round(float(grp["y_pred"].mean()), 4),
                "Study_RMSE": round(float(np.sqrt(mean_squared_error(grp["y_true"], grp["y_pred"]))), 4),
                "Study_MAE": round(float(mean_absolute_error(grp["y_true"], grp["y_pred"])), 4),
                "Mean_Bias": round(float((grp["y_pred"] - grp["y_true"]).mean()), 4),
            })

    return pd.DataFrame(summary_rows), pd.DataFrame(study_error_rows), oof_preds_by_model, y, groups


# =============================================================================
# 4. EVALUASI SEKUNDER INTERPOLASI SELEKTIVITAS (KNOWN MATERIAL ONLY)
# =============================================================================
def evaluate_selectivity_interpolation(
    df: pd.DataFrame,
    target_col: str,
    num_cols: list[str],
    cat_cols: list[str],
    forbidden_cols: set[str],
    task_name: str,
    n_iter_search: int = 15,
) -> pd.DataFrame:
    """Evaluasi sekunder condition-interpolation pada material dikenal (StratifiedKFold by Study_ID)."""
    X, y, groups, n_studies = _prepare_task_data(
        df, target_col, num_cols, cat_cols, forbidden_cols, task_name, log10_target=True
    )
    outer_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    preprocessor = build_preprocessor(num_cols, cat_cols)

    rows = []

    # Dummy baseline dalam skema yang sama
    dummy_oof = np.zeros_like(y, dtype=float)
    dummy_fold_rmses = []
    for tr_idx, va_idx in outer_skf.split(X, groups):
        pipe = Pipeline([("prep", clone(preprocessor)), ("model", DummyRegressor(strategy="mean"))])
        pipe.fit(X.iloc[tr_idx], y[tr_idx])
        pred = pipe.predict(X.iloc[va_idx])
        dummy_oof[va_idx] = pred
        dummy_fold_rmses.append(float(np.sqrt(mean_squared_error(y[va_idx], pred))))

    rows.append({
        "Regime": "[INTERPOLATION ONLY — KNOWN MATERIAL]",
        "Task": f"{task_name} [INTERPOLATION ONLY — KNOWN MATERIAL]",
        "Model": "Dummy (Mean)",
        "CV_Strategy": "StratifiedKFold(5, by Study_ID)",
        "N_Samples": len(y),
        "N_Studies": n_studies,
        "OOF_R2": round(float(r2_score(y, dummy_oof)), 4),
        "OOF_RMSE": round(float(np.sqrt(mean_squared_error(y, dummy_oof))), 4),
        "OOF_MAE": round(float(mean_absolute_error(y, dummy_oof)), 4),
        "Fold_RMSE_Mean_Std": f"{np.mean(dummy_fold_rmses):.3f} ± {np.std(dummy_fold_rmses):.3f}",
    })

    for model_name, (base_model, raw_grid) in get_candidate_specs().items():
        oof_pred = np.zeros_like(y, dtype=float)
        fold_rmses = []

        for tr_idx, va_idx in outer_skf.split(X, groups):
            X_tr, y_tr, g_tr = X.iloc[tr_idx], y[tr_idx], groups[tr_idx]
            X_va = X.iloc[va_idx]

            inner_skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
            inner_splits = list(inner_skf.split(X_tr, g_tr))

            est, param_grid = _wrap_estimator_and_grid(base_model, raw_grid, log1p_ttr=False)
            pipe = Pipeline([("prep", clone(preprocessor)), ("model", est)])
            n_iter = min(n_iter_search, _grid_size(param_grid))
            search = RandomizedSearchCV(
                estimator=pipe,
                param_distributions=param_grid,
                n_iter=n_iter,
                cv=inner_splits,
                scoring="neg_root_mean_squared_error",
                random_state=RANDOM_STATE,
                n_jobs=2,
                refit=True,
                error_score="raise",
            )
            with joblib.parallel_backend("threading", n_jobs=2):
                search.fit(X_tr, y_tr)
            pred = search.best_estimator_.predict(X_va)
            oof_pred[va_idx] = pred
            fold_rmses.append(float(np.sqrt(mean_squared_error(y[va_idx], pred))))

        rows.append({
            "Regime": "[INTERPOLATION ONLY — KNOWN MATERIAL]",
            "Task": f"{task_name} [INTERPOLATION ONLY — KNOWN MATERIAL]",
            "Model": model_name,
            "CV_Strategy": "StratifiedKFold(5, by Study_ID)",
            "N_Samples": len(y),
            "N_Studies": n_studies,
            "OOF_R2": round(float(r2_score(y, oof_pred)), 4),
            "OOF_RMSE": round(float(np.sqrt(mean_squared_error(y, oof_pred))), 4),
            "OOF_MAE": round(float(mean_absolute_error(y, oof_pred)), 4),
            "Fold_RMSE_Mean_Std": f"{np.mean(fold_rmses):.3f} ± {np.std(fold_rmses):.3f}",
        })

    return pd.DataFrame(rows)


# =============================================================================
# 5. REFIT MODEL TERBAIK, PERSISTENSI (.joblib + metadata.json), & PARITY PLOT
# =============================================================================
def compute_domain_bounds(
    X: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
) -> dict:
    """Hitung batas empiris fitur (global dan per kelompok utama) untuk applicability domain."""
    num_bounds = {}
    for col in num_cols:
        s = X[col].dropna()
        num_bounds[col] = {
            "min": float(s.min()),
            "p05": float(s.quantile(0.05)),
            "median": float(s.median()),
            "p95": float(s.quantile(0.95)),
            "max": float(s.max()),
        }
    cat_values = {col: sorted(X[col].dropna().astype(str).unique().tolist()) for col in cat_cols}
    return {"numeric": num_bounds, "categorical": cat_values}


def refit_and_save_best_model(
    df: pd.DataFrame,
    target_col: str,
    num_cols: list[str],
    cat_cols: list[str],
    forbidden_cols: set[str],
    task_name: str,
    winner_row: pd.Series,
    log10_target: bool,
    log1p_ttr: bool,
    clip_bounds: tuple | None,
    save_path: Path,
    n_iter_refit: int = 15,
) -> dict:
    """Tune pada full dataset menggunakan GroupKFold dan refit pipeline pemenang."""
    X, y, groups, n_studies = _prepare_task_data(
        df, target_col, num_cols, cat_cols, forbidden_cols, task_name, log10_target=log10_target
    )

    if n_studies <= 5:
        cv = LeaveOneGroupOut()
        cv_label = "LeaveOneGroupOut"
    else:
        cv = GroupKFold(n_splits=min(5, n_studies))
        cv_label = f"GroupKFold({min(5, n_studies)})"

    model_name = str(winner_row["Model"])
    base_model, raw_grid = get_candidate_specs()[model_name]
    est, param_grid = _wrap_estimator_and_grid(base_model, raw_grid, log1p_ttr=log1p_ttr)
    pipe = Pipeline([("prep", build_preprocessor(num_cols, cat_cols)), ("model", est)])

    n_iter = min(n_iter_refit, _grid_size(param_grid))
    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_grid,
        n_iter=n_iter,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        random_state=RANDOM_STATE,
        n_jobs=2,
        refit=True,
        error_score="raise",
    )
    with joblib.parallel_backend("threading", n_jobs=2):
        search.fit(X, y, groups=groups)
    best_pipe = search.best_estimator_

    joblib.dump(best_pipe, save_path)

    feature_names_out = best_pipe.named_steps["prep"].get_feature_names_out().tolist()
    if log10_target:
        target_transform = "log10"
    elif log1p_ttr:
        target_transform = "log1p_expm1"
    else:
        target_transform = "none"

    metadata = {
        "task_name": task_name,
        "raw_target_column": target_col,
        "model_file": save_path.name,
        "best_model_name": model_name,
        "cv_strategy": cv_label,
        "n_samples": int(len(y)),
        "n_studies": int(n_studies),
        "numeric_features": num_cols,
        "categorical_features": cat_cols,
        "transformed_feature_names": feature_names_out,
        "target_transform": target_transform,
        "clip_bounds": list(clip_bounds) if clip_bounds is not None else None,
        "oof_metrics": {
            "OOF_R2": float(winner_row["OOF_R2"]),
            "OOF_RMSE": float(winner_row["OOF_RMSE"]),
            "OOF_MAE": float(winner_row["OOF_MAE"]),
            "Fold_RMSE_Mean_Std": str(winner_row["Fold_RMSE_Mean_Std"]),
        },
        "full_refit_cv_best_rmse": round(float(-search.best_score_), 4),
        "refit_best_params": {k: (int(v) if isinstance(v, np.integer) else float(v) if isinstance(v, np.floating) else v) for k, v in search.best_params_.items()},
        "domain_bounds": compute_domain_bounds(X, num_cols, cat_cols),
    }
    return metadata


def plot_parity(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    task_label: str,
    model_name: str,
    cv_label: str,
    r2_val: float,
    rmse_val: float,
    mae_val: float,
    out_path: Path,
) -> None:
    """Buat parity plot Actual vs OOF Predicted diwarnai per Study_ID."""
    plot_df = pd.DataFrame({
        "Actual": y_true,
        "OOF_Predicted": y_pred,
        "Study_ID": groups,
    })
    unique_studies = sorted(plot_df["Study_ID"].unique())
    palette = sns.color_palette("tab20", n_colors=max(len(unique_studies), 3))

    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    sns.scatterplot(
        data=plot_df,
        x="Actual",
        y="OOF_Predicted",
        hue="Study_ID",
        hue_order=unique_studies,
        palette=palette[: len(unique_studies)],
        s=55,
        alpha=0.88,
        edgecolor="black",
        linewidth=0.4,
        ax=ax,
    )

    all_vals = np.concatenate([y_true, y_pred])
    vmin, vmax = float(np.min(all_vals)), float(np.max(all_vals))
    pad = max((vmax - vmin) * 0.06, 0.25)
    lims = (vmin - pad, vmax + pad)
    ax.plot(lims, lims, "--", color="#1a202c", linewidth=1.4, label="Ideal (y = x)")
    ax.set_xlim(lims)
    ax.set_ylim(lims)

    ax.set_title(f"Parity Plot — {task_label}\nBest Tuned Model: {model_name} ({cv_label})", fontsize=11, fontweight="bold")
    ax.set_xlabel(f"Actual {task_label}", fontsize=10)
    ax.set_ylabel(f"OOF Predicted {task_label}", fontsize=10)

    stats_text = (
        f"OOF R²   = {r2_val:.4f}\n"
        f"OOF RMSE = {rmse_val:.4f}\n"
        f"OOF MAE  = {mae_val:.4f}\n"
        f"N = {len(y_true)} ({len(unique_studies)} studies)"
    )
    ax.text(
        0.03, 0.97, stats_text,
        transform=ax.transAxes,
        va="top", ha="left",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#cbd5e0", alpha=0.92),
    )

    ax.legend(title="Study_ID", bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8, title_fontsize=8.5)
    ax.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 6. PERBANDINGAN TERHADAP BASELINE TAHAP 2
# =============================================================================
def attach_baseline_comparison(tuned_df: pd.DataFrame, baseline_path: Path) -> pd.DataFrame:
    """Gabungkan metrik baseline Tahap 2 dan hitung delta perbaikan OOF."""
    if not baseline_path.exists():
        return tuned_df

    base = pd.read_csv(baseline_path).copy()
    # Normalisasi nama model agar Ridge (alpha=10) & SVR (RBF) selaras dengan Ridge & SVR
    model_alias = {
        "Ridge (alpha=10)": "Ridge",
        "SVR (RBF)": "SVR",
    }
    base["Model_Norm"] = base["Model"].replace(model_alias)
    base_sub = base[["Task", "Model_Norm", "OOF_R2", "OOF_RMSE", "OOF_MAE"]].rename(
        columns={
            "Model_Norm": "Model",
            "OOF_R2": "Base_OOF_R2",
            "OOF_RMSE": "Base_OOF_RMSE",
            "OOF_MAE": "Base_OOF_MAE",
        }
    )

    merged = tuned_df.merge(base_sub, on=["Task", "Model"], how="left")
    merged["Delta_OOF_R2"] = (merged["OOF_R2"] - merged["Base_OOF_R2"]).round(4)
    merged["Delta_OOF_RMSE"] = (merged["OOF_RMSE"] - merged["Base_OOF_RMSE"]).round(4)
    merged["Delta_OOF_MAE"] = (merged["OOF_MAE"] - merged["Base_OOF_MAE"]).round(4)
    return merged


# =============================================================================
# 7. MAIN EXECUTION
# =============================================================================
def main() -> None:
    ads_clean = load_clean_csv(CLEAN_DIR / "adsorption_clean.csv")
    sel_clean = load_clean_csv(CLEAN_DIR / "selectivity_clean.csv")
    des_clean = load_clean_csv(CLEAN_DIR / "desorption_clean.csv")

    common_id_cols = {
        "Study_ID", "Author", "Year", "DOI", "Source_Location", "Adsorbent",
        "Notes", "Target_Ion", "Kd_Unit_Definition", "Selectivity_Definition",
    }
    ads_forbidden = common_id_cols | {
        "Tb_Removal_pct", "Tb_Capacity_mgg", "Eu_Removal_pct", "Y_Removal_pct",
        "La_Removal_pct", "Ce_Removal_pct", "Eu_Capacity_mgg", "Tb_Kd", "Tb_Selectivity",
    }
    sel_forbidden = common_id_cols | {
        "Kd_Tb", "Kd_Eu", "Kd_Y", "Kd_La", "Kd_Ce",
        "Alpha_Tb_Eu", "Alpha_Tb_Y", "Alpha_Tb_La", "Alpha_Tb_Ce",
    }
    des_forbidden = common_id_cols | {
        "Tb_Desorption_Efficiency_pct", "Tb_Eluted_mgL", "Co_Eluted_Eu_pct",
        "Co_Eluted_Other_REE", "Retention_After_Cycles_pct", "Regeneration_Cycles",
        "Eluent_Original_Unit",
    }

    ads_num = [
        "Effective_pH", "Acid_Molarity_M", "Is_Strong_Acid_Medium",
        "Temperature_C", "Log10_Contact_Time_min", "Log10_Adsorbent_Dose_gL",
        "Log10_Initial_Tb_mgL", "Log10_Tb_Loading_Ceiling",
        "Is_Multicomponent", "Is_Real_Leachate", "Log1p_REE_Competition_Ratio",
        "Log10_Particle_Size_um",
        "Has_Carboxyl", "Has_Hydroxyl", "Has_Amine_Nitrogen",
        "Has_Phosphorus", "Has_Ether_Carbonyl_Ligand", "Has_Metal_Oxide_Site",
    ]
    ads_cat = ["Adsorbent_Type", "FG_Family", "Acid_Type"]

    sel_num = [
        "Effective_pH", "Acid_Molarity_M", "Is_Strong_Acid_Medium",
        "Temperature_C", "Log10_Contact_Time_min", "Log10_Adsorbent_Dose_gL",
        "Log10_Initial_Tb_mgL", "Log10_Tb_Loading_Ceiling",
        "Is_Real_Leachate", "Log1p_REE_Competition_Ratio",
        "Has_Carboxyl", "Has_Hydroxyl", "Has_Amine_Nitrogen",
        "Has_Phosphorus", "Has_Ether_Carbonyl_Ligand", "Has_Metal_Oxide_Site",
    ]
    sel_cat = ["Adsorbent_Type", "FG_Family", "Acid_Type"]

    des_num = [
        "Log10_Loaded_Tb_mgg", "Log10_Eluent_Conc_molL", "Elution_Temperature_C",
        "Log10_Elution_Time_min", "Adsorbent_Dose_gL", "Total_Loaded_Tb_in_System_mgL",
        "Is_Real_Leachate", "Is_Strong_Mineral_Acid_Eluent",
        "Has_Carboxyl", "Has_Hydroxyl", "Has_Amine_Nitrogen", "Has_Metal_Oxide_Site",
    ]
    des_cat = ["Adsorbent_Type", "FG_Family", "Eluent_Category"]

    # 6 konfigurasi evaluasi (Tb_Capacity_mgg dievaluasi pada skala asli & log1p/expm1)
    eval_specs = [
        {
            "domain_dir": ADS_MODEL_DIR,
            "df": ads_clean,
            "target_col": "Tb_Removal_pct",
            "num_cols": ads_num,
            "cat_cols": ads_cat,
            "forbidden": ads_forbidden,
            "task_name": "1a_Tb_Removal_pct",
            "log10_target": False,
            "log1p_ttr": False,
            "clip_bounds": (0.0, 100.0),
        },
        {
            "domain_dir": ADS_MODEL_DIR,
            "df": ads_clean,
            "target_col": "Tb_Capacity_mgg",
            "num_cols": ads_num,
            "cat_cols": ads_cat,
            "forbidden": ads_forbidden,
            "task_name": "1b_Tb_Capacity_mgg",
            "log10_target": False,
            "log1p_ttr": False,
            "clip_bounds": (0.0, None),
        },
        {
            "domain_dir": ADS_MODEL_DIR,
            "df": ads_clean,
            "target_col": "Tb_Capacity_mgg",
            "num_cols": ads_num,
            "cat_cols": ads_cat,
            "forbidden": ads_forbidden,
            "task_name": "1b_Tb_Capacity_mgg_logTTR",
            "log10_target": False,
            "log1p_ttr": True,
            "clip_bounds": (0.0, None),
        },
        {
            "domain_dir": SEL_MODEL_DIR,
            "df": sel_clean,
            "target_col": "Alpha_Tb_Eu",
            "num_cols": sel_num,
            "cat_cols": sel_cat,
            "forbidden": sel_forbidden,
            "task_name": "2a_log10_Alpha_Tb_Eu",
            "log10_target": True,
            "log1p_ttr": False,
            "clip_bounds": None,
        },
        {
            "domain_dir": SEL_MODEL_DIR,
            "df": sel_clean,
            "target_col": "Alpha_Tb_La",
            "num_cols": sel_num,
            "cat_cols": sel_cat,
            "forbidden": sel_forbidden,
            "task_name": "2b_log10_Alpha_Tb_La",
            "log10_target": True,
            "log1p_ttr": False,
            "clip_bounds": None,
        },
        {
            "domain_dir": DES_MODEL_DIR,
            "df": des_clean,
            "target_col": "Tb_Desorption_Efficiency_pct",
            "num_cols": des_num,
            "cat_cols": des_cat,
            "forbidden": des_forbidden,
            "task_name": "3_Tb_Desorption_pct",
            "log10_target": False,
            "log1p_ttr": False,
            "clip_bounds": (0.0, 100.0),
        },
    ]

    all_metrics = []
    all_study_errs = []
    oof_store: dict[str, dict] = {}
    domain_metrics: dict[Path, list[pd.DataFrame]] = {
        ADS_MODEL_DIR: [],
        SEL_MODEL_DIR: [],
        DES_MODEL_DIR: [],
    }

    print("=== [TAHAP 3] MEMULAI NESTED GROUPKFOLD TUNING ===")
    for spec in eval_specs:
        print(f" -> Tuning task: {spec['task_name']} ...")
        m_df, s_df, oof_dict, y_true, groups = evaluate_nested_groupkfold(
            df=spec["df"],
            target_col=spec["target_col"],
            num_cols=spec["num_cols"],
            cat_cols=spec["cat_cols"],
            forbidden_cols=spec["forbidden"],
            task_name=spec["task_name"],
            log10_target=spec["log10_target"],
            log1p_ttr=spec["log1p_ttr"],
            clip_bounds=spec["clip_bounds"],
            n_iter_search=15,
        )
        all_metrics.append(m_df)
        all_study_errs.append(s_df)
        domain_metrics[spec["domain_dir"]].append(m_df)
        oof_store[spec["task_name"]] = {
            "spec": spec,
            "metrics_df": m_df,
            "oof_dict": oof_dict,
            "y_true": y_true,
            "groups": groups,
        }

    tuned_metrics_df = pd.concat(all_metrics, ignore_index=True)
    tuned_metrics_df = attach_baseline_comparison(
        tuned_metrics_df, MODEL_DIR / "baseline_metrics_groupkfold.csv"
    )
    tuned_study_err_df = pd.concat(all_study_errs, ignore_index=True)

    tuned_metrics_df.to_csv(MODEL_DIR / "tuned_metrics_groupkfold.csv", index=False)
    tuned_study_err_df.to_csv(MODEL_DIR / "tuned_per_study_errors.csv", index=False)

    for sub_dir, dfs in domain_metrics.items():
        sub_df = attach_baseline_comparison(
            pd.concat(dfs, ignore_index=True),
            MODEL_DIR / "baseline_metrics_groupkfold.csv",
        )
        sub_df.to_csv(sub_dir / "tuned_metrics.csv", index=False)

    # Evaluasi sekunder khusus Selectivity: Known-Material Interpolation
    print("\n -> Evaluasi sekunder Selectivity [INTERPOLATION ONLY — KNOWN MATERIAL] ...")
    interp_eu = evaluate_selectivity_interpolation(
        sel_clean, "Alpha_Tb_Eu", sel_num, sel_cat, sel_forbidden, "2a_log10_Alpha_Tb_Eu", n_iter_search=15
    )
    interp_la = evaluate_selectivity_interpolation(
        sel_clean, "Alpha_Tb_La", sel_num, sel_cat, sel_forbidden, "2b_log10_Alpha_Tb_La", n_iter_search=15
    )
    interp_df = pd.concat([interp_eu, interp_la], ignore_index=True)
    interp_df.to_csv(SEL_MODEL_DIR / "interpolation_metrics_known_material.csv", index=False)

    # Pilih pemenang tiap dari 5 task utama, refit full data, simpan .joblib + metadata, & plot parity
    def _pick_best_row(task_names: list[str]) -> tuple[str, pd.Series]:
        cand_rows = []
        for tname in task_names:
            mdf = oof_store[tname]["metrics_df"]
            non_dummy = mdf[mdf["Model"] != "Dummy (Mean)"].copy()
            best_idx = non_dummy["OOF_RMSE"].idxmin()
            cand_rows.append((tname, non_dummy.loc[best_idx]))
        cand_rows.sort(key=lambda pair: float(pair[1]["OOF_RMSE"]))
        return cand_rows[0]

    persist_targets = [
        {
            "candidate_tasks": ["1a_Tb_Removal_pct"],
            "save_path": ADS_MODEL_DIR / "tb_removal_model.joblib",
            "parity_path": VIZ_DIR / "parity_1a_tb_removal_pct.png",
            "display_label": "Tb Removal (%)",
        },
        {
            "candidate_tasks": ["1b_Tb_Capacity_mgg", "1b_Tb_Capacity_mgg_logTTR"],
            "save_path": ADS_MODEL_DIR / "tb_capacity_model.joblib",
            "parity_path": VIZ_DIR / "parity_1b_tb_capacity_mgg.png",
            "display_label": "Tb Capacity (mg/g)",
        },
        {
            "candidate_tasks": ["2a_log10_Alpha_Tb_Eu"],
            "save_path": SEL_MODEL_DIR / "log10_alpha_tb_eu_model.joblib",
            "parity_path": VIZ_DIR / "parity_2a_log10_alpha_tb_eu.png",
            "display_label": "log10(Alpha Tb/Eu)",
        },
        {
            "candidate_tasks": ["2b_log10_Alpha_Tb_La"],
            "save_path": SEL_MODEL_DIR / "log10_alpha_tb_la_model.joblib",
            "parity_path": VIZ_DIR / "parity_2b_log10_alpha_tb_la.png",
            "display_label": "log10(Alpha Tb/La)",
        },
        {
            "candidate_tasks": ["3_Tb_Desorption_pct"],
            "save_path": DES_MODEL_DIR / "tb_desorption_model.joblib",
            "parity_path": VIZ_DIR / "parity_3_tb_desorption_pct.png",
            "display_label": "Tb Desorption Efficiency (%)",
        },
    ]

    metadata_by_dir: dict[Path, dict] = {
        ADS_MODEL_DIR: {},
        SEL_MODEL_DIR: {},
        DES_MODEL_DIR: {},
    }
    winner_summary = []

    print("\n=== [TAHAP 3] REFIT & PERSISTENSI MODEL TERBAIK ===")
    for item in persist_targets:
        win_task, win_row = _pick_best_row(item["candidate_tasks"])
        bundle = oof_store[win_task]
        spec = bundle["spec"]
        win_model = str(win_row["Model"])
        y_true = bundle["y_true"]
        y_pred = bundle["oof_dict"][win_model]
        groups = bundle["groups"]

        meta = refit_and_save_best_model(
            df=spec["df"],
            target_col=spec["target_col"],
            num_cols=spec["num_cols"],
            cat_cols=spec["cat_cols"],
            forbidden_cols=spec["forbidden"],
            task_name=win_task,
            winner_row=win_row,
            log10_target=spec["log10_target"],
            log1p_ttr=spec["log1p_ttr"],
            clip_bounds=spec["clip_bounds"],
            save_path=item["save_path"],
            n_iter_refit=15,
        )
        meta["display_label"] = item["display_label"]

        # Simpan metadata per file & agregat per folder model_metadata.json
        per_model_meta_path = item["save_path"].with_name(f"{item['save_path'].stem}_metadata.json")
        per_model_meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        metadata_by_dir[spec["domain_dir"]][item["save_path"].stem] = meta

        plot_parity(
            y_true=y_true,
            y_pred=y_pred,
            groups=groups,
            task_label=item["display_label"],
            model_name=f"{win_model} ({win_task})",
            cv_label=str(win_row["CV_Strategy"]),
            r2_val=float(win_row["OOF_R2"]),
            rmse_val=float(win_row["OOF_RMSE"]),
            mae_val=float(win_row["OOF_MAE"]),
            out_path=item["parity_path"],
        )

        winner_summary.append({
            "Target_Label": item["display_label"],
            "Selected_Task": win_task,
            "Best_Model": win_model,
            "CV_Strategy": win_row["CV_Strategy"],
            "OOF_R2": win_row["OOF_R2"],
            "OOF_RMSE": win_row["OOF_RMSE"],
            "OOF_MAE": win_row["OOF_MAE"],
            "Model_File": str(item["save_path"].relative_to(ROOT_DIR)),
        })

    for folder, meta_dict in metadata_by_dir.items():
        (folder / "model_metadata.json").write_text(json.dumps(meta_dict, indent=2), encoding="utf-8")

    print("\n=== [RINGKASAN PEMENANG TAHAP 3] ===")
    print(pd.DataFrame(winner_summary).to_string(index=False))

    print("\n=== [SELECTIVITY — INTERPOLATION ONLY — KNOWN MATERIAL] ===")
    print(interp_df.to_string(index=False))
    print("\n[OK] Tahap 3 selesai. Artefak tersimpan di 04_Model/ dan 06_Visualization/.")


if __name__ == "__main__":
    main()
