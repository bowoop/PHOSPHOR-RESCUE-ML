"""
PHOSPHOR-RESCUE-ML — Tahap 4 Pipeline
Explainable AI (SHAP + Permutation Importance) & Constrained Applicability-Domain
Operating Condition Optimization (Adsorpsi, Selektivitas, Desorpsi).
"""

import json
import os
import sys
import tempfile
import warnings
from pathlib import Path

# Konfigurasi lingkungan aman sebelum import matplotlib/sklearn/shap
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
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
import shap

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

ROOT_DIR = Path(__file__).resolve().parent
CLEAN_DIR = ROOT_DIR / "03_Clean_Data"
MODEL_DIR = ROOT_DIR / "04_Model"
ADS_MODEL_DIR = MODEL_DIR / "adsorption_model"
SEL_MODEL_DIR = MODEL_DIR / "selectivity_model"
DES_MODEL_DIR = MODEL_DIR / "desorption_model"
OPT_DIR = ROOT_DIR / "05_Optimization"
VIZ_DIR = ROOT_DIR / "06_Visualization"

for folder in (OPT_DIR, VIZ_DIR):
    folder.mkdir(parents=True, exist_ok=True)

TREE_CLASSES = (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    XGBRegressor,
    LGBMRegressor,
    CatBoostRegressor,
)


def load_clean_csv(path: Path) -> pd.DataFrame:
    """Muat dataset bersih sambil memulihkan kategori literal 'None' pada Acid_Type."""
    df = pd.read_csv(path)
    if "Acid_Type" in df.columns:
        df["Acid_Type"] = df["Acid_Type"].fillna("None")
    return df


def load_model_bundle(model_path: Path) -> tuple[object, dict]:
    """Muat pipeline .joblib terlatih beserta metadata JSON-nya."""
    pipe = joblib.load(model_path)
    meta_path = model_path.with_name(f"{model_path.stem}_metadata.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return pipe, meta


def predict_with_clip(pipe: object, X: pd.DataFrame, clip_bounds: list | None) -> np.ndarray:
    pred = np.asarray(pipe.predict(X), dtype=float)
    if clip_bounds is not None:
        pred = np.clip(pred, clip_bounds[0], clip_bounds[1])
    return pred


# =============================================================================
# 1. EXPLAINABLE AI (SHAP & PERMUTATION IMPORTANCE) -> 05_Optimization & 06_Visualization
# =============================================================================
def build_display_dataframe(pipe: object, X_raw: pd.DataFrame, meta: dict) -> tuple[np.ndarray, pd.DataFrame, list[str]]:
    """Transformasikan X untuk model dan siapkan X_display bersatuan fisik untuk plot SHAP."""
    prep = pipe.named_steps["prep"]
    num_cols = meta["numeric_features"]
    X_trans = np.asarray(prep.transform(X_raw), dtype=float)
    feat_names = prep.get_feature_names_out().tolist()

    X_display = pd.DataFrame(X_trans.copy(), columns=feat_names, index=X_raw.index)
    # Ganti fitur numerik terstandarisasi pada X_display ke nilai fisik terimputasi agar sumbu X plot bermakna
    num_imputer = prep.named_transformers_["num"].named_steps["imputer"]
    X_num_imputed = np.asarray(num_imputer.transform(X_raw[num_cols]), dtype=float)
    for idx, col in enumerate(num_cols):
        if col in X_display.columns:
            X_display[col] = X_num_imputed[:, idx]
    return X_trans, X_display, feat_names


def compute_shap_for_task(
    pipe: object,
    meta: dict,
    df: pd.DataFrame,
    task_slug: str,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Hitung SHAP values, simpan plot beeswarm, bar, dan 3 dependence plot."""
    target_col = meta["raw_target_column"]
    num_cols = meta["numeric_features"]
    cat_cols = meta["categorical_features"]
    t_transform = meta["target_transform"]

    sub = df[df[target_col].notna()].copy()
    if t_transform == "log10":
        sub = sub[sub[target_col] > 0].copy()
        y_eval = np.log10(sub[target_col].values.astype(float))
    else:
        y_eval = sub[target_col].values.astype(float)

    X_raw = sub[num_cols + cat_cols].copy()
    X_trans, X_display, feat_names = build_display_dataframe(pipe, X_raw, meta)

    model_step = pipe.named_steps["model"]
    if isinstance(model_step, TransformedTargetRegressor):
        underlying_est = model_step.regressor_
        is_tree = isinstance(underlying_est, TREE_CLASSES)
    else:
        underlying_est = model_step
        is_tree = isinstance(underlying_est, TREE_CLASSES)

    perm_df = None
    if is_tree:
        explainer_type = "TreeExplainer"
        shap_space = "log1p_target" if isinstance(model_step, TransformedTargetRegressor) else (
            "log10_Alpha" if t_transform == "log10" else "original_target"
        )
        explainer = shap.TreeExplainer(underlying_est)
        shap_values = np.asarray(explainer.shap_values(X_trans), dtype=float)
    else:
        explainer_type = "KernelExplainer + PermutationImportance"
        shap_space = "log10_Alpha" if t_transform == "log10" else "original_target"
        n_bg = min(25, len(X_trans))
        background = shap.kmeans(X_trans, n_bg)
        predict_fn = model_step.predict
        explainer = shap.KernelExplainer(predict_fn, background)
        shap_values = np.asarray(explainer.shap_values(X_trans, nsamples=200, silent=True), dtype=float)

        perm = permutation_importance(
            pipe,
            X_raw,
            y_eval,
            scoring="neg_root_mean_squared_error",
            n_repeats=25,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
        perm_df = pd.DataFrame({
            "Task": meta["task_name"],
            "Display_Label": meta["display_label"],
            "Best_Model": meta["best_model_name"],
            "Raw_Feature": num_cols + cat_cols,
            "Perm_Importance_Mean_RMSE_Drop": np.round(perm.importances_mean, 5),
            "Perm_Importance_Std": np.round(perm.importances_std, 5),
        }).sort_values("Perm_Importance_Mean_RMSE_Drop", ascending=False).reset_index(drop=True)
        perm_df["Rank"] = perm_df.index + 1

    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 0]

    mean_abs = np.mean(np.abs(shap_values), axis=0)
    mean_signed = np.mean(shap_values, axis=0)
    imp_df = pd.DataFrame({
        "Task": meta["task_name"],
        "Display_Label": meta["display_label"],
        "Best_Model": meta["best_model_name"],
        "Explainer": explainer_type,
        "SHAP_Space": shap_space,
        "Feature": feat_names,
        "Mean_Abs_SHAP": np.round(mean_abs, 6),
        "Mean_Signed_SHAP": np.round(mean_signed, 6),
    }).sort_values("Mean_Abs_SHAP", ascending=False).reset_index(drop=True)
    imp_df["Rank"] = imp_df.index + 1

    # 1. Beeswarm summary plot
    plt.close("all")
    plt.figure(figsize=(9, 6))
    shap.summary_plot(
        shap_values,
        X_display,
        feature_names=feat_names,
        max_display=min(15, len(feat_names)),
        show=False,
    )
    plt.title(
        f"SHAP Summary (Beeswarm) — {meta['display_label']}\nModel: {meta['best_model_name']} ({explainer_type})",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(VIZ_DIR / f"shap_summary_{task_slug}.png", dpi=180, bbox_inches="tight")
    plt.close("all")

    # 2. Bar plot
    plt.figure(figsize=(8.5, 5.5))
    shap.summary_plot(
        shap_values,
        X_display,
        feature_names=feat_names,
        plot_type="bar",
        max_display=min(15, len(feat_names)),
        show=False,
    )
    plt.title(
        f"SHAP Feature Importance — {meta['display_label']}\nModel: {meta['best_model_name']} ({explainer_type})",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(VIZ_DIR / f"shap_bar_{task_slug}.png", dpi=180, bbox_inches="tight")
    plt.close("all")

    # 3. Dependence plot untuk 3 fitur fisikokimia paling dominan
    phys_cont = [
        f for f in imp_df["Feature"].tolist()
        if f in num_cols and X_display[f].nunique() >= 3
    ]
    if len(phys_cont) < 3:
        extra = [
            f for f in imp_df["Feature"].tolist()
            if f not in phys_cont and X_display[f].nunique() >= 2
        ]
        phys_cont = (phys_cont + extra)[:3]
    top3_feats = phys_cont[:3]

    fig, axes = plt.subplots(1, len(top3_feats), figsize=(5.5 * len(top3_feats), 4.5))
    if len(top3_feats) == 1:
        axes = [axes]
    for ax, feat in zip(axes, top3_feats):
        try:
            shap.dependence_plot(
                feat,
                shap_values,
                X_display,
                interaction_index="auto",
                ax=ax,
                show=False,
            )
        except Exception:
            shap.dependence_plot(
                feat,
                shap_values,
                X_display,
                interaction_index=None,
                ax=ax,
                show=False,
            )
        ax.set_title(f"{feat}", fontsize=10, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.4)
    fig.suptitle(
        f"SHAP Dependence (Top 3 Physicochemical Features) — {meta['display_label']}",
        fontsize=11.5,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    fig.savefig(VIZ_DIR / f"shap_dependence_{task_slug}.png", dpi=180, bbox_inches="tight")
    plt.close("all")

    print(f"    [SHAP OK] {meta['task_name']} ({explainer_type}) -> Top-3: {top3_feats}", flush=True)
    return imp_df, perm_df


# =============================================================================
# 2. OPTIMASI KONDISI OPERASI (CONSTRAINED APPLICABILITY DOMAIN)
# =============================================================================
def _empirical_grid(series: pd.Series, n_pts: int, log_space: bool = False) -> np.ndarray:
    """Hasilkan grid di dalam rentang empiris [min, max] yang diamati."""
    s = series.dropna().astype(float)
    if s.empty:
        return np.array([np.nan])
    lo, hi = float(s.min()), float(s.max())
    if np.isclose(lo, hi):
        return np.array([lo])
    if log_space and lo > 0 and hi > 0:
        return np.geomspace(lo, hi, n_pts)
    return np.linspace(lo, hi, n_pts)


def _norm_score(arr: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if np.isclose(hi, lo):
        return np.ones_like(arr, dtype=float)
    return (arr - lo) / (hi - lo)


def compute_pareto_mask(x_vals: np.ndarray, y_vals: np.ndarray) -> np.ndarray:
    """Identifikasi titik Pareto-optimal yang memaksimalkan x_vals dan y_vals sekaligus."""
    n = len(x_vals)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_pareto[i]:
            continue
        dominated = (
            (x_vals >= x_vals[i])
            & (y_vals >= y_vals[i])
            & ((x_vals > x_vals[i]) | (y_vals > y_vals[i]))
        )
        dominated[i] = False
        if np.any(dominated):
            is_pareto[i] = False
    return is_pareto


def _build_adsorption_selectivity_grid(
    df: pd.DataFrame,
    is_selectivity: bool,
) -> pd.DataFrame:
    """Bangun ruang pencarian terkendala di dalam rentang empiris tiap (Adsorbent_Type, FG_Family)."""
    rows = []
    motif_cols = [
        "Has_Carboxyl", "Has_Hydroxyl", "Has_Amine_Nitrogen",
        "Has_Phosphorus", "Has_Ether_Carbonyl_Ligand", "Has_Metal_Oxide_Site",
    ]
    global_med_temp = float(df["Temperature_C"].median())
    global_med_ps = float(df["Log10_Particle_Size_um"].median()) if "Log10_Particle_Size_um" in df.columns else np.nan
    global_med_c0 = float(df["Initial_Tb_mgL"].median())

    for (ads_type, fg_fam), grp in df.groupby(["Adsorbent_Type", "FG_Family"]):
        # Sifat intrinsik material dari modus/median empiris kelompok
        motifs = {m: int(grp[m].mode().iloc[0]) for m in motif_cols}
        ps_log = (
            float(grp["Log10_Particle_Size_um"].median())
            if "Log10_Particle_Size_um" in grp.columns and grp["Log10_Particle_Size_um"].notna().any()
            else global_med_ps
        )
        temp_grid = _empirical_grid(
            grp["Temperature_C"] if grp["Temperature_C"].notna().any() else pd.Series([global_med_temp]),
            3,
        )
        dose_grid = _empirical_grid(grp["Adsorbent_Dose_gL"], 4, log_space=True)
        time_grid = _empirical_grid(grp["Contact_Time_min"], 4, log_space=True)

        c0_series = grp["Initial_Tb_mgL"] if grp["Initial_Tb_mgL"].notna().any() else pd.Series([global_med_c0])
        c0_grid = _empirical_grid(c0_series, 3, log_space=True)

        ceil_valid = grp["Tb_Loading_Ceiling_mgg"].dropna()
        ceil_min = float(ceil_valid.min()) if not ceil_valid.empty else 0.0
        ceil_max = float(ceil_valid.max()) if not ceil_valid.empty else np.inf

        # Rezim pH / Asam yang benar-benar diamati pada kelompok material ini
        acid_regimes = []
        non_acid = grp[grp["Acid_Molarity_M"] == 0]
        if not non_acid.empty and non_acid["Effective_pH"].notna().any():
            for ph_val in _empirical_grid(non_acid["Effective_pH"], 5):
                acid_regimes.append((float(ph_val), 0.0, 0, "None"))

        pos_acid = grp[grp["Acid_Molarity_M"] > 0]
        if not pos_acid.empty:
            acid_mode = str(pos_acid["Acid_Type"].mode().iloc[0])
            for m_val in _empirical_grid(pos_acid["Acid_Molarity_M"], 4, log_space=True):
                acid_regimes.append((float(-np.log10(m_val)), float(m_val), int(m_val >= 1.0), acid_mode))

        if not acid_regimes:
            acid_regimes.append((float(df["Effective_pH"].median()), 0.0, 0, "None"))

        # Rezim matriks / kompetisi REE empiris pada kelompok ini
        matrix_combos = []
        for (mc, rl), mgrp in grp.groupby(["Is_Multicomponent", "Is_Real_Leachate"]):
            comp = float(mgrp["Log1p_REE_Competition_Ratio"].median()) if mgrp["Log1p_REE_Competition_Ratio"].notna().any() else 0.0
            matrix_combos.append((int(mc), int(rl), comp))

        for eff_ph, acid_m, is_strong, acid_type in acid_regimes:
            for dose in dose_grid:
                for t_min in time_grid:
                    for temp_c in temp_grid:
                        for c0 in c0_grid:
                            ceiling = c0 / dose
                            # Pastikan rasio loading juga tetap dalam batas empiris kelompok
                            if not np.isclose(ceil_min, ceil_max) and (ceiling < ceil_min * 0.99 or ceiling > ceil_max * 1.01):
                                continue
                            for is_mc, is_rl, comp_log1p in matrix_combos:
                                row = {
                                    "Adsorbent_Type": ads_type,
                                    "FG_Family": fg_fam,
                                    "Acid_Type": acid_type,
                                    "Effective_pH": eff_ph,
                                    "Acid_Molarity_M": acid_m,
                                    "Is_Strong_Acid_Medium": is_strong,
                                    "Temperature_C": float(temp_c),
                                    "Contact_Time_min": float(t_min),
                                    "Log10_Contact_Time_min": float(np.log10(t_min)),
                                    "Adsorbent_Dose_gL": float(dose),
                                    "Log10_Adsorbent_Dose_gL": float(np.log10(dose)),
                                    "Initial_Tb_mgL": float(c0),
                                    "Log10_Initial_Tb_mgL": float(np.log10(c0)),
                                    "Tb_Loading_Ceiling_mgg": float(ceiling),
                                    "Log10_Tb_Loading_Ceiling": float(np.log10(ceiling)),
                                    "Is_Multicomponent": 1 if is_selectivity else is_mc,
                                    "Is_Real_Leachate": is_rl,
                                    "Log1p_REE_Competition_Ratio": comp_log1p,
                                    **motifs,
                                }
                                if not is_selectivity:
                                    row["Log10_Particle_Size_um"] = ps_log
                                rows.append(row)

    return pd.DataFrame(rows)


def optimize_adsorption(
    ads_df: pd.DataFrame,
    rem_pipe: object,
    rem_meta: dict,
    cap_pipe: object,
    cap_meta: dict,
) -> pd.DataFrame:
    """Optimasi gabungan Removal (%) & Kapasitas (mg/g) + identifikasi Pareto front."""
    grid_df = _build_adsorption_selectivity_grid(ads_df, is_selectivity=False)

    X_rem = grid_df[rem_meta["numeric_features"] + rem_meta["categorical_features"]]
    X_cap = grid_df[cap_meta["numeric_features"] + cap_meta["categorical_features"]]

    grid_df["Pred_Tb_Removal_pct"] = np.round(predict_with_clip(rem_pipe, X_rem, rem_meta["clip_bounds"]), 3)
    grid_df["Pred_Tb_Capacity_mgg"] = np.round(predict_with_clip(cap_pipe, X_cap, cap_meta["clip_bounds"]), 3)

    rem_norm = _norm_score(grid_df["Pred_Tb_Removal_pct"].values)
    cap_norm = _norm_score(grid_df["Pred_Tb_Capacity_mgg"].values)
    grid_df["Composite_Score"] = np.round(0.5 * rem_norm + 0.5 * cap_norm, 4)
    grid_df["Is_Pareto_Optimal"] = compute_pareto_mask(
        grid_df["Pred_Tb_Removal_pct"].values,
        grid_df["Pred_Tb_Capacity_mgg"].values,
    )

    ranked = grid_df.sort_values(
        ["Composite_Score", "Pred_Tb_Removal_pct", "Pred_Tb_Capacity_mgg"],
        ascending=False,
    ).reset_index(drop=True)

    # Simpan Top-10 ke CSV (tampilkan kondisi fisik asli + prediksi)
    display_cols = [
        "Adsorbent_Type", "FG_Family", "Acid_Type", "Effective_pH", "Acid_Molarity_M",
        "Adsorbent_Dose_gL", "Contact_Time_min", "Temperature_C", "Initial_Tb_mgL",
        "Tb_Loading_Ceiling_mgg", "Is_Multicomponent", "Is_Real_Leachate",
        "Pred_Tb_Removal_pct", "Pred_Tb_Capacity_mgg", "Composite_Score", "Is_Pareto_Optimal",
    ]
    top10 = ranked[display_cols].head(10).copy()
    top10.insert(0, "Rank", range(1, len(top10) + 1))
    top10.to_csv(OPT_DIR / "optimal_adsorption_conditions.csv", index=False)

    # Visualisasi 1: Pareto front (Removal vs Capacity)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(
        data=ranked,
        x="Pred_Tb_Removal_pct",
        y="Pred_Tb_Capacity_mgg",
        hue="FG_Family",
        alpha=0.45,
        s=32,
        ax=ax,
    )
    pareto_pts = ranked[ranked["Is_Pareto_Optimal"]].sort_values("Pred_Tb_Removal_pct")
    ax.plot(
        pareto_pts["Pred_Tb_Removal_pct"],
        pareto_pts["Pred_Tb_Capacity_mgg"],
        "r--o",
        linewidth=2.0,
        markersize=7,
        label=f"Pareto Front (n={len(pareto_pts)})",
    )
    ax.set_title("Adsorption Trade-off & Pareto Front (Constrained Empirical Domain)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Predicted Tb Removal (%)", fontsize=10)
    ax.set_ylabel("Predicted Tb Capacity (mg/g)", fontsize=10)
    ax.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "opt_adsorption_pareto_front.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Visualisasi 2: Response Surface Heatmap (Effective_pH vs Adsorbent_Dose_gL)
    # Pilih material teratas yang memiliki variasi empiris pH dan dosis untuk heatmap 2D
    best_mat = top10.iloc[0]
    best_row_full = ranked.iloc[0]
    for idx_cand in range(len(ranked)):
        cand = ranked.iloc[idx_cand]
        sub_c = ads_df[
            (ads_df["Adsorbent_Type"] == cand["Adsorbent_Type"])
            & (ads_df["FG_Family"] == cand["FG_Family"])
        ]
        if sub_c["Effective_pH"].nunique() >= 3 and sub_c["Adsorbent_Dose_gL"].nunique() >= 2:
            best_mat = cand
            best_row_full = cand
            break

    sub_mat = ads_df[
        (ads_df["Adsorbent_Type"] == best_mat["Adsorbent_Type"])
        & (ads_df["FG_Family"] == best_mat["FG_Family"])
    ]
    ph_vals = np.unique(np.round(_empirical_grid(sub_mat["Effective_pH"], 12), 2))
    dose_vals = np.unique(np.round(_empirical_grid(sub_mat["Adsorbent_Dose_gL"], 12, log_space=True), 3))

    base_template = best_row_full.to_dict()
    hm_rows = []
    for ph_v in ph_vals:
        for d_v in dose_vals:
            r = dict(base_template)
            r["Effective_pH"] = float(ph_v)
            if ph_v < 1.0 and sub_mat["Acid_Molarity_M"].max() > 0:
                r["Acid_Molarity_M"] = float(10 ** (-ph_v))
                r["Is_Strong_Acid_Medium"] = int(r["Acid_Molarity_M"] >= 1.0)
                r["Acid_Type"] = str(sub_mat.loc[sub_mat["Acid_Molarity_M"] > 0, "Acid_Type"].mode().iloc[0])
            else:
                r["Acid_Molarity_M"] = 0.0
                r["Is_Strong_Acid_Medium"] = 0
                r["Acid_Type"] = "None"
            r["Adsorbent_Dose_gL"] = float(d_v)
            r["Log10_Adsorbent_Dose_gL"] = float(np.log10(d_v))
            r["Log10_Tb_Loading_Ceiling"] = float(np.log10(r["Initial_Tb_mgL"] / d_v))
            hm_rows.append(r)

    hm_df = pd.DataFrame(hm_rows)
    hm_df["Pred_Removal"] = predict_with_clip(rem_pipe, hm_df[rem_meta["numeric_features"] + rem_meta["categorical_features"]], rem_meta["clip_bounds"])
    hm_df["Pred_Capacity"] = predict_with_clip(cap_pipe, hm_df[cap_meta["numeric_features"] + cap_meta["categorical_features"]], cap_meta["clip_bounds"])

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    piv_rem = hm_df.pivot_table(index="Effective_pH", columns="Adsorbent_Dose_gL", values="Pred_Removal", aggfunc="mean").sort_index(ascending=False)
    piv_cap = hm_df.pivot_table(index="Effective_pH", columns="Adsorbent_Dose_gL", values="Pred_Capacity", aggfunc="mean").sort_index(ascending=False)

    sns.heatmap(piv_rem, annot=False, cmap="YlGnBu", ax=axes[0], cbar_kws={"label": "Tb Removal (%)"})
    axes[0].set_title(f"Tb Removal (%) Surface\n{best_mat['Adsorbent_Type']}", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Adsorbent Dose (g/L)")
    axes[0].set_ylabel("Effective pH")

    sns.heatmap(piv_cap, annot=False, cmap="YlOrRd", ax=axes[1], cbar_kws={"label": "Tb Capacity (mg/g)"})
    axes[1].set_title(f"Tb Capacity (mg/g) Surface\n{best_mat['Adsorbent_Type']}", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Adsorbent Dose (g/L)")
    axes[1].set_ylabel("Effective pH")

    plt.tight_layout()
    fig.savefig(VIZ_DIR / "opt_adsorption_response_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    return top10


def optimize_selectivity(
    sel_df: pd.DataFrame,
    eu_pipe: object,
    eu_meta: dict,
    la_pipe: object,
    la_meta: dict,
) -> pd.DataFrame:
    """Optimasi rezim pH/molaritas asam & keluarga ligan untuk selektivitas Tb/Eu dan Tb/La."""
    grid_df = _build_adsorption_selectivity_grid(sel_df, is_selectivity=True)
    X_eu = grid_df[eu_meta["numeric_features"] + eu_meta["categorical_features"]]
    X_la = grid_df[la_meta["numeric_features"] + la_meta["categorical_features"]]

    pred_log_eu = predict_with_clip(eu_pipe, X_eu, eu_meta["clip_bounds"])
    pred_log_la = predict_with_clip(la_pipe, X_la, la_meta["clip_bounds"])

    grid_df["Pred_log10_Alpha_Tb_Eu"] = np.round(pred_log_eu, 4)
    grid_df["Pred_Alpha_Tb_Eu"] = np.round(10.0 ** pred_log_eu, 3)
    grid_df["Pred_log10_Alpha_Tb_La"] = np.round(pred_log_la, 4)
    grid_df["Pred_Alpha_Tb_La"] = np.round(10.0 ** pred_log_la, 3)

    grid_df["Composite_Selectivity_Score"] = np.round(
        0.5 * _norm_score(pred_log_eu) + 0.5 * _norm_score(pred_log_la), 4
    )

    ranked = grid_df.sort_values(
        ["Composite_Selectivity_Score", "Pred_log10_Alpha_Tb_Eu", "Pred_log10_Alpha_Tb_La"],
        ascending=False,
    ).reset_index(drop=True)

    display_cols = [
        "Adsorbent_Type", "FG_Family", "Acid_Type", "Effective_pH", "Acid_Molarity_M",
        "Adsorbent_Dose_gL", "Contact_Time_min", "Temperature_C", "Initial_Tb_mgL",
        "Is_Real_Leachate", "Pred_log10_Alpha_Tb_Eu", "Pred_Alpha_Tb_Eu",
        "Pred_log10_Alpha_Tb_La", "Pred_Alpha_Tb_La", "Composite_Selectivity_Score",
    ]
    top10 = ranked[display_cols].head(10).copy()
    top10.insert(0, "Rank", range(1, len(top10) + 1))
    top10.to_csv(OPT_DIR / "optimal_selectivity_conditions.csv", index=False)

    # Heatmap response: Effective_pH (ordered bin) vs FG_Family
    grid_df["pH_Bin"] = pd.cut(grid_df["Effective_pH"], bins=6)
    piv_eu = grid_df.groupby(["FG_Family", "pH_Bin"], observed=True)["Pred_log10_Alpha_Tb_Eu"].mean().unstack()
    piv_la = grid_df.groupby(["FG_Family", "pH_Bin"], observed=True)["Pred_log10_Alpha_Tb_La"].mean().unstack()
    piv_eu.columns = [f"[{c.left:.1f}, {c.right:.1f}]" for c in piv_eu.columns]
    piv_la.columns = [f"[{c.left:.1f}, {c.right:.1f}]" for c in piv_la.columns]

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    sns.heatmap(piv_eu, annot=True, fmt=".2f", cmap="viridis", ax=axes[0], cbar_kws={"label": "Mean Pred log10(Alpha Tb/Eu)"})
    axes[0].set_title("Selectivity Tb/Eu vs Ligand Family & Effective pH", fontsize=10.5, fontweight="bold")
    axes[0].tick_params(axis="x", rotation=30)

    sns.heatmap(piv_la, annot=True, fmt=".2f", cmap="magma", ax=axes[1], cbar_kws={"label": "Mean Pred log10(Alpha Tb/La)"})
    axes[1].set_title("Selectivity Tb/La vs Ligand Family & Effective pH", fontsize=10.5, fontweight="bold")
    axes[1].tick_params(axis="x", rotation=30)

    plt.tight_layout()
    fig.savefig(VIZ_DIR / "opt_selectivity_response_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    return top10


def optimize_desorption(
    des_df: pd.DataFrame,
    des_pipe: object,
    des_meta: dict,
) -> pd.DataFrame:
    """Optimasi Eluent_Category, konsentrasi, waktu, dan temperatur dalam batas empiris."""
    motif_cols = ["Has_Carboxyl", "Has_Hydroxyl", "Has_Amine_Nitrogen", "Has_Metal_Oxide_Site"]
    global_med_time = float(des_df["Elution_Time_min"].median())

    rows = []
    for (eluent_cat, fg_fam, ads_type), grp in des_df.groupby(["Eluent_Category", "FG_Family", "Adsorbent_Type"]):
        motifs = {m: int(grp[m].mode().iloc[0]) for m in motif_cols}
        conc_grid = _empirical_grid(grp["Eluent_Concentration_molL"], 5, log_space=True)
        time_series = grp["Elution_Time_min"] if grp["Elution_Time_min"].notna().any() else pd.Series([global_med_time])
        time_grid = _empirical_grid(time_series, 5, log_space=True)
        temp_grid = _empirical_grid(grp["Elution_Temperature_C"], 3)
        loaded_grid = _empirical_grid(grp["Loaded_Tb_mgg"], 3, log_space=True)
        dose_grid = _empirical_grid(grp["Adsorbent_Dose_gL"], 3, log_space=True)
        rl_vals = sorted(grp["Is_Real_Leachate"].unique().tolist())

        for conc in conc_grid:
            for e_time in time_grid:
                for e_temp in temp_grid:
                    for loaded_tb in loaded_grid:
                        for dose in dose_grid:
                            for is_rl in rl_vals:
                                rows.append({
                                    "Eluent_Category": eluent_cat,
                                    "FG_Family": fg_fam,
                                    "Adsorbent_Type": ads_type,
                                    "Eluent_Concentration_molL": float(conc),
                                    "Log10_Eluent_Conc_molL": float(np.log10(conc)),
                                    "Elution_Time_min": float(e_time),
                                    "Log10_Elution_Time_min": float(np.log10(e_time)),
                                    "Elution_Temperature_C": float(e_temp),
                                    "Loaded_Tb_mgg": float(loaded_tb),
                                    "Log10_Loaded_Tb_mgg": float(np.log10(loaded_tb)),
                                    "Adsorbent_Dose_gL": float(dose),
                                    "Total_Loaded_Tb_in_System_mgL": float(loaded_tb * dose),
                                    "Is_Real_Leachate": int(is_rl),
                                    "Is_Strong_Mineral_Acid_Eluent": int(eluent_cat == "Mineral_Acid"),
                                    **motifs,
                                })

    grid_df = pd.DataFrame(rows)
    X_des = grid_df[des_meta["numeric_features"] + des_meta["categorical_features"]]
    grid_df["Pred_Tb_Desorption_pct"] = np.round(
        predict_with_clip(des_pipe, X_des, des_meta["clip_bounds"]), 3
    )

    ranked = grid_df.sort_values(
        ["Pred_Tb_Desorption_pct", "Eluent_Concentration_molL", "Elution_Time_min"],
        ascending=[False, True, True],
    ).reset_index(drop=True)

    display_cols = [
        "Eluent_Category", "Adsorbent_Type", "FG_Family",
        "Eluent_Concentration_molL", "Elution_Time_min", "Elution_Temperature_C",
        "Loaded_Tb_mgg", "Adsorbent_Dose_gL", "Is_Real_Leachate",
        "Pred_Tb_Desorption_pct",
    ]
    top10 = ranked[display_cols].head(10).copy()
    top10.insert(0, "Rank", range(1, len(top10) + 1))
    top10.to_csv(OPT_DIR / "optimal_desorption_conditions.csv", index=False)

    # Heatmap response: Eluent_Concentration_molL vs Elution_Time_min pada rezim teratas dgn grid 2D valid
    best_row_des = ranked.iloc[0]
    for idx_cand in range(len(ranked)):
        cand = ranked.iloc[idx_cand]
        sub_c = des_df[
            (des_df["Eluent_Category"] == cand["Eluent_Category"])
            & (des_df["FG_Family"] == cand["FG_Family"])
            & (des_df["Adsorbent_Type"] == cand["Adsorbent_Type"])
        ]
        if sub_c["Eluent_Concentration_molL"].nunique() >= 2 and sub_c["Elution_Time_min"].nunique() >= 2:
            best_row_des = cand
            break

    best_eluent = best_row_des["Eluent_Category"]
    best_fg = best_row_des["FG_Family"]
    best_ads = best_row_des["Adsorbent_Type"]
    sub_des = des_df[
        (des_df["Eluent_Category"] == best_eluent)
        & (des_df["FG_Family"] == best_fg)
        & (des_df["Adsorbent_Type"] == best_ads)
    ]
    conc_vals = np.unique(np.round(_empirical_grid(sub_des["Eluent_Concentration_molL"], 10, log_space=True), 4))
    time_vals = np.unique(np.round(_empirical_grid(
        sub_des["Elution_Time_min"] if sub_des["Elution_Time_min"].notna().any() else pd.Series([global_med_time]),
        10,
        log_space=True,
    ), 1))

    base_row = best_row_des.to_dict()
    hm_rows = []
    for cv in conc_vals:
        for tv in time_vals:
            r = dict(base_row)
            r["Eluent_Concentration_molL"] = float(cv)
            r["Log10_Eluent_Conc_molL"] = float(np.log10(cv))
            r["Elution_Time_min"] = float(tv)
            r["Log10_Elution_Time_min"] = float(np.log10(tv))
            hm_rows.append(r)

    hm_df = pd.DataFrame(hm_rows)
    hm_df["Pred_Desorption"] = predict_with_clip(
        des_pipe, hm_df[des_meta["numeric_features"] + des_meta["categorical_features"]], des_meta["clip_bounds"]
    )
    piv_des = hm_df.pivot_table(index="Eluent_Concentration_molL", columns="Elution_Time_min", values="Pred_Desorption", aggfunc="mean").sort_index(ascending=False)

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    sns.heatmap(piv_des, annot=True, fmt=".1f", cmap="YlGn", ax=ax, cbar_kws={"label": "Pred Tb Desorption (%)"})
    ax.set_title(
        f"Desorption Response Surface ({best_eluent})\n{best_ads} — {best_fg}",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel("Elution Time (min)")
    ax.set_ylabel("Eluent Concentration (mol/L)")
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "opt_desorption_response_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    return top10


def write_optimization_report(
    shap_df: pd.DataFrame,
    opt_ads: pd.DataFrame,
    opt_sel: pd.DataFrame,
    opt_des: pd.DataFrame,
    model_metas: list[dict],
) -> None:
    """Tulis laporan ilmiah ringkasan SHAP & optimasi ke 05_Optimization/optimization_summary_report.md."""
    lines = [
        "# PHOSPHOR-RESCUE-ML — Laporan Ringkas Tahap 4 (XAI SHAP & Optimasi Terkendala)",
        "",
        "## 1. Ringkasan Model Terlatih & Performa OOF (GroupKFold / LeaveOneGroupOut)",
        "",
        "| Task | Best Model | CV Strategy | OOF R² | OOF RMSE | OOF MAE | Target Transform |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for m in model_metas:
        oof = m["oof_metrics"]
        lines.append(
            f"| {m['display_label']} | {m['best_model_name']} | {m['cv_strategy']} | "
            f"{oof['OOF_R2']:.4f} | {oof['OOF_RMSE']:.4f} | {oof['OOF_MAE']:.4f} | {m['target_transform']} |"
        )

    lines.extend(["", "## 2. Top-5 Fitur Paling Berpengaruh (SHAP)", ""])
    for task_name, grp in shap_df.groupby("Task", sort=False):
        top5 = grp.head(5)
        lines.append(f"### {top5.iloc[0]['Display_Label']} (`{task_name}`, {top5.iloc[0]['Explainer']})")
        for _, r in top5.iterrows():
            direction = "+" if r["Mean_Signed_SHAP"] >= 0 else "-"
            lines.append(
                f"- **#{int(r['Rank'])} `{r['Feature']}`** — Mean |SHAP| = `{r['Mean_Abs_SHAP']:.4f}` "
                f"(mean signed `{direction}{abs(r['Mean_Signed_SHAP']):.4f}`)"
            )
        lines.append("")

    lines.extend([
        "## 3. Rekomendasi Kondisi Operasi Optimal (Strict Empirical Applicability Domain)",
        "",
        "> Seluruh simulasi dibatasi ketat pada rentang `[min, max]` empiris masing-masing pasangan `Adsorbent_Type` / `FG_Family` / `Eluent_Category` untuk mencegah ekstrapolasi non-fisik.",
        "",
        "### A. Adsorpsi (Komposit Removal & Kapasitas + Pareto Front)",
        f"- **Top-1 Rekomendasi:** `{opt_ads.iloc[0]['Adsorbent_Type']}` (`{opt_ads.iloc[0]['FG_Family']}`), "
        f"`Effective_pH = {opt_ads.iloc[0]['Effective_pH']:.2f}`, `Acid_Molarity_M = {opt_ads.iloc[0]['Acid_Molarity_M']:.2f} M` (`{opt_ads.iloc[0]['Acid_Type']}`), "
        f"dosis `{opt_ads.iloc[0]['Adsorbent_Dose_gL']:.3f} g/L`, waktu `{opt_ads.iloc[0]['Contact_Time_min']:.1f} min`, suhu `{opt_ads.iloc[0]['Temperature_C']:.1f} °C`.",
        f"- **Prediksi:** `Tb_Removal_pct = {opt_ads.iloc[0]['Pred_Tb_Removal_pct']:.2f}%`, `Tb_Capacity_mgg = {opt_ads.iloc[0]['Pred_Tb_Capacity_mgg']:.2f} mg/g`, `Composite_Score = {opt_ads.iloc[0]['Composite_Score']:.4f}`.",
        "",
        "### B. Selektivitas Pemisahan (Tb/Eu & Tb/La)",
        f"- **Top-1 Rekomendasi:** `{opt_sel.iloc[0]['Adsorbent_Type']}` (`{opt_sel.iloc[0]['FG_Family']}`), "
        f"`Effective_pH = {opt_sel.iloc[0]['Effective_pH']:.2f}`, `Acid_Molarity_M = {opt_sel.iloc[0]['Acid_Molarity_M']:.2f} M` (`{opt_sel.iloc[0]['Acid_Type']}`), "
        f"dosis `{opt_sel.iloc[0]['Adsorbent_Dose_gL']:.3f} g/L`.",
        f"- **Prediksi:** `log10(Alpha_Tb_Eu) = {opt_sel.iloc[0]['Pred_log10_Alpha_Tb_Eu']:.3f}` (`Alpha ≈ {opt_sel.iloc[0]['Pred_Alpha_Tb_Eu']:.2f}`), "
        f"`log10(Alpha_Tb_La) = {opt_sel.iloc[0]['Pred_log10_Alpha_Tb_La']:.3f}` (`Alpha ≈ {opt_sel.iloc[0]['Pred_Alpha_Tb_La']:.2f}`).",
        "- *Catatan Ilmiah:* Model selektivitas dilatih hanya pada 4 `Study_ID` unik per target; generalisasi lintas-material bersifat terbatas (*LeaveOneGroupOut* negatif R²), sehingga optimasi ini valid sebagai panduan komparatif di dalam keluarga material yang sudah teramati.",
        "",
        "### C. Desorpsi & Elusi Tb3+",
        f"- **Top-1 Rekomendasi:** Eluen `{opt_des.iloc[0]['Eluent_Category']}` (`{opt_des.iloc[0]['Eluent_Concentration_molL']:.3f} mol/L`) pada `{opt_des.iloc[0]['Adsorbent_Type']}` (`{opt_des.iloc[0]['FG_Family']}`), "
        f"waktu `{opt_des.iloc[0]['Elution_Time_min']:.1f} min`, suhu `{opt_des.iloc[0]['Elution_Temperature_C']:.1f} °C`.",
        f"- **Prediksi:** `Tb_Desorption_Efficiency_pct = {opt_des.iloc[0]['Pred_Tb_Desorption_pct']:.2f}%`.",
    ])

    (OPT_DIR / "optimization_summary_report.md").write_text("\n".join(lines), encoding="utf-8")


# =============================================================================
# 3. MAIN EXECUTION
# =============================================================================
def main() -> None:
    ads_clean = load_clean_csv(CLEAN_DIR / "adsorption_clean.csv")
    sel_clean = load_clean_csv(CLEAN_DIR / "selectivity_clean.csv")
    des_clean = load_clean_csv(CLEAN_DIR / "desorption_clean.csv")

    rem_pipe, rem_meta = load_model_bundle(ADS_MODEL_DIR / "tb_removal_model.joblib")
    cap_pipe, cap_meta = load_model_bundle(ADS_MODEL_DIR / "tb_capacity_model.joblib")
    eu_pipe, eu_meta = load_model_bundle(SEL_MODEL_DIR / "log10_alpha_tb_eu_model.joblib")
    la_pipe, la_meta = load_model_bundle(SEL_MODEL_DIR / "log10_alpha_tb_la_model.joblib")
    des_pipe, des_meta = load_model_bundle(DES_MODEL_DIR / "tb_desorption_model.joblib")

    print("=== [TAHAP 4A] EXPLAINABLE AI (SHAP) ===", flush=True)
    shap_specs = [
        (rem_pipe, rem_meta, ads_clean, "1a_tb_removal_pct"),
        (cap_pipe, cap_meta, ads_clean, "1b_tb_capacity_mgg"),
        (eu_pipe, eu_meta, sel_clean, "2a_log10_alpha_tb_eu"),
        (la_pipe, la_meta, sel_clean, "2b_log10_alpha_tb_la"),
        (des_pipe, des_meta, des_clean, "3_tb_desorption_pct"),
    ]

    shap_tables, perm_tables = [], []
    for pipe, meta, df_i, slug in shap_specs:
        imp_df, perm_df = compute_shap_for_task(pipe, meta, df_i, slug)
        shap_tables.append(imp_df)
        if perm_df is not None:
            perm_tables.append(perm_df)

    all_shap_df = pd.concat(shap_tables, ignore_index=True)
    all_shap_df.to_csv(OPT_DIR / "shap_feature_importance.csv", index=False)

    if perm_tables:
        pd.concat(perm_tables, ignore_index=True).to_csv(
            OPT_DIR / "permutation_importance.csv", index=False
        )

    print("\n=== [TAHAP 4B] OPTIMASI KONDISI OPERASI (CONSTRAINED DOMAIN) ===", flush=True)
    opt_ads = optimize_adsorption(ads_clean, rem_pipe, rem_meta, cap_pipe, cap_meta)
    opt_sel = optimize_selectivity(sel_clean, eu_pipe, eu_meta, la_pipe, la_meta)
    opt_des = optimize_desorption(des_clean, des_pipe, des_meta)

    write_optimization_report(
        all_shap_df,
        opt_ads,
        opt_sel,
        opt_des,
        [rem_meta, cap_meta, eu_meta, la_meta, des_meta],
    )

    print("\n=== [TOP-5 SHAP PER TASK] ===")
    for _, grp in all_shap_df.groupby("Task", sort=False):
        print(grp[["Task", "Rank", "Feature", "Mean_Abs_SHAP", "Mean_Signed_SHAP"]].head(5).to_string(index=False))

    print("\n=== [TOP-3 REKOMENDASI ADSORPSI] ===")
    print(opt_ads.head(3).to_string(index=False))
    print("\n=== [TOP-3 REKOMENDASI SELEKTIVITAS] ===")
    print(opt_sel.head(3).to_string(index=False))
    print("\n=== [TOP-3 REKOMENDASI DESORPSI] ===")
    print(opt_des.head(3).to_string(index=False))
    print("\n[OK] Tahap 4 selesai. Artefak tersimpan di 05_Optimization/ dan 06_Visualization/.")


if __name__ == "__main__":
    main()
