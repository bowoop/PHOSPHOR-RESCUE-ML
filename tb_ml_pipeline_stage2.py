"""
PHOSPHOR-RESCUE-ML — Tahap 2 Pipeline
EDA, Domain Feature Engineering, & Leakage-Free GroupKFold Baseline
Terintegrasi penuh dengan struktur direktori 01_Literature .. 07_Dashboard.
"""

import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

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
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")

# =============================================================================
# KONFIGURASI DIREKTORI WORKSPACE PHOSPHOR-RESCUE-ML
# =============================================================================
RANDOM_STATE = 42
ROOT_DIR = Path(__file__).resolve().parent

RAW_DIR = ROOT_DIR / "02_Raw_Data"
CLEAN_DIR = ROOT_DIR / "03_Clean_Data"
MODEL_DIR = ROOT_DIR / "04_Model"
ADS_MODEL_DIR = MODEL_DIR / "adsorption_model"
DES_MODEL_DIR = MODEL_DIR / "desorption_model"
SEL_MODEL_DIR = MODEL_DIR / "selectivity_model"
VIZ_DIR = ROOT_DIR / "06_Visualization"

for folder in (CLEAN_DIR, MODEL_DIR, ADS_MODEL_DIR, DES_MODEL_DIR, SEL_MODEL_DIR, VIZ_DIR):
    folder.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1. EXPLORATORY DATA ANALYSIS (EDA) -> 03_Clean_Data & 06_Visualization
# =============================================================================
def run_eda(datasets: dict[str, pd.DataFrame]) -> None:
    """Audit missing values, distribusi target, IQR outliers, dan sebaran Study_ID."""
    missing_records = []
    target_records = []

    target_map = {
        "adsorption": ["Tb_Removal_pct", "Tb_Capacity_mgg"],
        "selectivity": ["Alpha_Tb_Eu", "Alpha_Tb_La", "Alpha_Tb_Y", "Alpha_Tb_Ce"],
        "desorption": ["Tb_Desorption_Efficiency_pct", "Retention_After_Cycles_pct"],
    }

    for name, df in datasets.items():
        for col in df.columns:
            missing_records.append({
                "Dataset": name,
                "Column": col,
                "Dtype": str(df[col].dtype),
                "Non_Null": int(df[col].notna().sum()),
                "Missing_Count": int(df[col].isna().sum()),
                "Missing_Pct": round(df[col].isna().mean() * 100, 2),
                "N_Unique": int(df[col].nunique(dropna=True)),
            })

        for tcol in target_map[name]:
            s = df[tcol].dropna()
            q1, med, q3 = s.quantile([0.25, 0.50, 0.75])
            iqr = q3 - q1
            n_out = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
            n_studies = int(df.loc[df[tcol].notna(), "Study_ID"].nunique())
            target_records.append({
                "Dataset": name,
                "Target": tcol,
                "N_Valid": len(s),
                "N_Studies": n_studies,
                "Mean": round(s.mean(), 3),
                "Std": round(s.std(), 3),
                "Min": round(s.min(), 3),
                "Median": round(med, 3),
                "Max": round(s.max(), 3),
                "Skewness": round(s.skew(), 3),
                "IQR_Outliers": n_out,
            })

        fig, ax = plt.subplots(figsize=(8, 4))
        study_counts = df["Study_ID"].value_counts()
        sns.barplot(x=study_counts.index, y=study_counts.values, ax=ax, color="#2b6cb0")
        ax.set_title(f"{name.capitalize()} — Distribusi Sampel per Study_ID (n={len(df)})")
        ax.set_xlabel("Study_ID")
        ax.set_ylabel("Jumlah Baris")
        ax.tick_params(axis="x", rotation=45)
        plt.tight_layout()
        fig.savefig(VIZ_DIR / f"eda_{name}_study_counts.png", dpi=150)
        plt.close(fig)

    pd.DataFrame(missing_records).to_csv(CLEAN_DIR / "eda_missing_audit.csv", index=False)
    target_df = pd.DataFrame(target_records)
    target_df.to_csv(CLEAN_DIR / "eda_target_summary.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    plot_specs = [
        (datasets["adsorption"], "Tb_Removal_pct", False, "Tb Removal (%)"),
        (datasets["adsorption"], "Tb_Capacity_mgg", False, "Tb Capacity (mg/g)"),
        (datasets["selectivity"], "Alpha_Tb_Eu", True, "log10(Alpha Tb/Eu)"),
        (datasets["selectivity"], "Alpha_Tb_La", True, "log10(Alpha Tb/La)"),
        (datasets["desorption"], "Tb_Desorption_Efficiency_pct", False, "Tb Desorption (%)"),
    ]
    for ax, (df_i, col, use_log, title) in zip(axes.flat, plot_specs):
        vals = df_i[col].dropna()
        if use_log:
            vals = np.log10(vals[vals > 0])
        sns.histplot(vals, kde=True, ax=ax, color="#2f855a", bins=18)
        ax.set_title(f"{title} (n={len(vals)})")
        ax.set_xlabel(title)
    axes.flat[-1].axis("off")
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "eda_target_distributions.png", dpi=150)
    plt.close(fig)

    print("\n=== [EDA] RINGKASAN TARGET & OUTLIER ===")
    print(target_df.to_string(index=False))


# =============================================================================
# 2. DOMAIN FEATURE ENGINEERING (LEAKAGE-FREE) -> 03_Clean_Data
# =============================================================================
ACID_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*M\s+(HNO3|HCl|H2SO4)", re.IGNORECASE)


def parse_acid_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ekstrak Acid_Molarity_M & Acid_Type dari Notes dan hitung Effective_pH."""
    df = df.copy()
    molarities, acid_types = [], []
    for note in df["Notes"].fillna(""):
        match = ACID_PATTERN.search(str(note))
        if match:
            molarities.append(float(match.group(1)))
            acid_types.append(match.group(2).upper())
        else:
            molarities.append(0.0)
            acid_types.append("None")

    df["Acid_Molarity_M"] = molarities
    df["Acid_Type"] = acid_types
    df["Is_Strong_Acid_Medium"] = (df["Acid_Molarity_M"] >= 1.0).astype(int)

    if "pH" in df.columns:
        eff_ph = df["pH"].copy()
        mask_strong = eff_ph.isna() & (df["Acid_Molarity_M"] > 0)
        eff_ph.loc[mask_strong] = -np.log10(df.loc[mask_strong, "Acid_Molarity_M"])
        df["Effective_pH"] = eff_ph
    return df


def add_functional_group_features(df: pd.DataFrame) -> pd.DataFrame:
    """Klasifikasi Functional_Group ke taksonomi kimia + multi-hot donor motif."""
    df = df.copy()
    fg = df["Functional_Group"].fillna("").astype(str)

    def _family(text: str) -> str:
        t = text.lower()
        if any(k in t for k in ["cmpo", "todga", "diglycolamide", "hdehp", "bis(2-ethylhexyl)"]):
            return "Organophosphorus_DGA_CMPO"
        if any(k in t for k in ["imidazole", "fe-o-co", "u-oh"]):
            return "MOF_Coordination"
        if any(k in t for k in ["vanadate", "silanol"]):
            return "Inorganic_Silanol_Vanadate"
        if "phosphate" in t:
            return "Phosphate_Biosorbent"
        if any(k in t for k in ["amino", "amide"]):
            return "Carboxylate_Amine_Biopolymer"
        if "carboxyl" in t:
            return "Carboxylate_Biopolymer"
        return "Carbon_Cellulose_Hydroxyl"

    df["FG_Family"] = fg.apply(_family)
    df["Has_Carboxyl"] = fg.str.contains(r"carboxyl|-coo", case=False).astype(int)
    df["Has_Hydroxyl"] = fg.str.contains(r"hydroxyl|-oh", case=False).astype(int)
    df["Has_Amine_Nitrogen"] = fg.str.contains(r"amino|amide|imidazole|-nh2|c-n", case=False).astype(int)
    df["Has_Phosphorus"] = fg.str.contains(r"phosphate|p=o|cmpo|hdehp", case=False).astype(int)
    df["Has_Ether_Carbonyl_Ligand"] = fg.str.contains(
        r"todga|diglycolamide|cmpo|c-o-c|ester", case=False
    ).astype(int)
    df["Has_Metal_Oxide_Site"] = fg.str.contains(
        r"mn-o|fe-o-co|zn-n|vanadate|v-oh", case=False
    ).astype(int)
    return df


def engineer_adsorption_selectivity(df: pd.DataFrame, is_selectivity: bool = False) -> pd.DataFrame:
    df = parse_acid_features(df)
    df = add_functional_group_features(df)

    if {"Particle_Size_Value", "Particle_Size_Unit"}.issubset(df.columns):
        ps_um = np.where(
            df["Particle_Size_Unit"] == "nm",
            df["Particle_Size_Value"] / 1000.0,
            df["Particle_Size_Value"],
        )
        df["Particle_Size_um"] = ps_um
        df["Log10_Particle_Size_um"] = np.where(
            pd.notna(ps_um) & (ps_um > 0), np.log10(ps_um), np.nan
        )

    df["Is_Multicomponent"] = (
        1 if is_selectivity else (df["System_Type"] == "Multicomponent").astype(int)
    )
    df["Is_Real_Leachate"] = (df["Matrix"] == "Real_Leachate").astype(int)

    tot_ree = df["Initial_Total_REE_mgL"].copy()
    tb_c0 = df["Initial_Tb_mgL"].copy()
    single_mask = (df["Is_Multicomponent"] == 0) & tot_ree.isna() & tb_c0.notna()
    tot_ree.loc[single_mask] = tb_c0.loc[single_mask]

    comp_ratio = np.where(
        tot_ree.notna() & tb_c0.notna() & (tb_c0 > 0),
        np.maximum(tot_ree - tb_c0, 0.0) / tb_c0,
        np.nan,
    )
    df["REE_Competition_Ratio"] = comp_ratio
    df["Log1p_REE_Competition_Ratio"] = np.log1p(
        np.where(pd.notna(comp_ratio), comp_ratio, np.nan)
    )

    df["Tb_Loading_Ceiling_mgg"] = np.where(
        tb_c0.notna() & (df["Adsorbent_Dose_gL"] > 0),
        tb_c0 / df["Adsorbent_Dose_gL"],
        np.nan,
    )
    df["Log10_Tb_Loading_Ceiling"] = np.where(
        pd.notna(df["Tb_Loading_Ceiling_mgg"]) & (df["Tb_Loading_Ceiling_mgg"] > 0),
        np.log10(df["Tb_Loading_Ceiling_mgg"]),
        np.nan,
    )
    df["Log10_Initial_Tb_mgL"] = np.where(tb_c0.notna() & (tb_c0 > 0), np.log10(tb_c0), np.nan)
    df["Log10_Contact_Time_min"] = np.where(
        df["Contact_Time_min"].notna() & (df["Contact_Time_min"] > 0),
        np.log10(df["Contact_Time_min"]),
        np.nan,
    )
    df["Log10_Adsorbent_Dose_gL"] = np.where(
        df["Adsorbent_Dose_gL"].notna() & (df["Adsorbent_Dose_gL"] > 0),
        np.log10(df["Adsorbent_Dose_gL"]),
        np.nan,
    )
    return df


def engineer_desorption(df: pd.DataFrame) -> pd.DataFrame:
    df = add_functional_group_features(df)
    df["Is_Real_Leachate"] = (df["Matrix"] == "Real_Leachate").astype(int)

    def _eluent_category(eluent: str) -> str:
        e = str(eluent).lower()
        if "edta" in e and ("hcl" in e or "hno3" in e):
            return "Mixed_Acid_Chelator"
        if any(k in e for k in ["hno3", "hcl", "h2so4"]):
            return "Mineral_Acid"
        if any(k in e for k in ["citrate", "edta"]):
            return "Chelating_Agent"
        return "Salt_IonExchange"

    df["Eluent_Category"] = df["Eluent_Type"].apply(_eluent_category)
    df["Is_Strong_Mineral_Acid_Eluent"] = (df["Eluent_Category"] == "Mineral_Acid").astype(int)
    df["Log10_Eluent_Conc_molL"] = np.where(
        df["Eluent_Concentration_molL"] > 0, np.log10(df["Eluent_Concentration_molL"]), np.nan
    )
    df["Log10_Loaded_Tb_mgg"] = np.where(
        df["Loaded_Tb_mgg"] > 0, np.log10(df["Loaded_Tb_mgg"]), np.nan
    )
    df["Log10_Elution_Time_min"] = np.where(
        df["Elution_Time_min"].notna() & (df["Elution_Time_min"] > 0),
        np.log10(df["Elution_Time_min"]),
        np.nan,
    )
    df["Total_Loaded_Tb_in_System_mgL"] = df["Loaded_Tb_mgg"] * df["Adsorbent_Dose_gL"]
    return df


# =============================================================================
# 3. BASELINE MODELS & GROUPKFOLD EVALUATION -> 04_Model
# =============================================================================
def build_baseline_models() -> dict:
    models = {
        "Dummy (Mean)": DummyRegressor(strategy="mean"),
        "Ridge (alpha=10)": Ridge(alpha=10.0),
        "SVR (RBF)": SVR(C=10.0, epsilon=0.1),
        "RandomForest": RandomForestRegressor(
            n_estimators=300, max_depth=8, min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=300, max_depth=8, min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "HistGBM": HistGradientBoostingRegressor(
            max_iter=200, max_depth=4, learning_rate=0.05,
            min_samples_leaf=5, random_state=RANDOM_STATE,
        ),
    }

    try:
        from xgboost import XGBRegressor
        models["XGBoost"] = XGBRegressor(
            n_estimators=250, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=RANDOM_STATE, n_jobs=-1,
        )
    except ImportError:
        pass

    try:
        from lightgbm import LGBMRegressor
        models["LightGBM"] = LGBMRegressor(
            n_estimators=250, max_depth=4, learning_rate=0.05,
            min_child_samples=5, random_state=RANDOM_STATE, verbose=-1,
        )
    except ImportError:
        pass

    try:
        from catboost import CatBoostRegressor
        models["CatBoost"] = CatBoostRegressor(
            iterations=300, depth=4, learning_rate=0.05,
            random_seed=RANDOM_STATE, verbose=0,
        )
    except ImportError:
        pass

    return models


def assert_no_leakage(feature_cols: list[str], forbidden_cols: set[str], task_name: str) -> None:
    leaked = set(feature_cols).intersection(forbidden_cols)
    if leaked:
        raise ValueError(f"[LEAKAGE DETECTED] Task '{task_name}' mengandung fitur terlarang: {leaked}")


def evaluate_groupkfold(
    df: pd.DataFrame,
    target_col: str,
    num_cols: list[str],
    cat_cols: list[str],
    forbidden_cols: set[str],
    task_name: str,
    log10_target: bool = False,
    log1p_ttr: bool = False,
    clip_bounds: tuple | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    assert_no_leakage(num_cols + cat_cols, forbidden_cols, task_name)

    sub = df[df[target_col].notna()].copy()
    if log10_target:
        sub = sub[sub[target_col] > 0].copy()
        y = np.log10(sub[target_col].values)
    else:
        y = sub[target_col].values.astype(float)

    X = sub[num_cols + cat_cols].copy()
    groups = sub["Study_ID"].values
    n_studies = int(sub["Study_ID"].nunique())
    n_splits = min(5, n_studies)
    gkf = GroupKFold(n_splits=n_splits)

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])

    summary_rows = []
    study_error_rows = []

    for model_name, base_model in build_baseline_models().items():
        oof_pred = np.zeros_like(y, dtype=float)
        fold_rmses = []

        for tr_idx, va_idx in gkf.split(X, y, groups):
            est = clone(base_model)
            if log1p_ttr and not isinstance(est, DummyRegressor):
                est = TransformedTargetRegressor(
                    regressor=est, func=np.log1p, inverse_func=np.expm1
                )

            pipe = Pipeline([("prep", clone(preprocessor)), ("model", est)])
            pipe.fit(X.iloc[tr_idx], y[tr_idx])
            pred = pipe.predict(X.iloc[va_idx])
            if clip_bounds is not None:
                pred = np.clip(pred, clip_bounds[0], clip_bounds[1])
            oof_pred[va_idx] = pred
            fold_rmses.append(np.sqrt(mean_squared_error(y[va_idx], pred)))

        oof_rmse = float(np.sqrt(mean_squared_error(y, oof_pred)))
        oof_mae = float(mean_absolute_error(y, oof_pred))
        oof_r2 = float(r2_score(y, oof_pred))

        summary_rows.append({
            "Task": task_name,
            "Model": model_name,
            "N_Samples": len(y),
            "N_Studies": n_studies,
            "CV_Folds": n_splits,
            "OOF_R2": round(oof_r2, 4),
            "OOF_RMSE": round(oof_rmse, 4),
            "OOF_MAE": round(oof_mae, 4),
            "Fold_RMSE_Mean_Std": f"{np.mean(fold_rmses):.3f} ± {np.std(fold_rmses):.3f}",
        })

        err_df = pd.DataFrame({"Study_ID": groups, "y_true": y, "y_pred": oof_pred})
        for sid, grp in err_df.groupby("Study_ID"):
            study_error_rows.append({
                "Task": task_name,
                "Model": model_name,
                "Study_ID": sid,
                "N_Study": len(grp),
                "Study_RMSE": round(float(np.sqrt(mean_squared_error(grp["y_true"], grp["y_pred"]))), 4),
                "Study_MAE": round(float(mean_absolute_error(grp["y_true"], grp["y_pred"])), 4),
                "Mean_Bias": round(float((grp["y_pred"] - grp["y_true"]).mean()), 4),
            })

    return pd.DataFrame(summary_rows), pd.DataFrame(study_error_rows)


# =============================================================================
# 4. MAIN EXECUTION
# =============================================================================
def main() -> None:
    raw_ads = pd.read_csv(RAW_DIR / "adsorption_raw.csv")
    raw_sel = pd.read_csv(RAW_DIR / "selectivity_raw.csv")
    raw_des = pd.read_csv(RAW_DIR / "desorption_raw.csv")

    # Tahap 2A: EDA -> 03_Clean_Data/ & 06_Visualization/
    run_eda({"adsorption": raw_ads, "selectivity": raw_sel, "desorption": raw_des})

    # Tahap 2B: Feature Engineering -> 03_Clean_Data/
    ads_clean = engineer_adsorption_selectivity(raw_ads, is_selectivity=False)
    sel_clean = engineer_adsorption_selectivity(raw_sel, is_selectivity=True)
    des_clean = engineer_desorption(raw_des)

    ads_clean.to_csv(CLEAN_DIR / "adsorption_clean.csv", index=False)
    sel_clean.to_csv(CLEAN_DIR / "selectivity_clean.csv", index=False)
    des_clean.to_csv(CLEAN_DIR / "desorption_clean.csv", index=False)
    print(f"\n[OK] Dataset bersih tersimpan di: {CLEAN_DIR}")

    # Blacklist anti-leakage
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

    # Tahap 2C: Baseline Evaluation -> 04_Model/ & masing-masing subfolder model
    domain_tasks = [
        (ADS_MODEL_DIR, ads_clean, "Tb_Removal_pct", ads_num, ads_cat, ads_forbidden, "1a_Tb_Removal_pct", False, False, (0, 100)),
        (ADS_MODEL_DIR, ads_clean, "Tb_Capacity_mgg", ads_num, ads_cat, ads_forbidden, "1b_Tb_Capacity_mgg", False, False, (0, None)),
        (ADS_MODEL_DIR, ads_clean, "Tb_Capacity_mgg", ads_num, ads_cat, ads_forbidden, "1b_Tb_Capacity_mgg_logTTR", False, True, (0, None)),
        (SEL_MODEL_DIR, sel_clean, "Alpha_Tb_Eu", sel_num, sel_cat, sel_forbidden, "2a_log10_Alpha_Tb_Eu", True, False, None),
        (SEL_MODEL_DIR, sel_clean, "Alpha_Tb_La", sel_num, sel_cat, sel_forbidden, "2b_log10_Alpha_Tb_La", True, False, None),
        (DES_MODEL_DIR, des_clean, "Tb_Desorption_Efficiency_pct", des_num, des_cat, des_forbidden, "3_Tb_Desorption_pct", False, False, (0, 100)),
    ]

    all_metrics, all_study_errs = [], []
    domain_buffers: dict[Path, list[pd.DataFrame]] = {
        ADS_MODEL_DIR: [],
        SEL_MODEL_DIR: [],
        DES_MODEL_DIR: [],
    }

    for target_dir, *args in domain_tasks:
        m_df, s_df = evaluate_groupkfold(*args)
        all_metrics.append(m_df)
        all_study_errs.append(s_df)
        domain_buffers[target_dir].append(m_df)

    # Simpan ringkasan global di 04_Model/ & ringkasan spesifik di tiap sub-folder model
    metrics_df = pd.concat(all_metrics, ignore_index=True)
    study_err_df = pd.concat(all_study_errs, ignore_index=True)

    metrics_df.to_csv(MODEL_DIR / "baseline_metrics_groupkfold.csv", index=False)
    study_err_df.to_csv(MODEL_DIR / "baseline_per_study_errors.csv", index=False)

    for sub_dir, dfs in domain_buffers.items():
        pd.concat(dfs, ignore_index=True).to_csv(sub_dir / "baseline_metrics.csv", index=False)

    print("\n=== [BASELINE] HASIL GROUPKFOLD (ANTI-LEAKAGE) ===")
    print(metrics_df.to_string(index=False))
    print(f"\n[OK] Seluruh artefak tersimpan di 03_Clean_Data/, 04_Model/, dan 06_Visualization/")


if __name__ == "__main__":
    main()
