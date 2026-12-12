"""
PHOSPHOR-RESCUE-ML — Tahap 5: Interactive Research & Simulation Dashboard
Menghubungkan dataset bersih (03_Clean_Data/), model terlatih (04_Model/),
hasil optimasi & XAI (05_Optimization/), serta visualisasi (06_Visualization/).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

# Siapkan environment aman sebelum import modul pipeline/visualisasi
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

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from tb_ml_pipeline_stage2 import (
    engineer_adsorption_selectivity,
    engineer_desorption,
)

# =============================================================================
# KONFIGURASI DIREKTORI ARTEFAK
# =============================================================================
CLEAN_DIR = ROOT_DIR / "03_Clean_Data"
MODEL_DIR = ROOT_DIR / "04_Model"
ADS_MODEL_DIR = MODEL_DIR / "adsorption_model"
SEL_MODEL_DIR = MODEL_DIR / "selectivity_model"
DES_MODEL_DIR = MODEL_DIR / "desorption_model"
OPT_DIR = ROOT_DIR / "05_Optimization"
VIZ_DIR = ROOT_DIR / "06_Visualization"

SELECTIVITY_CAVEAT_TEXT = (
    "Catatan metodologis selektivitas: prediksi Alpha_Tb/Eu dan Alpha_Tb/La bersifat "
    "panduan komparatif/indikatif karena keterbatasan jumlah studi unik (n = 4 studi per target) "
    "pada data latih selektivitas (LeaveOneGroupOut lintas-material R² < 0; interpolasi material dikenal R² ≈ 0.94–0.98)."
)


# =============================================================================
# 1. PEMUATAN ARTEFAK & UTILITAS DATA DINAMIS
# =============================================================================
def _read_clean_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "Acid_Type" in df.columns:
        df["Acid_Type"] = df["Acid_Type"].fillna("None")
    return df


def load_all_artifacts() -> dict:
    """Muat seluruh dataset bersih, model .joblib, metadata, metrik, & tabel optimasi."""
    data = {
        "ads_clean": _read_clean_csv(CLEAN_DIR / "adsorption_clean.csv"),
        "sel_clean": _read_clean_csv(CLEAN_DIR / "selectivity_clean.csv"),
        "des_clean": _read_clean_csv(CLEAN_DIR / "desorption_clean.csv"),
        "eda_missing": pd.read_csv(CLEAN_DIR / "eda_missing_audit.csv"),
        "eda_target": pd.read_csv(CLEAN_DIR / "eda_target_summary.csv"),
        "baseline_metrics": pd.read_csv(MODEL_DIR / "baseline_metrics_groupkfold.csv"),
        "tuned_metrics": pd.read_csv(MODEL_DIR / "tuned_metrics_groupkfold.csv"),
        "study_errors": pd.read_csv(MODEL_DIR / "tuned_per_study_errors.csv"),
        "sel_interp": pd.read_csv(SEL_MODEL_DIR / "interpolation_metrics_known_material.csv"),
        "shap_imp": pd.read_csv(OPT_DIR / "shap_feature_importance.csv"),
        "opt_ads": pd.read_csv(OPT_DIR / "optimal_adsorption_conditions.csv"),
        "opt_sel": pd.read_csv(OPT_DIR / "optimal_selectivity_conditions.csv"),
        "opt_des": pd.read_csv(OPT_DIR / "optimal_desorption_conditions.csv"),
        "opt_report": (OPT_DIR / "optimization_summary_report.md").read_text(encoding="utf-8"),
    }
    perm_path = OPT_DIR / "permutation_importance.csv"
    data["perm_imp"] = pd.read_csv(perm_path) if perm_path.exists() else pd.DataFrame()

    model_specs = {
        "tb_removal": ADS_MODEL_DIR / "tb_removal_model.joblib",
        "tb_capacity": ADS_MODEL_DIR / "tb_capacity_model.joblib",
        "alpha_tb_eu": SEL_MODEL_DIR / "log10_alpha_tb_eu_model.joblib",
        "alpha_tb_la": SEL_MODEL_DIR / "log10_alpha_tb_la_model.joblib",
        "tb_desorption": DES_MODEL_DIR / "tb_desorption_model.joblib",
    }
    models, metas = {}, {}
    for key, mpath in model_specs.items():
        models[key] = joblib.load(mpath)
        meta_file = mpath.with_name(f"{mpath.stem}_metadata.json")
        metas[key] = json.loads(meta_file.read_text(encoding="utf-8"))

    domain_metas = {
        "adsorption": json.loads((ADS_MODEL_DIR / "model_metadata.json").read_text(encoding="utf-8")),
        "selectivity": json.loads((SEL_MODEL_DIR / "model_metadata.json").read_text(encoding="utf-8")),
        "desorption": json.loads((DES_MODEL_DIR / "model_metadata.json").read_text(encoding="utf-8")),
    }

    data["models"] = models
    data["metas"] = metas
    data["domain_metas"] = domain_metas
    return data


@st.cache_resource(show_spinner="Memuat model & artefak PHOSPHOR-RESCUE-ML...")
def get_cached_artifacts() -> dict:
    return load_all_artifacts()


def _resolve_fg_text(ads_df: pd.DataFrame, adsorbent_type: str, fg_family: str) -> tuple[str, float]:
    """Ambil string Functional_Group dan Particle_Size_um empiris secara dinamis dari dataset."""
    sub = ads_df[(ads_df["Adsorbent_Type"] == adsorbent_type) & (ads_df["FG_Family"] == fg_family)]
    if sub.empty:
        sub = ads_df[ads_df["FG_Family"] == fg_family]
    if not sub.empty and sub["Functional_Group"].notna().any():
        fg_text = str(sub["Functional_Group"].mode().iloc[0])
    else:
        fg_text = str(ads_df["Functional_Group"].dropna().mode().iloc[0])

    ps_um = (
        float(sub["Particle_Size_um"].median())
        if not sub.empty and sub["Particle_Size_um"].notna().any()
        else float(ads_df["Particle_Size_um"].median())
    )
    return fg_text, ps_um


def _resolve_eluent_text(des_df: pd.DataFrame, eluent_category: str) -> str:
    """Ambil string Eluent_Type representatif secara dinamis dari dataset desorpsi."""
    sub = des_df[des_df["Eluent_Category"] == eluent_category]
    if not sub.empty and sub["Eluent_Type"].notna().any():
        return str(sub["Eluent_Type"].mode().iloc[0])
    return str(des_df["Eluent_Type"].dropna().mode().iloc[0])


def _empirical_grid(series: pd.Series, n_pts: int, log_space: bool = False) -> np.ndarray:
    """Hasilkan grid di dalam rentang empiris [min, max] yang diamati pada dataset."""
    s = series.dropna().astype(float)
    if s.empty:
        return np.array([np.nan])
    lo, hi = float(s.min()), float(s.max())
    if np.isclose(lo, hi):
        return np.array([lo])
    if log_space and lo > 0 and hi > 0:
        return np.unique(np.geomspace(lo, hi, n_pts))
    return np.unique(np.linspace(lo, hi, n_pts))


def _predict_batch(pipe: object, feat_df: pd.DataFrame, meta: dict) -> np.ndarray:
    """Lakukan batch prediction untuk satu DataFrame penuh dengan clipping sesuai metadata."""
    cols = meta["numeric_features"] + meta["categorical_features"]
    preds = np.asarray(pipe.predict(feat_df[cols]), dtype=float)
    clip_bounds = meta.get("clip_bounds")
    if clip_bounds is not None:
        lo = -np.inf if clip_bounds[0] is None else float(clip_bounds[0])
        hi = np.inf if clip_bounds[1] is None else float(clip_bounds[1])
        preds = np.clip(preds, lo, hi)
    return preds


# =============================================================================
# 2. MESIN SIMULATOR END-TO-END, APPLICABILITY DOMAIN, & BATCH OPTIMIZERS
# =============================================================================
def build_simulator_frames(
    params: dict,
    ads_df: pd.DataFrame,
    des_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Bangun fitur terrekayasa melalui fungsi resmi dari tb_ml_pipeline_stage2.py."""
    fg_text, ps_um = _resolve_fg_text(ads_df, params["Adsorbent_Type"], params["FG_Family"])
    eluent_text = _resolve_eluent_text(des_df, params["Eluent_Category"])

    if params["Medium_Mode"] == "Strong Acid (Molarity)":
        notes_str = f"{params['Acid_Molarity_M']} M {params['Acid_Type']}"
        raw_ph = np.nan
    else:
        notes_str = ""
        raw_ph = float(params["pH"])

    raw_ads_row = pd.DataFrame([{
        "Adsorbent_Type": params["Adsorbent_Type"],
        "Functional_Group": fg_text,
        "Particle_Size_Value": ps_um,
        "Particle_Size_Unit": "um",
        "System_Type": params["System_Type"],
        "Matrix": params["Matrix"],
        "pH": raw_ph,
        "Temperature_C": float(params["Temperature_C"]),
        "Contact_Time_min": float(params["Contact_Time_min"]),
        "Adsorbent_Dose_gL": float(params["Adsorbent_Dose_gL"]),
        "Initial_Tb_mgL": float(params["Initial_Tb_mgL"]),
        "Initial_Total_REE_mgL": (
            float(params["Initial_Total_REE_mgL"])
            if params["System_Type"] == "Multicomponent"
            else np.nan
        ),
        "Notes": notes_str,
    }])

    feat_ads = engineer_adsorption_selectivity(raw_ads_row.copy(), is_selectivity=False)
    feat_sel = engineer_adsorption_selectivity(raw_ads_row.copy(), is_selectivity=True)

    raw_des_row = pd.DataFrame([{
        "Adsorbent_Type": params["Adsorbent_Type"],
        "Functional_Group": fg_text,
        "Matrix": params["Matrix"],
        "Loaded_Tb_mgg": float(params["Loaded_Tb_mgg"]),
        "Eluent_Type": eluent_text,
        "Eluent_Concentration_molL": float(params["Eluent_Concentration_molL"]),
        "Elution_Temperature_C": float(params["Elution_Temperature_C"]),
        "Elution_Time_min": float(params["Elution_Time_min"]),
        "Adsorbent_Dose_gL": float(params["Adsorbent_Dose_gL"]),
    }])
    feat_des = engineer_desorption(raw_des_row)
    return feat_ads, feat_sel, feat_des


def predict_end_to_end(params: dict, artifacts: dict) -> dict:
    """Jalankan prediksi berurutan Adsorption -> Selectivity -> Desorption."""
    models = artifacts["models"]
    metas = artifacts["metas"]
    ads_df = artifacts["ads_clean"]
    des_df = artifacts["des_clean"]

    feat_ads, feat_sel, feat_des = build_simulator_frames(params, ads_df, des_df)

    pred_removal = float(_predict_batch(models["tb_removal"], feat_ads, metas["tb_removal"])[0])
    pred_capacity = float(_predict_batch(models["tb_capacity"], feat_ads, metas["tb_capacity"])[0])

    pred_log_eu = float(_predict_batch(models["alpha_tb_eu"], feat_sel, metas["alpha_tb_eu"])[0])
    pred_log_la = float(_predict_batch(models["alpha_tb_la"], feat_sel, metas["alpha_tb_la"])[0])

    effective_loaded = float(params["Loaded_Tb_mgg"])
    if params.get("Couple_Capacity_To_Desorption", False):
        effective_loaded = max(pred_capacity, 0.05)
        coupled_params = dict(params, Loaded_Tb_mgg=effective_loaded)
        _, _, feat_des = build_simulator_frames(coupled_params, ads_df, des_df)

    pred_desorption = float(_predict_batch(models["tb_desorption"], feat_des, metas["tb_desorption"])[0])

    return {
        "Tb_Removal_pct": round(pred_removal, 2),
        "Tb_Capacity_mgg": round(pred_capacity, 2),
        "log10_Alpha_Tb_Eu": round(pred_log_eu, 4),
        "Alpha_Tb_Eu": round(float(10.0 ** pred_log_eu), 3),
        "log10_Alpha_Tb_La": round(pred_log_la, 4),
        "Alpha_Tb_La": round(float(10.0 ** pred_log_la), 3),
        "Tb_Desorption_Efficiency_pct": round(pred_desorption, 2),
        "Net_Recovery_pct": round(pred_removal * pred_desorption / 100.0, 2),
        "Effective_pH": round(float(feat_ads["Effective_pH"].iloc[0]), 3),
        "Tb_Loading_Ceiling_mgg": round(float(feat_ads["Tb_Loading_Ceiling_mgg"].iloc[0]), 3),
        "Effective_Loaded_Tb_mgg": round(effective_loaded, 3),
        "feat_ads": feat_ads,
        "feat_sel": feat_sel,
        "feat_des": feat_des,
    }


def check_applicability_domain(params: dict, sim_out: dict, artifacts: dict) -> dict[str, list[dict]]:
    """Periksa Applicability Domain secara terpisah per tahap: Adsorption, Desorption, Selectivity."""
    ads_warnings: list[dict] = []
    des_warnings: list[dict] = []
    sel_warnings: list[dict] = []

    ads_df = artifacts["ads_clean"]
    sel_df = artifacts["sel_clean"]
    des_df = artifacts["des_clean"]

    fg_fam = params["FG_Family"]
    eluent_cat = params["Eluent_Category"]

    def _check_bounds(target_list: list[dict], domain: str, sub_df: pd.DataFrame, col: str, val: float, unit: str = "") -> None:
        s = sub_df[col].dropna()
        if s.empty or not np.isfinite(val):
            return
        lo, hi = float(s.min()), float(s.max())
        if val < lo - 1e-6 or val > hi + 1e-6:
            target_list.append({
                "Domain": domain,
                "Parameter": col,
                "Input": f"{val:.4g}",
                "Empirical_Range": f"[{lo:.3g}, {hi:.3g}] {unit}".strip(),
                "Status": "OUT_OF_DOMAIN",
            })

    # 1. Adsorption Domain per FG_Family
    ads_fg = ads_df[ads_df["FG_Family"] == fg_fam]
    if ads_fg.empty:
        ads_warnings.append({
            "Domain": "Adsorption",
            "Parameter": "FG_Family",
            "Input": str(fg_fam),
            "Empirical_Range": ", ".join(sorted(ads_df["FG_Family"].unique())),
            "Status": "UNSEEN_CATEGORY",
        })
    else:
        _check_bounds(ads_warnings, f"Adsorption ({fg_fam})", ads_fg, "Effective_pH", float(sim_out["Effective_pH"]))
        _check_bounds(ads_warnings, f"Adsorption ({fg_fam})", ads_fg, "Acid_Molarity_M", float(sim_out["feat_ads"]["Acid_Molarity_M"].iloc[0]), "M")
        _check_bounds(ads_warnings, f"Adsorption ({fg_fam})", ads_fg, "Temperature_C", float(params["Temperature_C"]), "°C")
        _check_bounds(ads_warnings, f"Adsorption ({fg_fam})", ads_fg, "Contact_Time_min", float(params["Contact_Time_min"]), "min")
        _check_bounds(ads_warnings, f"Adsorption ({fg_fam})", ads_fg, "Adsorbent_Dose_gL", float(params["Adsorbent_Dose_gL"]), "g/L")
        _check_bounds(ads_warnings, f"Adsorption ({fg_fam})", ads_fg, "Initial_Tb_mgL", float(params["Initial_Tb_mgL"]), "mg/L")
        _check_bounds(ads_warnings, f"Adsorption ({fg_fam})", ads_fg, "Tb_Loading_Ceiling_mgg", float(sim_out["Tb_Loading_Ceiling_mgg"]), "mg/g")

    # 2. Desorption Domain per Eluent_Category & FG_Family
    des_el = des_df[des_df["Eluent_Category"] == eluent_cat]
    if des_el.empty:
        des_warnings.append({
            "Domain": "Desorption",
            "Parameter": "Eluent_Category",
            "Input": str(eluent_cat),
            "Empirical_Range": ", ".join(sorted(des_df["Eluent_Category"].unique())),
            "Status": "UNSEEN_CATEGORY",
        })
    else:
        _check_bounds(des_warnings, f"Desorption ({eluent_cat})", des_el, "Eluent_Concentration_molL", float(params["Eluent_Concentration_molL"]), "mol/L")
        _check_bounds(des_warnings, f"Desorption ({eluent_cat})", des_el, "Elution_Time_min", float(params["Elution_Time_min"]), "min")
        _check_bounds(des_warnings, f"Desorption ({eluent_cat})", des_el, "Elution_Temperature_C", float(params["Elution_Temperature_C"]), "°C")
        _check_bounds(des_warnings, f"Desorption ({eluent_cat})", des_el, "Loaded_Tb_mgg", float(sim_out["Effective_Loaded_Tb_mgg"]), "mg/g")

    if fg_fam not in set(des_df["FG_Family"].unique()):
        des_warnings.append({
            "Domain": "Desorption",
            "Parameter": "FG_Family",
            "Input": str(fg_fam),
            "Empirical_Range": ", ".join(sorted(des_df["FG_Family"].unique())),
            "Status": "EXTRAPOLATION_MATERIAL",
        })

    # 3. Selectivity Domain per FG_Family (Indicative Only)
    sel_fg = sel_df[sel_df["FG_Family"] == fg_fam]
    if sel_fg.empty:
        sel_warnings.append({
            "Domain": "Selectivity",
            "Parameter": "FG_Family",
            "Input": str(fg_fam),
            "Empirical_Range": ", ".join(sorted(sel_df["FG_Family"].unique())),
            "Status": "EXTRAPOLATION_MATERIAL",
        })
    else:
        _check_bounds(sel_warnings, f"Selectivity ({fg_fam})", sel_fg, "Effective_pH", float(sim_out["Effective_pH"]))
        _check_bounds(sel_warnings, f"Selectivity ({fg_fam})", sel_fg, "Adsorbent_Dose_gL", float(params["Adsorbent_Dose_gL"]), "g/L")
        _check_bounds(sel_warnings, f"Selectivity ({fg_fam})", sel_fg, "Initial_Tb_mgL", float(params["Initial_Tb_mgL"]), "mg/L")

    return {
        "adsorption": ads_warnings,
        "desorption": des_warnings,
        "selectivity": sel_warnings,
        "all": ads_warnings + des_warnings + sel_warnings,
    }


@st.cache_data(show_spinner="Menjalankan batch What-If pH Sweep...", max_entries=64)
def run_ph_sensitivity_sweep(
    ads_type: str,
    fg_family: str,
    acid_type: str,
    matrix_val: str,
    sys_type: str,
    temp_c: float,
    contact_time_min: float,
    dose_gl: float,
    init_tb: float,
    init_tot_ree: float,
    _artifacts: dict,
) -> pd.DataFrame:
    """Jalankan pH sensitivity sweep menggunakan batch prediction satu DataFrame."""
    ads_df = _artifacts["ads_clean"]
    models = _artifacts["models"]
    metas = _artifacts["metas"]

    fg_text, ps_um = _resolve_fg_text(ads_df, ads_type, fg_family)
    ads_fg = ads_df[ads_df["FG_Family"] == fg_family]
    ph_lo = float(ads_fg["Effective_pH"].min()) if not ads_fg.empty else 1.0
    ph_hi = float(ads_fg["Effective_pH"].max()) if not ads_fg.empty else 8.0
    if np.isclose(ph_lo, ph_hi):
        ph_lo, ph_hi = max(0.5, ph_lo - 1.0), min(8.5, ph_hi + 1.0)
    ph_grid = np.linspace(ph_lo, ph_hi, 15)

    rows = []
    for pv in ph_grid:
        if pv < 1.0:
            acid_m = float(10.0 ** (-pv))
            a_type = "HNO3" if acid_type == "None" else acid_type
            notes_str = f"{acid_m:.4f} M {a_type}"
            raw_ph = np.nan
        else:
            notes_str = ""
            raw_ph = float(pv)
        rows.append({
            "Adsorbent_Type": ads_type,
            "Functional_Group": fg_text,
            "Particle_Size_Value": ps_um,
            "Particle_Size_Unit": "um",
            "System_Type": sys_type,
            "Matrix": matrix_val,
            "pH": raw_ph,
            "Temperature_C": float(temp_c),
            "Contact_Time_min": float(contact_time_min),
            "Adsorbent_Dose_gL": float(dose_gl),
            "Initial_Tb_mgL": float(init_tb),
            "Initial_Total_REE_mgL": float(init_tot_ree) if sys_type == "Multicomponent" else np.nan,
            "Notes": notes_str,
        })

    feat_batch = engineer_adsorption_selectivity(pd.DataFrame(rows), is_selectivity=False)
    rem_preds = _predict_batch(models["tb_removal"], feat_batch, metas["tb_removal"])
    cap_preds = _predict_batch(models["tb_capacity"], feat_batch, metas["tb_capacity"])

    return pd.DataFrame({
        "Effective_pH": np.round(ph_grid, 2),
        "Pred_Tb_Removal_pct": np.round(rem_preds, 2),
        "Pred_Tb_Capacity_mgg": np.round(cap_preds, 2),
    })


@st.cache_data(show_spinner="Menjalankan Automated Elution Sweep (batch)...", max_entries=64)
def run_automated_elution_sweep(
    ads_type: str,
    fg_family: str,
    matrix_val: str,
    dose_gl: float,
    pred_removal_pct: float,
    effective_loaded_tb_mgg: float,
    ads_in_domain: bool,
    _artifacts: dict,
) -> pd.DataFrame:
    """Uji seluruh variasi Eluent_Category, konsentrasi, waktu, dan suhu dalam 1 batch DataFrame."""
    ads_df = _artifacts["ads_clean"]
    des_df = _artifacts["des_clean"]
    models = _artifacts["models"]
    metas = _artifacts["metas"]

    fg_text, _ = _resolve_fg_text(ads_df, ads_type, fg_family)
    fg_in_des = fg_family in set(des_df["FG_Family"].unique())
    global_med_time = float(des_df["Elution_Time_min"].median())

    raw_rows = []
    meta_rows = []

    for eluent_cat in sorted(des_df["Eluent_Category"].dropna().unique()):
        des_el = des_df[des_df["Eluent_Category"] == eluent_cat]
        eluent_text = _resolve_eluent_text(des_df, eluent_cat)

        conc_grid = _empirical_grid(des_el["Eluent_Concentration_molL"], 5, log_space=True)
        time_series = des_el["Elution_Time_min"] if des_el["Elution_Time_min"].notna().any() else pd.Series([global_med_time])
        time_grid = _empirical_grid(time_series, 5, log_space=True)
        temp_grid = _empirical_grid(des_el["Elution_Temperature_C"], 3)

        loaded_min = float(des_el["Loaded_Tb_mgg"].min())
        loaded_max = float(des_el["Loaded_Tb_mgg"].max())
        loaded_ok = (effective_loaded_tb_mgg >= loaded_min - 1e-6) and (effective_loaded_tb_mgg <= loaded_max + 1e-6)
        des_in_dom = bool(fg_in_des and loaded_ok)

        for conc in conc_grid:
            for t_min in time_grid:
                for t_c in temp_grid:
                    raw_rows.append({
                        "Adsorbent_Type": ads_type,
                        "Functional_Group": fg_text,
                        "Matrix": matrix_val,
                        "Loaded_Tb_mgg": float(effective_loaded_tb_mgg),
                        "Eluent_Type": eluent_text,
                        "Eluent_Concentration_molL": float(conc),
                        "Elution_Temperature_C": float(t_c),
                        "Elution_Time_min": float(t_min),
                        "Adsorbent_Dose_gL": float(dose_gl),
                    })
                    meta_rows.append({
                        "Eluent_Category": eluent_cat,
                        "Eluent_Concentration_molL": round(float(conc), 4),
                        "Elution_Time_min": round(float(t_min), 1),
                        "Elution_Temperature_C": round(float(t_c), 1),
                        "Loaded_Tb_mgg": round(float(effective_loaded_tb_mgg), 3),
                        "Desorption_In_Domain": des_in_dom,
                        "Zero_Extrapolation_Ads_Des": bool(ads_in_domain and des_in_dom),
                    })

    if not raw_rows:
        return pd.DataFrame()

    feat_des_batch = engineer_desorption(pd.DataFrame(raw_rows))
    des_preds = _predict_batch(models["tb_desorption"], feat_des_batch, metas["tb_desorption"])

    res_df = pd.DataFrame(meta_rows)
    res_df["Pred_Tb_Removal_pct"] = round(float(pred_removal_pct), 2)
    res_df["Pred_Tb_Desorption_pct"] = np.round(des_preds, 2)
    res_df["Est_Net_Recovery_pct"] = np.round((float(pred_removal_pct) * des_preds) / 100.0, 2)
    res_df["Domain_Guardrail"] = np.where(
        res_df["Zero_Extrapolation_Ads_Des"],
        "IN-DOMAIN (0 Extrapolation)",
        np.where(res_df["Desorption_In_Domain"], "ADSORPTION EXTRAPOLATION", "DESORPTION EXTRAPOLATION"),
    )

    res_df = res_df.sort_values(
        ["Zero_Extrapolation_Ads_Des", "Est_Net_Recovery_pct", "Eluent_Concentration_molL", "Elution_Time_min"],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)
    res_df.insert(0, "Rank", range(1, len(res_df) + 1))
    return res_df


@st.cache_data(show_spinner="Menjalankan End-to-End Integrated Optimization (Same Material)...", max_entries=8)
def run_integrated_end_to_end_optimization(_artifacts: dict) -> pd.DataFrame:
    """
    Cari Top-10 kombinasi End-to-End menggunakan material (Adsorbent_Type & FG_Family)
    yang SAMA dari adsorpsi hingga desorpsi, memaksimalkan Est_Net_Recovery_pct
    dengan constraint 0 ekstrapolasi pada domain Adsorption dan Desorption.
    """
    ads_df = _artifacts["ads_clean"]
    des_df = _artifacts["des_clean"]
    models = _artifacts["models"]
    metas = _artifacts["metas"]

    ads_pairs = set(zip(ads_df["Adsorbent_Type"], ads_df["FG_Family"]))
    des_pairs = set(zip(des_df["Adsorbent_Type"], des_df["FG_Family"]))
    shared_pairs = sorted(ads_pairs & des_pairs)

    global_med_temp = float(ads_df["Temperature_C"].median())
    global_med_c0 = float(ads_df["Initial_Tb_mgL"].median())
    global_med_des_time = float(des_df["Elution_Time_min"].median())

    # Tahap 1: Bangun seluruh kandidat adsorpsi dalam 1 batch DataFrame untuk material yang sama
    ads_raw_rows = []
    ads_meta_rows = []

    for ads_type, fg_fam in shared_pairs:
        ads_sub = ads_df[(ads_df["Adsorbent_Type"] == ads_type) & (ads_df["FG_Family"] == fg_fam)]
        fg_text, ps_um = _resolve_fg_text(ads_df, ads_type, fg_fam)

        temp_grid = _empirical_grid(
            ads_sub["Temperature_C"] if ads_sub["Temperature_C"].notna().any() else pd.Series([global_med_temp]),
            3,
        )
        dose_grid = _empirical_grid(ads_sub["Adsorbent_Dose_gL"], 3, log_space=True)
        time_grid = _empirical_grid(ads_sub["Contact_Time_min"], 3, log_space=True)
        c0_grid = _empirical_grid(
            ads_sub["Initial_Tb_mgL"] if ads_sub["Initial_Tb_mgL"].notna().any() else pd.Series([global_med_c0]),
            3,
            log_space=True,
        )

        ceil_s = ads_sub["Tb_Loading_Ceiling_mgg"].dropna()
        ceil_lo = float(ceil_s.min()) if not ceil_s.empty else 0.0
        ceil_hi = float(ceil_s.max()) if not ceil_s.empty else np.inf

        acid_regimes = []
        non_acid = ads_sub[ads_sub["Acid_Molarity_M"] == 0]
        if not non_acid.empty and non_acid["Effective_pH"].notna().any():
            for ph_v in _empirical_grid(non_acid["Effective_pH"], 4):
                acid_regimes.append((float(ph_v), 0.0, "None", ""))

        pos_acid = ads_sub[ads_sub["Acid_Molarity_M"] > 0]
        if not pos_acid.empty:
            a_mode = str(pos_acid["Acid_Type"].mode().iloc[0])
            for m_v in _empirical_grid(pos_acid["Acid_Molarity_M"], 3, log_space=True):
                acid_regimes.append((float(-np.log10(m_v)), float(m_v), a_mode, f"{m_v:.4f} M {a_mode}"))

        if not acid_regimes:
            acid_regimes.append((float(ads_df["Effective_pH"].median()), 0.0, "None", ""))

        # Kombinasi (System_Type, Matrix) empiris yang muncul pada material ini
        sys_mat_combos = []
        for (st_val, mat_val), sm_grp in ads_sub.groupby(["System_Type", "Matrix"]):
            tot_med = (
                float(sm_grp["Initial_Total_REE_mgL"].median())
                if sm_grp["Initial_Total_REE_mgL"].notna().any()
                else np.nan
            )
            sys_mat_combos.append((str(st_val), str(mat_val), tot_med))

        for eff_ph, acid_m, acid_type, notes_str in acid_regimes:
            for dose in dose_grid:
                for t_min in time_grid:
                    for temp_c in temp_grid:
                        for c0 in c0_grid:
                            ceiling = c0 / dose
                            if ceiling < ceil_lo - 1e-6 or ceiling > ceil_hi + 1e-6:
                                continue
                            for st_val, mat_val, tot_med in sys_mat_combos:
                                tot_ree = max(tot_med, c0) if (st_val == "Multicomponent" and np.isfinite(tot_med)) else np.nan
                                ads_raw_rows.append({
                                    "Adsorbent_Type": ads_type,
                                    "Functional_Group": fg_text,
                                    "Particle_Size_Value": ps_um,
                                    "Particle_Size_Unit": "um",
                                    "System_Type": st_val,
                                    "Matrix": mat_val,
                                    "pH": np.nan if acid_m > 0 else eff_ph,
                                    "Temperature_C": float(temp_c),
                                    "Contact_Time_min": float(t_min),
                                    "Adsorbent_Dose_gL": float(dose),
                                    "Initial_Tb_mgL": float(c0),
                                    "Initial_Total_REE_mgL": tot_ree,
                                    "Notes": notes_str,
                                })
                                ads_meta_rows.append({
                                    "Adsorbent_Type": ads_type,
                                    "FG_Family": fg_fam,
                                    "Functional_Group": fg_text,
                                    "Matrix": mat_val,
                                    "System_Type": st_val,
                                    "Acid_Type": acid_type,
                                    "Effective_pH": round(eff_ph, 2),
                                    "Acid_Molarity_M": round(acid_m, 3),
                                    "Adsorbent_Dose_gL": round(float(dose), 3),
                                    "Contact_Time_min": round(float(t_min), 1),
                                    "Temperature_C": round(float(temp_c), 1),
                                    "Initial_Tb_mgL": round(float(c0), 2),
                                    "Tb_Loading_Ceiling_mgg": round(float(ceiling), 2),
                                })

    if not ads_raw_rows:
        return pd.DataFrame()

    raw_ads_df = pd.DataFrame(ads_raw_rows)
    feat_ads_batch = engineer_adsorption_selectivity(raw_ads_df.copy(), is_selectivity=False)
    feat_sel_batch = engineer_adsorption_selectivity(raw_ads_df.copy(), is_selectivity=True)

    ads_eval_df = pd.DataFrame(ads_meta_rows)
    ads_eval_df["Pred_Tb_Removal_pct"] = _predict_batch(models["tb_removal"], feat_ads_batch, metas["tb_removal"])
    ads_eval_df["Pred_Tb_Capacity_mgg"] = _predict_batch(models["tb_capacity"], feat_ads_batch, metas["tb_capacity"])
    ads_eval_df["Pred_log10_Alpha_Tb_Eu"] = _predict_batch(models["alpha_tb_eu"], feat_sel_batch, metas["alpha_tb_eu"])
    ads_eval_df["Pred_log10_Alpha_Tb_La"] = _predict_batch(models["alpha_tb_la"], feat_sel_batch, metas["alpha_tb_la"])

    # Ambil kandidat adsorpsi terbaik per material (top removal & top capacity) agar batch desorpsi tetap sangat cepat
    top_ads_chunks = []
    for (_, _), grp in ads_eval_df.groupby(["Adsorbent_Type", "FG_Family"]):
        top_r = grp.nlargest(10, "Pred_Tb_Removal_pct")
        top_c = grp.nlargest(6, "Pred_Tb_Capacity_mgg")
        top_ads_chunks.append(pd.concat([top_r, top_c]).drop_duplicates())
    shortlisted_ads = pd.concat(top_ads_chunks, ignore_index=True)

    # Tahap 2: Pasangkan dengan kondisi desorpsi untuk material SAMA, ketat di dalam empirical bounds
    des_raw_rows = []
    e2e_meta_rows = []

    for _, arow in shortlisted_ads.iterrows():
        ads_type = arow["Adsorbent_Type"]
        fg_fam = arow["FG_Family"]
        des_mat = des_df[(des_df["Adsorbent_Type"] == ads_type) & (des_df["FG_Family"] == fg_fam)]
        loaded_tb = max(float(arow["Pred_Tb_Capacity_mgg"]), 0.05)

        for eluent_cat, des_sub in des_mat.groupby("Eluent_Category"):
            # Constraint ketat: Loaded_Tb_mgg hasil adsorpsi wajib masuk rentang empiris Eluent_Category
            des_el_global = des_df[des_df["Eluent_Category"] == eluent_cat]
            l_lo, l_hi = float(des_el_global["Loaded_Tb_mgg"].min()), float(des_el_global["Loaded_Tb_mgg"].max())
            if loaded_tb < l_lo - 1e-6 or loaded_tb > l_hi + 1e-6:
                continue

            eluent_text = _resolve_eluent_text(des_df, str(eluent_cat))
            conc_grid = _empirical_grid(des_sub["Eluent_Concentration_molL"], 4, log_space=True)
            time_series = des_sub["Elution_Time_min"] if des_sub["Elution_Time_min"].notna().any() else pd.Series([global_med_des_time])
            time_grid = _empirical_grid(time_series, 4, log_space=True)
            temp_grid = _empirical_grid(des_sub["Elution_Temperature_C"], 2)

            # Gunakan dosis adsorpsi jika masuk rentang empiris desorpsi material, else median dosis desorpsi material
            d_lo, d_hi = float(des_sub["Adsorbent_Dose_gL"].min()), float(des_sub["Adsorbent_Dose_gL"].max())
            des_dose = float(arow["Adsorbent_Dose_gL"])
            if des_dose < d_lo - 1e-6 or des_dose > d_hi + 1e-6:
                des_dose = float(des_sub["Adsorbent_Dose_gL"].median())

            for conc in conc_grid:
                for e_time in time_grid:
                    for e_temp in temp_grid:
                        des_raw_rows.append({
                            "Adsorbent_Type": ads_type,
                            "Functional_Group": arow["Functional_Group"],
                            "Matrix": arow["Matrix"],
                            "Loaded_Tb_mgg": loaded_tb,
                            "Eluent_Type": eluent_text,
                            "Eluent_Concentration_molL": float(conc),
                            "Elution_Temperature_C": float(e_temp),
                            "Elution_Time_min": float(e_time),
                            "Adsorbent_Dose_gL": des_dose,
                        })
                        e2e_meta_rows.append({
                            "Adsorbent_Type": ads_type,
                            "FG_Family": fg_fam,
                            "Matrix": arow["Matrix"],
                            "Effective_pH": arow["Effective_pH"],
                            "Adsorbent_Dose_gL": arow["Adsorbent_Dose_gL"],
                            "Contact_Time_min": arow["Contact_Time_min"],
                            "Temperature_C": arow["Temperature_C"],
                            "Initial_Tb_mgL": arow["Initial_Tb_mgL"],
                            "Eluent_Category": str(eluent_cat),
                            "Eluent_Concentration_molL": round(float(conc), 4),
                            "Elution_Time_min": round(float(e_time), 1),
                            "Elution_Temperature_C": round(float(e_temp), 1),
                            "Pred_Tb_Removal_pct": round(float(arow["Pred_Tb_Removal_pct"]), 2),
                            "Pred_Tb_Capacity_mgg": round(float(arow["Pred_Tb_Capacity_mgg"]), 2),
                            "Pred_Alpha_Tb_Eu_Indicative": round(float(10.0 ** arow["Pred_log10_Alpha_Tb_Eu"]), 2),
                            "Pred_Alpha_Tb_La_Indicative": round(float(10.0 ** arow["Pred_log10_Alpha_Tb_La"]), 2),
                        })

    if not des_raw_rows:
        return pd.DataFrame()

    feat_des_batch = engineer_desorption(pd.DataFrame(des_raw_rows))
    des_preds = _predict_batch(models["tb_desorption"], feat_des_batch, metas["tb_desorption"])

    e2e_df = pd.DataFrame(e2e_meta_rows)
    e2e_df["Pred_Tb_Desorption_pct"] = np.round(des_preds, 2)
    e2e_df["Est_Net_Recovery_pct"] = np.round(
        (e2e_df["Pred_Tb_Removal_pct"] * e2e_df["Pred_Tb_Desorption_pct"]) / 100.0, 2
    )
    e2e_df["Domain_Status"] = "IN-DOMAIN (Ads & Des)"

    e2e_df = e2e_df.sort_values(
        ["Est_Net_Recovery_pct", "Pred_Tb_Capacity_mgg", "Eluent_Concentration_molL", "Elution_Time_min"],
        ascending=[False, False, True, True],
    ).drop_duplicates(
        subset=[
            "Adsorbent_Type", "FG_Family", "Effective_pH", "Adsorbent_Dose_gL",
            "Initial_Tb_mgL", "Eluent_Category", "Eluent_Concentration_molL", "Elution_Time_min",
        ]
    ).head(10).reset_index(drop=True)
    e2e_df.insert(0, "Rank", range(1, len(e2e_df) + 1))
    return e2e_df


def build_paper_ready_export(
    params: dict,
    sim_out: dict,
    ad_result: dict[str, list[dict]],
) -> tuple[str, str]:
    """Hasilkan ringkasan simulasi aktif dalam format CSV dan Markdown siap paper ilmiah."""
    ads_status = "IN-DOMAIN" if not ad_result["adsorption"] else f"EXTRAPOLATION ({len(ad_result['adsorption'])} params)"
    des_status = "IN-DOMAIN" if not ad_result["desorption"] else f"EXTRAPOLATION ({len(ad_result['desorption'])} params)"
    sel_status = (
        "IN-DOMAIN (Indicative Only)"
        if not ad_result["selectivity"]
        else f"EXTRAPOLATION ({len(ad_result['selectivity'])} params — Indicative Only)"
    )

    summary_rows = [
        ("Input — Material", "Adsorbent_Type", params["Adsorbent_Type"], ""),
        ("Input — Material", "FG_Family", params["FG_Family"], ""),
        ("Input — Adsorption", "Medium_Mode", params["Medium_Mode"], ""),
        ("Input — Adsorption", "Effective_pH", sim_out["Effective_pH"], "pH units"),
        ("Input — Adsorption", "Acid_Type", params["Acid_Type"], ""),
        ("Input — Adsorption", "Acid_Molarity_M", params["Acid_Molarity_M"], "mol/L"),
        ("Input — Adsorption", "Matrix", params["Matrix"], ""),
        ("Input — Adsorption", "System_Type", params["System_Type"], ""),
        ("Input — Adsorption", "Temperature_C", params["Temperature_C"], "°C"),
        ("Input — Adsorption", "Contact_Time_min", params["Contact_Time_min"], "min"),
        ("Input — Adsorption", "Adsorbent_Dose_gL", params["Adsorbent_Dose_gL"], "g/L"),
        ("Input — Adsorption", "Initial_Tb_mgL", params["Initial_Tb_mgL"], "mg/L"),
        ("Input — Adsorption", "Initial_Total_REE_mgL", params["Initial_Total_REE_mgL"], "mg/L"),
        ("Input — Adsorption", "Tb_Loading_Ceiling_mgg", sim_out["Tb_Loading_Ceiling_mgg"], "mg/g"),
        ("Input — Desorption", "Eluent_Category", params["Eluent_Category"], ""),
        ("Input — Desorption", "Eluent_Concentration_molL", params["Eluent_Concentration_molL"], "mol/L"),
        ("Input — Desorption", "Elution_Time_min", params["Elution_Time_min"], "min"),
        ("Input — Desorption", "Elution_Temperature_C", params["Elution_Temperature_C"], "°C"),
        ("Input — Desorption", "Effective_Loaded_Tb_mgg", sim_out["Effective_Loaded_Tb_mgg"], "mg/g"),
        ("Predicted Output", "Tb_Removal_pct", sim_out["Tb_Removal_pct"], "%"),
        ("Predicted Output", "Tb_Capacity_mgg", sim_out["Tb_Capacity_mgg"], "mg/g"),
        ("Predicted Output", "Tb_Desorption_Efficiency_pct", sim_out["Tb_Desorption_Efficiency_pct"], "%"),
        ("Predicted Output", "Est_Net_Recovery_pct", sim_out["Net_Recovery_pct"], "%"),
        ("Predicted Output (Indicative)", "Alpha_Tb_Eu", sim_out["Alpha_Tb_Eu"], f"log10 = {sim_out['log10_Alpha_Tb_Eu']} (n=4 studies, indicative only)"),
        ("Predicted Output (Indicative)", "Alpha_Tb_La", sim_out["Alpha_Tb_La"], f"log10 = {sim_out['log10_Alpha_Tb_La']} (n=4 studies, indicative only)"),
        ("Applicability Domain", "Adsorption_Domain", ads_status, ""),
        ("Applicability Domain", "Desorption_Domain", des_status, ""),
        ("Applicability Domain", "Selectivity_Domain", sel_status, "Indicative Only"),
    ]
    export_df = pd.DataFrame(summary_rows, columns=["Section", "Parameter", "Value", "Unit_or_Notes"])
    csv_str = export_df.to_csv(index=False)

    md_lines = [
        "# PHOSPHOR-RESCUE-ML — Paper-Ready Simulation Summary",
        "",
        "## 1. Operating & Material Input Parameters",
        "",
        "| Stage | Parameter | Value | Unit / Notes |",
        "|---|---|---|---|",
    ]
    for sec, param, val, note in summary_rows:
        if sec.startswith("Input"):
            md_lines.append(f"| {sec} | `{param}` | {val} | {note} |")

    md_lines.extend([
        "",
        "## 2. Predicted End-to-End Performance",
        "",
        "| Metric | Predicted Value | Unit / Notes |",
        "|---|---:|---|",
        f"| **Tb Removal Efficiency** | `{sim_out['Tb_Removal_pct']:.2f}` | % |",
        f"| **Tb Uptake Capacity** | `{sim_out['Tb_Capacity_mgg']:.2f}` | mg/g |",
        f"| **Tb Desorption Efficiency** | `{sim_out['Tb_Desorption_Efficiency_pct']:.2f}` | % |",
        f"| **Estimated Net Recovery** | `{sim_out['Net_Recovery_pct']:.2f}` | % (`Removal × Desorption / 100`) |",
        f"| **Alpha Tb/Eu** *(Indicative)* | `{sim_out['Alpha_Tb_Eu']:.3f}` | $\\log_{{10}} = {sim_out['log10_Alpha_Tb_Eu']:.4f}$ |",
        f"| **Alpha Tb/La** *(Indicative)* | `{sim_out['Alpha_Tb_La']:.3f}` | $\\log_{{10}} = {sim_out['log10_Alpha_Tb_La']:.4f}$ |",
        "",
        "## 3. Applicability Domain Audit",
        "",
        f"- **Adsorption Domain:** {ads_status}",
        f"- **Desorption Domain:** {des_status}",
        f"- **Selectivity Domain:** {sel_status}",
        "",
        f"> **Methodological Transparency:** {SELECTIVITY_CAVEAT_TEXT}",
    ])
    return csv_str, "\n".join(md_lines)


# =============================================================================
# 3. KOMPONEN TIAP TAB DASHBOARD
# =============================================================================
def render_tab_explorer(art: dict) -> None:
    st.subheader("Eksplorasi Dataset & Basis Literatur (P001–P028)")

    ads_df, sel_df, des_df = art["ads_clean"], art["sel_clean"], art["des_clean"]
    all_studies = sorted(set(ads_df["Study_ID"]).union(sel_df["Study_ID"]).union(des_df["Study_ID"]))

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Jurnal Unik Terkurasi", f"{len(all_studies)}")
    k2.metric("Sampel Adsorpsi", f"{len(ads_df)}", f"{ads_df['Study_ID'].nunique()} studi")
    k3.metric("Sampel Selektivitas", f"{len(sel_df)}", f"{sel_df['Study_ID'].nunique()} studi")
    k4.metric("Sampel Desorpsi", f"{len(des_df)}", f"{des_df['Study_ID'].nunique()} studi")

    domain_choice = st.radio(
        "Pilih Domain Dataset:",
        ["Adsorption", "Selectivity", "Desorption"],
        horizontal=True,
    )
    if domain_choice == "Adsorption":
        df = ads_df.copy()
        y_options = ["Tb_Removal_pct", "Tb_Capacity_mgg"]
        x_default = "Effective_pH"
    elif domain_choice == "Selectivity":
        df = sel_df.copy()
        df["log10_Alpha_Tb_Eu"] = np.where(df["Alpha_Tb_Eu"] > 0, np.log10(df["Alpha_Tb_Eu"]), np.nan)
        df["log10_Alpha_Tb_La"] = np.where(df["Alpha_Tb_La"] > 0, np.log10(df["Alpha_Tb_La"]), np.nan)
        y_options = ["log10_Alpha_Tb_Eu", "log10_Alpha_Tb_La", "Alpha_Tb_Eu", "Alpha_Tb_La"]
        x_default = "Effective_pH"
    else:
        df = des_df.copy()
        y_options = ["Tb_Desorption_Efficiency_pct", "Retention_After_Cycles_pct"]
        x_default = "Eluent_Concentration_molL"

    f1, f2, f3, f4 = st.columns(4)
    sel_studies = f1.multiselect("Filter Study_ID", sorted(df["Study_ID"].unique()), default=[])
    sel_types = f2.multiselect("Filter Adsorbent_Type", sorted(df["Adsorbent_Type"].unique()), default=[])
    sel_fgs = f3.multiselect("Filter FG_Family", sorted(df["FG_Family"].unique()), default=[])
    sel_matrices = f4.multiselect("Filter Matrix", sorted(df["Matrix"].dropna().unique()), default=[])

    filt = df.copy()
    if sel_studies:
        filt = filt[filt["Study_ID"].isin(sel_studies)]
    if sel_types:
        filt = filt[filt["Adsorbent_Type"].isin(sel_types)]
    if sel_fgs:
        filt = filt[filt["FG_Family"].isin(sel_fgs)]
    if sel_matrices:
        filt = filt[filt["Matrix"].isin(sel_matrices)]

    c1, c2 = st.columns(2)
    y_col = c1.selectbox("Variabel Target", y_options, index=0)
    color_col = c2.selectbox(
        "Warna Plot",
        [c for c in ["FG_Family", "Study_ID", "Adsorbent_Type", "Matrix", "Eluent_Category"] if c in filt.columns],
        index=0,
    )

    plot_df = filt.dropna(subset=[y_col]).copy()
    st.caption(f"Menampilkan **{len(plot_df)}** baris valid untuk `{y_col}` dari **{plot_df['Study_ID'].nunique()}** studi.")

    if not plot_df.empty:
        col_left, col_right = st.columns(2)
        fig_dist = px.histogram(
            plot_df,
            x=y_col,
            color=color_col,
            marginal="box",
            nbins=20,
            title=f"Distribusi {y_col} ({domain_choice})",
        )
        col_left.plotly_chart(fig_dist, width="stretch")

        x_plot = x_default if x_default in plot_df.columns else plot_df.select_dtypes(include="number").columns[0]
        fig_scat = px.scatter(
            plot_df,
            x=x_plot,
            y=y_col,
            color=color_col,
            hover_data=[c for c in ["Study_ID", "Adsorbent", "Matrix", "Adsorbent_Dose_gL"] if c in plot_df.columns],
            title=f"{y_col} vs {x_plot}",
        )
        col_right.plotly_chart(fig_scat, width="stretch")

    with st.expander("Tabel Data Terfilter & Audit EDA (`03_Clean_Data/`)"):
        st.dataframe(filt, width="stretch", height=280)
        st.markdown("**Ringkasan Target EDA (`eda_target_summary.csv`)**")
        st.dataframe(art["eda_target"], width="stretch", hide_index=True)
        st.markdown("**Audit Missing Value (`eda_missing_audit.csv`)**")
        st.dataframe(art["eda_missing"], width="stretch", hide_index=True)


def render_tab_simulator(art: dict) -> None:
    st.subheader("Simulator Proses End-to-End Tb³⁺ (Adsorpsi → Selektivitas → Desorpsi)")

    ads_df = art["ads_clean"]
    des_df = art["des_clean"]

    mat_pairs = (
        ads_df.groupby(["Adsorbent_Type", "FG_Family"]).size().reset_index(name="n")
        .sort_values(["FG_Family", "Adsorbent_Type"])
    )
    pair_labels = [f"{r['Adsorbent_Type']}  |  {r['FG_Family']} (n={r['n']})" for _, r in mat_pairs.iterrows()]
    acid_options = sorted([a for a in ads_df["Acid_Type"].dropna().unique() if a != "None"]) or ["HNO3", "HCl", "H2SO4"]
    eluent_options = sorted(des_df["Eluent_Category"].dropna().unique())
    matrix_options = sorted(ads_df["Matrix"].dropna().unique())
    sys_options = sorted(ads_df["System_Type"].dropna().unique())

    col_in, col_out = st.columns([1.05, 1.35], gap="large")

    with col_in:
        st.markdown("#### 1. Material & Kondisi Medium")
        use_preset = st.checkbox("Gunakan pasangan empiris (Adsorbent_Type + FG_Family)", value=True)
        if use_preset:
            default_idx = next((i for i, lbl in enumerate(pair_labels) if "Magnetic Biopolymer" in lbl), 0)
            chosen_lbl = st.selectbox("Pasangan Material Empiris", pair_labels, index=default_idx)
            chosen_row = mat_pairs.iloc[pair_labels.index(chosen_lbl)]
            ads_type = str(chosen_row["Adsorbent_Type"])
            fg_family = str(chosen_row["FG_Family"])
        else:
            ads_type = st.selectbox("Adsorbent_Type", sorted(ads_df["Adsorbent_Type"].unique()))
            fg_family = st.selectbox("FG_Family", sorted(ads_df["FG_Family"].unique()))

        medium_mode = st.radio(
            "Rezim Keasaman Medium",
            ["pH-controlled (Buffer/Mild)", "Strong Acid (Molarity)"],
            horizontal=True,
        )
        if medium_mode == "Strong Acid (Molarity)":
            acid_type = st.selectbox("Acid_Type", acid_options, index=0)
            acid_m_max = float(ads_df["Acid_Molarity_M"].max()) if ads_df["Acid_Molarity_M"].max() > 0 else 15.9
            acid_m = st.slider("Acid_Molarity_M (mol/L)", 0.1, acid_m_max, min(1.0, acid_m_max), step=0.1)
            ph_val = float(-np.log10(acid_m))
            st.caption(f"Effective_pH terhitung otomatis: `{ph_val:.2f}`")
        else:
            acid_type = "None"
            acid_m = 0.0
            ph_val = st.slider("pH Larutan", 0.5, 8.5, 5.5, step=0.1)

        c_m1, c_m2 = st.columns(2)
        matrix_val = c_m1.selectbox("Matrix", matrix_options, index=matrix_options.index("Synthetic") if "Synthetic" in matrix_options else 0)
        sys_type = c_m2.selectbox("System_Type", sys_options, index=sys_options.index("Single") if "Single" in sys_options else 0)

        c_op1, c_op2 = st.columns(2)
        temp_c = c_op1.slider("Temperature_C (°C)", 0.0, 60.0, 35.0, step=1.0)
        dose_gl = c_op2.number_input("Adsorbent_Dose_gL (g/L)", min_value=0.1, max_value=100.0, value=1.4, step=0.1)

        c_op3, c_op4 = st.columns(2)
        time_min = c_op3.number_input("Contact_Time_min (menit)", min_value=2.0, max_value=2500.0, value=120.0, step=10.0)
        init_tb = c_op4.number_input("Initial_Tb_mgL (mg/L)", min_value=0.1, max_value=11000.0, value=30.0, step=1.0)

        if sys_type == "Multicomponent":
            init_tot_ree = st.number_input(
                "Initial_Total_REE_mgL (mg/L)",
                min_value=float(init_tb),
                max_value=50000.0,
                value=max(float(init_tb) * 4.0, float(init_tb) + 10.0),
                step=5.0,
            )
        else:
            init_tot_ree = float(init_tb)

        st.markdown("#### 2. Kondisi Elusi / Desorpsi")
        c_d1, c_d2 = st.columns(2)
        eluent_default = eluent_options.index("Mineral_Acid") if "Mineral_Acid" in eluent_options else 0
        eluent_cat = c_d1.selectbox("Eluent_Category", eluent_options, index=eluent_default)
        eluent_conc = c_d2.number_input("Eluent_Concentration_molL (mol/L)", min_value=0.01, max_value=2.0, value=0.4, step=0.05)

        c_d3, c_d4 = st.columns(2)
        elution_time = c_d3.number_input("Elution_Time_min (menit)", min_value=5.0, max_value=1500.0, value=240.0, step=10.0)
        elution_temp = c_d4.slider("Elution_Temperature_C (°C)", 20.0, 35.0, 25.0, step=1.0)

        couple_cap = st.checkbox("Koppel otomatis Kapasitas Adsorpsi terprediksi -> Loaded_Tb_mgg", value=True)
        loaded_tb_manual = st.number_input(
            "Manual Loaded_Tb_mgg (jika kopel dimatikan)",
            min_value=0.1,
            max_value=100.0,
            value=13.0,
            step=0.5,
            disabled=couple_cap,
        )

    sim_params = {
        "Adsorbent_Type": ads_type,
        "FG_Family": fg_family,
        "Medium_Mode": "Strong Acid (Molarity)" if medium_mode == "Strong Acid (Molarity)" else "pH",
        "Acid_Type": acid_type,
        "Acid_Molarity_M": acid_m,
        "pH": ph_val,
        "Matrix": matrix_val,
        "System_Type": sys_type,
        "Temperature_C": temp_c,
        "Contact_Time_min": time_min,
        "Adsorbent_Dose_gL": dose_gl,
        "Initial_Tb_mgL": init_tb,
        "Initial_Total_REE_mgL": init_tot_ree,
        "Eluent_Category": eluent_cat,
        "Eluent_Concentration_molL": eluent_conc,
        "Elution_Time_min": elution_time,
        "Elution_Temperature_C": elution_temp,
        "Couple_Capacity_To_Desorption": couple_cap,
        "Loaded_Tb_mgg": loaded_tb_manual,
    }

    sim_out = predict_end_to_end(sim_params, art)
    ad_result = check_applicability_domain(sim_params, sim_out, art)

    with col_out:
        st.markdown("#### Hasil Prediksi Real-Time")
        m1, m2, m3 = st.columns(3)
        m1.metric("Tb Removal (%)", f"{sim_out['Tb_Removal_pct']:.2f}%")
        m2.metric("Tb Capacity (mg/g)", f"{sim_out['Tb_Capacity_mgg']:.2f} mg/g")
        m3.metric("Tb Desorption (%)", f"{sim_out['Tb_Desorption_Efficiency_pct']:.2f}%")

        m4, m5, m6 = st.columns(3)
        m4.metric("Alpha Tb/Eu (Indicative)", f"{sim_out['Alpha_Tb_Eu']:.2f}", f"log10 = {sim_out['log10_Alpha_Tb_Eu']:.3f}")
        m5.metric("Alpha Tb/La (Indicative)", f"{sim_out['Alpha_Tb_La']:.2f}", f"log10 = {sim_out['log10_Alpha_Tb_La']:.3f}")
        m6.metric("Est. Net Recovery", f"{sim_out['Net_Recovery_pct']:.2f}%", f"Ceiling = {sim_out['Tb_Loading_Ceiling_mgg']:.1f} mg/g")
        st.caption(f"⚠️ {SELECTIVITY_CAVEAT_TEXT}")

        # 2. Applicability Domain Guardrail terpisah per domain
        st.markdown("#### Applicability Domain Guardrail (Per Tahap)")
        b1, b2, b3 = st.columns(3)
        with b1:
            st.markdown("**Adsorption Domain**")
            if not ad_result["adsorption"]:
                st.badge("IN-DOMAIN", icon=":material/check_circle:", color="green")
            else:
                st.badge(
                    f"EXTRAPOLATION ({len(ad_result['adsorption'])})",
                    icon=":material/warning:",
                    color="orange",
                )
        with b2:
            st.markdown("**Desorption Domain**")
            if not ad_result["desorption"]:
                st.badge("IN-DOMAIN", icon=":material/check_circle:", color="green")
            else:
                st.badge(
                    f"EXTRAPOLATION ({len(ad_result['desorption'])})",
                    icon=":material/warning:",
                    color="orange",
                )
        with b3:
            st.markdown("**Selectivity Domain**")
            if not ad_result["selectivity"]:
                st.badge("IN-DOMAIN (Indicative Only)", icon=":material/info:", color="blue")
            else:
                st.badge(
                    f"EXTRAPOLATION ({len(ad_result['selectivity'])}) — Indicative Only",
                    icon=":material/warning:",
                    color="orange",
                )

        if ad_result["all"]:
            with st.expander(f"Detail Parameter Ekstrapolasi ({len(ad_result['all'])} item)", expanded=False):
                st.dataframe(pd.DataFrame(ad_result["all"]), width="stretch", hide_index=True)
        else:
            st.caption("Seluruh parameter input pada ketiga tahap berada di dalam rentang empiris [min, max].")

        # 3. Export Paper-Ready Summary (CSV & Markdown)
        st.markdown("#### Export Paper-Ready Summary (CSV & Markdown)")
        csv_export, md_export = build_paper_ready_export(sim_params, sim_out, ad_result)
        e1, e2 = st.columns(2)
        e1.download_button(
            "Export Paper-Ready Summary (CSV)",
            data=csv_export.encode("utf-8"),
            file_name="phosphor_rescue_simulation_summary.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )
        e2.download_button(
            "Export Paper-Ready Summary (Markdown)",
            data=md_export.encode("utf-8"),
            file_name="phosphor_rescue_simulation_summary.md",
            mime="text/markdown",
            icon=":material/description:",
            width="stretch",
        )

        # 4. Built-in Automated Elution Sweep (Batch + Cached, lazy via on_change="rerun")
        elution_exp = st.expander("Run Automated Elution Sweep", on_change="rerun")
        if elution_exp.open:
            with elution_exp:
                st.caption(
                    "Menguji variasi `Eluent_Category`, `Eluent_Concentration_molL`, `Elution_Time_min`, "
                    "dan `Elution_Temperature_C` dalam rentang empiris untuk kondisi adsorpsi aktif saat ini (batch prediction)."
                )
                sweep_df = run_automated_elution_sweep(
                    ads_type=ads_type,
                    fg_family=fg_family,
                    matrix_val=matrix_val,
                    dose_gl=float(dose_gl),
                    pred_removal_pct=float(sim_out["Tb_Removal_pct"]),
                    effective_loaded_tb_mgg=float(sim_out["Effective_Loaded_Tb_mgg"]),
                    ads_in_domain=len(ad_result["adsorption"]) == 0,
                    _artifacts=art,
                )
                if sweep_df.empty:
                    st.warning("Tidak ada kandidat elusi yang tersedia pada dataset desorpsi.")
                else:
                    n_zero_ext = int(sweep_df["Zero_Extrapolation_Ads_Des"].sum())
                    if n_zero_ext > 0:
                        best_sw = sweep_df[sweep_df["Zero_Extrapolation_Ads_Des"]].iloc[0]
                        st.success(
                            f"Ditemukan **{n_zero_ext}** kombinasi elusi dengan **0 ekstrapolasi (Adsorpsi & Desorpsi)**. "
                            f"Terbaik: `{best_sw['Eluent_Category']}` ({best_sw['Eluent_Concentration_molL']} mol/L, "
                            f"{best_sw['Elution_Time_min']} min, {best_sw['Elution_Temperature_C']} °C) → "
                            f"**Est. Net Recovery = {best_sw['Est_Net_Recovery_pct']:.2f}%**."
                        )
                    else:
                        st.warning(
                            "Tidak ada kombinasi dengan 0 ekstrapolasi (periksa apakah kondisi adsorpsi/material "
                            "saat ini berada di luar domain empiris Adsorpsi atau Desorpsi). Menampilkan hasil terurut terbaik:"
                        )
                    st.dataframe(sweep_df.head(15), width="stretch", hide_index=True)
                    st.download_button(
                        "Unduh Hasil Automated Elution Sweep (CSV)",
                        data=sweep_df.to_csv(index=False).encode("utf-8"),
                        file_name="automated_elution_sweep_results.csv",
                        mime="text/csv",
                        icon=":material/download:",
                    )

        # Kurva What-If Sweep terhadap Effective_pH (Batch + Cached)
        st.markdown("#### Simulasi Sensitivitas pH (What-If Sweep)")
        sw_df = run_ph_sensitivity_sweep(
            ads_type=ads_type,
            fg_family=fg_family,
            acid_type=acid_type,
            matrix_val=matrix_val,
            sys_type=sys_type,
            temp_c=float(temp_c),
            contact_time_min=float(time_min),
            dose_gl=float(dose_gl),
            init_tb=float(init_tb),
            init_tot_ree=float(init_tot_ree),
            _artifacts=art,
        )
        fig_sw = go.Figure()
        fig_sw.add_trace(go.Scatter(
            x=sw_df["Effective_pH"], y=sw_df["Pred_Tb_Removal_pct"],
            name="Tb Removal (%)", mode="lines+markers", line=dict(color="#2b6cb0", width=2.5),
        ))
        fig_sw.add_trace(go.Scatter(
            x=sw_df["Effective_pH"], y=sw_df["Pred_Tb_Capacity_mgg"],
            name="Tb Capacity (mg/g)", mode="lines+markers", yaxis="y2", line=dict(color="#c05621", width=2.5),
        ))
        fig_sw.add_vline(x=sim_out["Effective_pH"], line_dash="dash", line_color="#2f855a", annotation_text="Input Saat Ini")
        fig_sw.update_layout(
            title=f"Sensitivitas Effective_pH untuk {ads_type}",
            xaxis_title="Effective pH",
            yaxis=dict(title="Tb Removal (%)", range=[0, 105]),
            yaxis2=dict(title="Tb Capacity (mg/g)", overlaying="y", side="right"),
            legend=dict(orientation="h", y=1.12),
            height=360,
        )
        st.plotly_chart(fig_sw, width="stretch")


def render_tab_benchmark_xai(art: dict) -> None:
    st.subheader("Benchmark Model (GroupKFold / LeaveOneGroupOut) & Explainable AI (SHAP)")

    tuned_df = art["tuned_metrics"]
    tasks = sorted(tuned_df["Task"].unique())
    sel_task = st.selectbox("Pilih Task Evaluasi:", tasks, index=0)

    sub_tuned = tuned_df[tuned_df["Task"] == sel_task].copy()
    c1, c2 = st.columns(2)
    fig_r2 = px.bar(
        sub_tuned,
        x="Model",
        y=["Base_OOF_R2", "OOF_R2"],
        barmode="group",
        title=f"Perbandingan OOF R²: Baseline vs Tuned ({sel_task})",
    )
    c1.plotly_chart(fig_r2, width="stretch")

    fig_rmse = px.bar(
        sub_tuned,
        x="Model",
        y=["Base_OOF_RMSE", "OOF_RMSE"],
        barmode="group",
        title=f"Perbandingan OOF RMSE: Baseline vs Tuned ({sel_task})",
    )
    c2.plotly_chart(fig_rmse, width="stretch")

    st.dataframe(
        sub_tuned[[
            "Model", "CV_Strategy", "OOF_R2", "Base_OOF_R2", "Delta_OOF_R2",
            "OOF_RMSE", "Base_OOF_RMSE", "Delta_OOF_RMSE", "OOF_MAE", "Fold_RMSE_Mean_Std",
        ]],
        width="stretch",
        hide_index=True,
    )

    if sel_task.startswith("2"):
        st.markdown("#### Evaluasi Sekunder Selektivitas: `[INTERPOLATION ONLY — KNOWN MATERIAL]`")
        st.dataframe(art["sel_interp"], width="stretch", hide_index=True)

    st.markdown("#### Analisis Error per `Study_ID` (`tuned_per_study_errors.csv`)")
    study_err = art["study_errors"]
    task_errs = study_err[study_err["Task"] == sel_task]
    sel_err_model = st.selectbox("Pilih Model untuk Breakdown Study_ID:", sorted(task_errs["Model"].unique()))
    err_sub = task_errs[task_errs["Model"] == sel_err_model].sort_values("Study_RMSE", ascending=False)

    fig_err = px.bar(
        err_sub,
        x="Study_ID",
        y="Study_RMSE",
        color="Mean_Bias",
        color_continuous_scale="RdBu_r",
        hover_data=["N_Study", "Mean_Actual", "Mean_Pred", "Study_MAE"],
        title=f"Error & Bias per Study_ID — {sel_task} ({sel_err_model})",
    )
    st.plotly_chart(fig_err, width="stretch")

    st.markdown("#### Galeri Parity Plots & SHAP Explanations (`06_Visualization/`)")
    viz_specs = {
        "1a_Tb_Removal_pct (HistGBM)": ("1a_tb_removal_pct", "1a_Tb_Removal_pct"),
        "1b_Tb_Capacity_mgg (SVR)": ("1b_tb_capacity_mgg", "1b_Tb_Capacity_mgg"),
        "2a_log10_Alpha_Tb_Eu (ExtraTrees)": ("2a_log10_alpha_tb_eu", "2a_log10_Alpha_Tb_Eu"),
        "2b_log10_Alpha_Tb_La (CatBoost)": ("2b_log10_alpha_tb_la", "2b_log10_Alpha_Tb_La"),
        "3_Tb_Desorption_pct (XGBoost)": ("3_tb_desorption_pct", "3_Tb_Desorption_pct"),
    }
    chosen_viz = st.selectbox("Pilih Model Pemenang untuk Visualisasi Parity & SHAP:", list(viz_specs.keys()))
    slug, task_key = viz_specs[chosen_viz]

    g1, g2 = st.columns(2)
    parity_img = VIZ_DIR / f"parity_{slug}.png"
    shap_sum_img = VIZ_DIR / f"shap_summary_{slug}.png"
    shap_bar_img = VIZ_DIR / f"shap_bar_{slug}.png"
    shap_dep_img = VIZ_DIR / f"shap_dependence_{slug}.png"

    if parity_img.exists():
        g1.image(str(parity_img), caption=f"Parity Plot — {chosen_viz}", width="stretch")
    if shap_sum_img.exists():
        g2.image(str(shap_sum_img), caption=f"SHAP Beeswarm Summary — {chosen_viz}", width="stretch")

    g3, g4 = st.columns(2)
    if shap_bar_img.exists():
        g3.image(str(shap_bar_img), caption=f"SHAP Feature Importance Bar — {chosen_viz}", width="stretch")
    if shap_dep_img.exists():
        g4.image(str(shap_dep_img), caption=f"SHAP Top-3 Dependence Plots — {chosen_viz}", width="stretch")

    st.markdown("**Tabel Peringkat SHAP (`shap_feature_importance.csv`)**")
    shap_sub = art["shap_imp"][art["shap_imp"]["Task"] == task_key]
    st.dataframe(shap_sub, width="stretch", hide_index=True)

    if not art["perm_imp"].empty and task_key in set(art["perm_imp"]["Task"]):
        st.markdown("**Permutation Importance untuk Model Non-Tree (`SVR`)**")
        st.dataframe(art["perm_imp"][art["perm_imp"]["Task"] == task_key], width="stretch", hide_index=True)


def render_tab_optimization(art: dict) -> None:
    st.subheader("Optimasi Kondisi Operasi & Analisis Pareto Front (`05_Optimization/`)")

    opt_ads, opt_sel, opt_des = art["opt_ads"], art["opt_sel"], art["opt_des"]

    # 1. End-to-End Integrated Optimization (Same Material, 0 Extrapolation in Ads & Des)
    st.markdown("#### 1. End-to-End Integrated Optimization (Same Material)")
    st.caption(
        "Mencari Top-10 kondisi proses menggunakan pasangan material (`Adsorbent_Type` & `FG_Family`) yang **sama** "
        "dari tahap adsorpsi hingga desorpsi untuk memaksimalkan `Est_Net_Recovery = (Pred_Tb_Removal_pct × Pred_Tb_Desorption_pct) / 100` "
        "dengan constraint ketat **0 ekstrapolasi** pada Empirical Applicability Domain Adsorpsi dan Desorpsi."
    )
    e2e_top10 = run_integrated_end_to_end_optimization(art)
    if not e2e_top10.empty:
        best_e2e = e2e_top10.iloc[0]
        ek1, ek2, ek3, ek4 = st.columns(4)
        ek1.metric("Top-1 Material Terintegrasi", str(best_e2e["Adsorbent_Type"]), str(best_e2e["FG_Family"]))
        ek2.metric("Est. Net Recovery", f"{best_e2e['Est_Net_Recovery_pct']:.2f}%", "0 Extrapolation (Ads & Des)")
        ek3.metric("Removal / Capacity", f"{best_e2e['Pred_Tb_Removal_pct']:.1f}%", f"{best_e2e['Pred_Tb_Capacity_mgg']:.2f} mg/g")
        ek4.metric("Desorption / Eluen", f"{best_e2e['Pred_Tb_Desorption_pct']:.1f}%", f"{best_e2e['Eluent_Category']} ({best_e2e['Eluent_Concentration_molL']} M)")

        st.dataframe(e2e_top10, width="stretch", hide_index=True)
        st.caption(f"⚠️ Kolom `Pred_Alpha_Tb_Eu_Indicative` & `Pred_Alpha_Tb_La_Indicative` hanya sebagai referensi: {SELECTIVITY_CAVEAT_TEXT}")
        st.download_button(
            "Unduh optimal_end_to_end_integrated.csv",
            data=e2e_top10.to_csv(index=False).encode("utf-8"),
            file_name="optimal_end_to_end_integrated.csv",
            mime="text/csv",
            icon=":material/download:",
        )
    else:
        st.warning("Tidak ditemukan kombinasi material yang memenuhi constraint ketat pada kedua domain.")

    st.divider()
    st.markdown("#### 2. Top-10 Kondisi Adsorpsi Optimal & Pareto Front (Single-Stage)")
    c1, c2 = st.columns([1.2, 1.0])
    fig_pareto = px.scatter(
        opt_ads,
        x="Pred_Tb_Removal_pct",
        y="Pred_Tb_Capacity_mgg",
        color="Is_Pareto_Optimal",
        size="Composite_Score",
        hover_data=["Rank", "Adsorbent_Type", "Effective_pH", "Adsorbent_Dose_gL", "Contact_Time_min"],
        title="Top-10 Kondisi Adsorpsi Teroptimal (Interaktif)",
    )
    c1.plotly_chart(fig_pareto, width="stretch")

    pareto_img = VIZ_DIR / "opt_adsorption_pareto_front.png"
    if pareto_img.exists():
        c2.image(str(pareto_img), caption="Pareto Front Lengkap (Seluruh Grid Empiris)", width="stretch")

    st.dataframe(opt_ads, width="stretch", hide_index=True)
    st.download_button(
        "Unduh optimal_adsorption_conditions.csv",
        data=opt_ads.to_csv(index=False).encode("utf-8"),
        file_name="optimal_adsorption_conditions.csv",
        mime="text/csv",
        icon=":material/download:",
    )

    ads_hm = VIZ_DIR / "opt_adsorption_response_heatmap.png"
    if ads_hm.exists():
        st.image(str(ads_hm), caption="Response Surface Heatmap: Effective_pH vs Adsorbent_Dose_gL", width="stretch")

    st.divider()
    st.markdown("#### 3. Top-10 Kondisi Selektivitas Optimal (Tb/Eu & Tb/La — Indicative Only)")
    st.dataframe(opt_sel, width="stretch", hide_index=True)
    st.caption(f"⚠️ {SELECTIVITY_CAVEAT_TEXT}")
    st.download_button(
        "Unduh optimal_selectivity_conditions.csv",
        data=opt_sel.to_csv(index=False).encode("utf-8"),
        file_name="optimal_selectivity_conditions.csv",
        mime="text/csv",
        icon=":material/download:",
    )
    sel_hm = VIZ_DIR / "opt_selectivity_response_heatmap.png"
    if sel_hm.exists():
        st.image(str(sel_hm), caption="Selectivity Response Surface: Ligand Family vs Effective_pH", width="stretch")

    st.divider()
    st.markdown("#### 4. Top-10 Kondisi Desorpsi Optimal (Single-Stage)")
    st.dataframe(opt_des, width="stretch", hide_index=True)
    st.download_button(
        "Unduh optimal_desorption_conditions.csv",
        data=opt_des.to_csv(index=False).encode("utf-8"),
        file_name="optimal_desorption_conditions.csv",
        mime="text/csv",
        icon=":material/download:",
    )
    des_hm = VIZ_DIR / "opt_desorption_response_heatmap.png"
    if des_hm.exists():
        st.image(str(des_hm), caption="Desorption Response Surface: Eluent Concentration vs Elution Time", width="stretch")

    st.divider()
    with st.expander("Laporan Ilmiah Lengkap (`optimization_summary_report.md`)", expanded=False):
        st.markdown(art["opt_report"])
    st.download_button(
        "Unduh optimization_summary_report.md",
        data=art["opt_report"].encode("utf-8"),
        file_name="optimization_summary_report.md",
        mime="text/markdown",
        icon=":material/description:",
    )


# =============================================================================
# 4. ENTRYPOINT STREAMLIT
# =============================================================================
def main() -> None:
    st.set_page_config(
        page_title="PHOSPHOR-RESCUE-ML | Terbium Tb3+ Simulator",
        page_icon="🧪",
        layout="wide",
    )
    st.title("PHOSPHOR-RESCUE-ML — Terbium (Tb³⁺) Adsorption, Selectivity & Desorption Dashboard")
    st.caption(
        "Pipeline Ilmiah Anti-Leakage (`GroupKFold` / `LeaveOneGroupOut`) | 14 Jurnal Literatur (`P001`–`P028`) | "
        "Constrained Applicability Domain"
    )

    artifacts = get_cached_artifacts()

    tab1, tab2, tab3, tab4 = st.tabs([
        "1. Dataset & Literature Explorer",
        "2. End-to-End Tb³⁺ Simulator",
        "3. Model Benchmark & SHAP XAI",
        "4. Process Optimization & Pareto Front",
    ])

    with tab1:
        render_tab_explorer(artifacts)
    with tab2:
        render_tab_simulator(artifacts)
    with tab3:
        render_tab_benchmark_xai(artifacts)
    with tab4:
        render_tab_optimization(artifacts)


if __name__ == "__main__":
    main()
