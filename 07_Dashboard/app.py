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

# Pemetaan representatif untuk meneruskan input UI ke pipeline feature engineering Tahap 2
FG_FAMILY_TO_TEXT = {
    "Carbon_Cellulose_Hydroxyl": "Hydroxyl (-OH); Ester/Acetyl (C=O)",
    "Carboxylate_Amine_Biopolymer": "Carboxyl (-COOH); Hydroxyl (-OH); Amino (-NH2); Amide",
    "Carboxylate_Biopolymer": "Carboxyl (-COOH); Hydroxyl (-OH)",
    "Inorganic_Silanol_Vanadate": "Silanol (Si-OH); Vanadate (V-OH; V=O)",
    "MOF_Coordination": "Carboxyl (-COO-); Hydroxyl (u-OH); Fe-O-Co",
    "Organophosphorus_DGA_CMPO": "CMPO (P=O; C=O); Diglycolamide (TODGA)",
    "Phosphate_Biosorbent": "Phosphate; Carboxyl; Amino; Hydroxyl",
}

ELUENT_CATEGORY_TO_TEXT = {
    "Mineral_Acid": "HNO3",
    "Chelating_Agent": "Sodium citrate",
    "Mixed_Acid_Chelator": "0.05 M EDTA + 0.3 M HCl",
    "Salt_IonExchange": "NH4NO3",
}


# =============================================================================
# 1. PEMUATAN ARTEFAK & UTILITAS DATA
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

    # Juga muat model_metadata.json agregat per domain untuk verifikasi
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
    """Ambil string Functional_Group dan Particle_Size_um empiris sesuai pasangan material."""
    sub = ads_df[(ads_df["Adsorbent_Type"] == adsorbent_type) & (ads_df["FG_Family"] == fg_family)]
    if sub.empty:
        sub = ads_df[ads_df["FG_Family"] == fg_family]
    if not sub.empty and sub["Functional_Group"].notna().any():
        fg_text = str(sub["Functional_Group"].mode().iloc[0])
    else:
        fg_text = FG_FAMILY_TO_TEXT.get(fg_family, "Carboxyl (-COOH); Hydroxyl (-OH)")

    ps_um = float(sub["Particle_Size_um"].median()) if not sub.empty and sub["Particle_Size_um"].notna().any() else float(ads_df["Particle_Size_um"].median())
    return fg_text, ps_um


# =============================================================================
# 2. MESIN SIMULATOR END-TO-END & APPLICABILITY DOMAIN GUARDRAIL
# =============================================================================
def build_simulator_frames(params: dict, ads_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Bangun fitur terrekayasa melalui fungsi resmi dari tb_ml_pipeline_stage2.py."""
    fg_text, ps_um = _resolve_fg_text(ads_df, params["Adsorbent_Type"], params["FG_Family"])

    if params["Medium_Mode"] == "Strong Acid (Molarity)":
        notes_str = f"{params['Acid_Molarity_M']} M {params['Acid_Type']}"
        raw_ph = np.nan
    else:
        notes_str = ""
        raw_ph = float(params["pH"])

    # Row mentah untuk Adsorpsi & Selektivitas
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
        "Initial_Total_REE_mgL": float(params["Initial_Total_REE_mgL"]) if params["System_Type"] == "Multicomponent" else np.nan,
        "Notes": notes_str,
    }])

    feat_ads = engineer_adsorption_selectivity(raw_ads_row.copy(), is_selectivity=False)
    feat_sel = engineer_adsorption_selectivity(raw_ads_row.copy(), is_selectivity=True)

    # Row mentah untuk Desorpsi (coupling opsional dgn kapasitas Tb terprediksi)
    raw_des_row = pd.DataFrame([{
        "Adsorbent_Type": params["Adsorbent_Type"],
        "Functional_Group": fg_text,
        "Matrix": params["Matrix"],
        "Loaded_Tb_mgg": float(params["Loaded_Tb_mgg"]),
        "Eluent_Type": ELUENT_CATEGORY_TO_TEXT[params["Eluent_Category"]],
        "Eluent_Concentration_molL": float(params["Eluent_Concentration_molL"]),
        "Elution_Temperature_C": float(params["Elution_Temperature_C"]),
        "Elution_Time_min": float(params["Elution_Time_min"]),
        "Adsorbent_Dose_gL": float(params["Adsorbent_Dose_gL"]),
    }])
    feat_des = engineer_desorption(raw_des_row)
    return feat_ads, feat_sel, feat_des


def _predict_single(pipe: object, feat_df: pd.DataFrame, meta: dict) -> float:
    cols = meta["numeric_features"] + meta["categorical_features"]
    pred = float(pipe.predict(feat_df[cols])[0])
    clip_bounds = meta.get("clip_bounds")
    if clip_bounds is not None:
        lo = -np.inf if clip_bounds[0] is None else float(clip_bounds[0])
        hi = np.inf if clip_bounds[1] is None else float(clip_bounds[1])
        pred = float(np.clip(pred, lo, hi))
    return pred


def predict_end_to_end(params: dict, artifacts: dict) -> dict:
    """Jalankan prediksi berurutan Adsorption -> Selectivity -> Desorption."""
    models = artifacts["models"]
    metas = artifacts["metas"]
    ads_df = artifacts["ads_clean"]

    # Langkah 1: Bangun fitur awal & prediksi Adsorpsi + Selektivitas
    feat_ads, feat_sel, feat_des = build_simulator_frames(params, ads_df)

    pred_removal = _predict_single(models["tb_removal"], feat_ads, metas["tb_removal"])
    pred_capacity = _predict_single(models["tb_capacity"], feat_ads, metas["tb_capacity"])

    pred_log_eu = _predict_single(models["alpha_tb_eu"], feat_sel, metas["alpha_tb_eu"])
    pred_log_la = _predict_single(models["alpha_tb_la"], feat_sel, metas["alpha_tb_la"])

    # Jika pengguna memilih kopel kapasitas adsorpsi -> Loaded_Tb_mgg desorpsi
    effective_loaded = float(params["Loaded_Tb_mgg"])
    if params.get("Couple_Capacity_To_Desorption", False):
        effective_loaded = max(pred_capacity, 0.05)
        coupled_params = dict(params, Loaded_Tb_mgg=effective_loaded)
        _, _, feat_des = build_simulator_frames(coupled_params, ads_df)

    pred_desorption = _predict_single(models["tb_desorption"], feat_des, metas["tb_desorption"])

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


def check_applicability_domain(params: dict, sim_out: dict, artifacts: dict) -> list[dict]:
    """Periksa apakah input user berada di luar rentang empiris (min-max) per FG_Family / Eluent_Category."""
    warnings_list: list[dict] = []
    ads_df = artifacts["ads_clean"]
    sel_df = artifacts["sel_clean"]
    des_df = artifacts["des_clean"]

    fg_fam = params["FG_Family"]
    eluent_cat = params["Eluent_Category"]

    def _check_bounds(domain: str, sub_df: pd.DataFrame, col: str, val: float, unit: str = "") -> None:
        s = sub_df[col].dropna()
        if s.empty or not np.isfinite(val):
            return
        lo, hi = float(s.min()), float(s.max())
        if val < lo - 1e-6 or val > hi + 1e-6:
            warnings_list.append({
                "Domain": domain,
                "Parameter": col,
                "Input": f"{val:.4g}",
                "Empirical_Range": f"[{lo:.3g}, {hi:.3g}] {unit}".strip(),
                "Status": "OUT_OF_DOMAIN",
            })

    # 1. Domain Adsorpsi per FG_Family
    ads_fg = ads_df[ads_df["FG_Family"] == fg_fam]
    if ads_fg.empty:
        warnings_list.append({
            "Domain": "Adsorption",
            "Parameter": "FG_Family",
            "Input": fg_fam,
            "Empirical_Range": str(sorted(ads_df["FG_Family"].unique())),
            "Status": "UNSEEN_CATEGORY",
        })
    else:
        _check_bounds(f"Adsorption ({fg_fam})", ads_fg, "Effective_pH", float(sim_out["Effective_pH"]))
        _check_bounds(f"Adsorption ({fg_fam})", ads_fg, "Acid_Molarity_M", float(sim_out["feat_ads"]["Acid_Molarity_M"].iloc[0]), "M")
        _check_bounds(f"Adsorption ({fg_fam})", ads_fg, "Temperature_C", float(params["Temperature_C"]), "°C")
        _check_bounds(f"Adsorption ({fg_fam})", ads_fg, "Contact_Time_min", float(params["Contact_Time_min"]), "min")
        _check_bounds(f"Adsorption ({fg_fam})", ads_fg, "Adsorbent_Dose_gL", float(params["Adsorbent_Dose_gL"]), "g/L")
        _check_bounds(f"Adsorption ({fg_fam})", ads_fg, "Initial_Tb_mgL", float(params["Initial_Tb_mgL"]), "mg/L")
        _check_bounds(f"Adsorption ({fg_fam})", ads_fg, "Tb_Loading_Ceiling_mgg", float(sim_out["Tb_Loading_Ceiling_mgg"]), "mg/g")

    # 2. Domain Selektivitas per FG_Family
    sel_fg = sel_df[sel_df["FG_Family"] == fg_fam]
    if sel_fg.empty:
        warnings_list.append({
            "Domain": "Selectivity",
            "Parameter": "FG_Family",
            "Input": fg_fam,
            "Empirical_Range": ", ".join(sorted(sel_df["FG_Family"].unique())),
            "Status": "EXTRAPOLATION_MATERIAL",
        })
    else:
        _check_bounds(f"Selectivity ({fg_fam})", sel_fg, "Effective_pH", float(sim_out["Effective_pH"]))
        _check_bounds(f"Selectivity ({fg_fam})", sel_fg, "Adsorbent_Dose_gL", float(params["Adsorbent_Dose_gL"]), "g/L")
        _check_bounds(f"Selectivity ({fg_fam})", sel_fg, "Initial_Tb_mgL", float(params["Initial_Tb_mgL"]), "mg/L")

    # 3. Domain Desorpsi per Eluent_Category
    des_el = des_df[des_df["Eluent_Category"] == eluent_cat]
    if des_el.empty:
        warnings_list.append({
            "Domain": "Desorption",
            "Parameter": "Eluent_Category",
            "Input": eluent_cat,
            "Empirical_Range": ", ".join(sorted(des_df["Eluent_Category"].unique())),
            "Status": "UNSEEN_CATEGORY",
        })
    else:
        _check_bounds(f"Desorption ({eluent_cat})", des_el, "Eluent_Concentration_molL", float(params["Eluent_Concentration_molL"]), "mol/L")
        _check_bounds(f"Desorption ({eluent_cat})", des_el, "Elution_Time_min", float(params["Elution_Time_min"]), "min")
        _check_bounds(f"Desorption ({eluent_cat})", des_el, "Elution_Temperature_C", float(params["Elution_Temperature_C"]), "°C")
        _check_bounds(f"Desorption ({eluent_cat})", des_el, "Loaded_Tb_mgg", float(sim_out["Effective_Loaded_Tb_mgg"]), "mg/g")

    if fg_fam not in set(des_df["FG_Family"].unique()):
        warnings_list.append({
            "Domain": "Desorption",
            "Parameter": "FG_Family",
            "Input": fg_fam,
            "Empirical_Range": ", ".join(sorted(des_df["FG_Family"].unique())),
            "Status": "EXTRAPOLATION_MATERIAL",
        })

    return warnings_list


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

    # Pasangan material empiris sebagai preset agar motif kimia selaras
    mat_pairs = (
        ads_df.groupby(["Adsorbent_Type", "FG_Family"]).size().reset_index(name="n")
        .sort_values(["FG_Family", "Adsorbent_Type"])
    )
    pair_labels = [f"{r['Adsorbent_Type']}  |  {r['FG_Family']} (n={r['n']})" for _, r in mat_pairs.iterrows()]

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
            acid_type = st.selectbox("Acid_Type", ["HNO3", "HCl", "H2SO4"], index=0)
            acid_m = st.slider("Acid_Molarity_M (mol/L)", 0.1, 15.9, 1.0, step=0.1)
            ph_val = float(-np.log10(acid_m))
            st.caption(f"Effective_pH terhitung otomatis: `{ph_val:.2f}`")
        else:
            acid_type = "None"
            acid_m = 0.0
            ph_val = st.slider("pH Larutan", 0.5, 8.5, 5.5, step=0.1)

        c_m1, c_m2 = st.columns(2)
        matrix_val = c_m1.selectbox("Matrix", ["Synthetic", "Real_Leachate"], index=0)
        sys_type = c_m2.selectbox("System_Type", ["Single", "Multicomponent"], index=0)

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
        eluent_cat = c_d1.selectbox("Eluent_Category", sorted(des_df["Eluent_Category"].unique()), index=2 if "Mineral_Acid" in sorted(des_df["Eluent_Category"].unique()) else 0)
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
    ad_warnings = check_applicability_domain(sim_params, sim_out, art)

    with col_out:
        st.markdown("#### Hasil Prediksi Real-Time")
        m1, m2, m3 = st.columns(3)
        m1.metric("Tb Removal (%)", f"{sim_out['Tb_Removal_pct']:.2f}%")
        m2.metric("Tb Capacity (mg/g)", f"{sim_out['Tb_Capacity_mgg']:.2f} mg/g")
        m3.metric("Tb Desorption (%)", f"{sim_out['Tb_Desorption_Efficiency_pct']:.2f}%")

        m4, m5, m6 = st.columns(3)
        m4.metric("Alpha Tb/Eu", f"{sim_out['Alpha_Tb_Eu']:.2f}", f"log10 = {sim_out['log10_Alpha_Tb_Eu']:.3f}")
        m5.metric("Alpha Tb/La", f"{sim_out['Alpha_Tb_La']:.2f}", f"log10 = {sim_out['log10_Alpha_Tb_La']:.3f}")
        m6.metric("Est. Net Recovery", f"{sim_out['Net_Recovery_pct']:.2f}%", f"Ceiling = {sim_out['Tb_Loading_Ceiling_mgg']:.1f} mg/g")

        st.markdown("#### Applicability Domain Guardrail")
        if ad_warnings:
            st.warning(
                f"Terdeteksi **{len(ad_warnings)}** parameter di luar domain empiris (ekstrapolasi). "
                "Prediksi di luar rentang `[min, max]` material/eluen memiliki ketidakpastian lebih tinggi."
            )
            st.dataframe(pd.DataFrame(ad_warnings), width="stretch", hide_index=True)
        else:
            st.success("Seluruh parameter input berada ketat di dalam domain empiris `[min, max]` kelompok material & eluen.")

        st.info(
            "**Catatan Metodologis Selektivitas:** Model `log10(Alpha_Tb_Eu)` dan `log10(Alpha_Tb_La)` dilatih pada "
            "4 `Study_ID` unik per target (evaluasi *LeaveOneGroupOut* lintas-material memiliki $R^2 < 0$, sedangkan "
            "interpolasi pada material dikenal mencapai $R^2 \\approx 0.94\\text{–}0.98$). Gunakan nilai $\\alpha$ terutama "
            "untuk membandingkan tren kondisi operasi pada keluarga material yang sudah teramati (`MOF_Coordination`, "
            "`Organophosphorus_DGA_CMPO`, `Phosphate_Biosorbent`)."
        )

        # Kurva What-If Sweep terhadap Effective_pH dalam rentang empiris FG_Family
        st.markdown("#### Simulasi Sensitivitas pH (What-If Sweep)")
        ads_fg = ads_df[ads_df["FG_Family"] == fg_family]
        ph_lo = float(ads_fg["Effective_pH"].min()) if not ads_fg.empty else 1.0
        ph_hi = float(ads_fg["Effective_pH"].max()) if not ads_fg.empty else 8.0
        if np.isclose(ph_lo, ph_hi):
            ph_lo, ph_hi = max(0.5, ph_lo - 1.0), min(8.5, ph_hi + 1.0)
        ph_grid = np.linspace(ph_lo, ph_hi, 15)

        sweep_rows = []
        for pv in ph_grid:
            sp = dict(sim_params)
            if pv < 1.0:
                sp["Medium_Mode"] = "Strong Acid (Molarity)"
                sp["Acid_Type"] = "HNO3" if acid_type == "None" else acid_type
                sp["Acid_Molarity_M"] = float(10.0 ** (-pv))
                sp["pH"] = float(pv)
            else:
                sp["Medium_Mode"] = "pH"
                sp["Acid_Type"] = "None"
                sp["Acid_Molarity_M"] = 0.0
                sp["pH"] = float(pv)
            res = predict_end_to_end(sp, art)
            sweep_rows.append({
                "Effective_pH": round(float(pv), 2),
                "Pred_Tb_Removal_pct": res["Tb_Removal_pct"],
                "Pred_Tb_Capacity_mgg": res["Tb_Capacity_mgg"],
            })

        sw_df = pd.DataFrame(sweep_rows)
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

    st.markdown("#### 1. Top-10 Kondisi Adsorpsi Optimal & Pareto Front")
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
    )

    ads_hm = VIZ_DIR / "opt_adsorption_response_heatmap.png"
    if ads_hm.exists():
        st.image(str(ads_hm), caption="Response Surface Heatmap: Effective_pH vs Adsorbent_Dose_gL", width="stretch")

    st.divider()
    st.markdown("#### 2. Top-10 Kondisi Selektivitas Optimal (Tb/Eu & Tb/La)")
    st.dataframe(opt_sel, width="stretch", hide_index=True)
    st.download_button(
        "Unduh optimal_selectivity_conditions.csv",
        data=opt_sel.to_csv(index=False).encode("utf-8"),
        file_name="optimal_selectivity_conditions.csv",
        mime="text/csv",
    )
    sel_hm = VIZ_DIR / "opt_selectivity_response_heatmap.png"
    if sel_hm.exists():
        st.image(str(sel_hm), caption="Selectivity Response Surface: Ligand Family vs Effective_pH", width="stretch")

    st.divider()
    st.markdown("#### 3. Top-10 Kondisi Desorpsi Optimal")
    st.dataframe(opt_des, width="stretch", hide_index=True)
    st.download_button(
        "Unduh optimal_desorption_conditions.csv",
        data=opt_des.to_csv(index=False).encode("utf-8"),
        file_name="optimal_desorption_conditions.csv",
        mime="text/csv",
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
