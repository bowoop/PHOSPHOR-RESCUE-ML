---
trigger: always_on
description: Aturan arsitektur direktori, anti-data-leakage, dan standar pemodelan ML ilmiah untuk proyek PHOSPHOR-RESCUE-ML.
---

# Workspace Rules — PHOSPHOR-RESCUE-ML (Terbium Tb3+ ML Pipeline)

## 1. Pemetaan & Integritas Direktori Proyek
Seluruh eksekusi kode wajib mematuhi struktur direktori `PHOSPHOR-RESCUE-ML`:
- `01_Literature/` & `02_Raw_Data/` bersifat **STRICTLY READ-ONLY**. Dilarang mengubah, menimpa, atau menghapus `adsorption_raw.csv`, `desorption_raw.csv`, `selectivity_raw.csv`, maupun `literature_database.xlsx`.
- `03_Clean_Data/`: tempat menyimpan dataset hasil pembersihan & feature engineering (`adsorption_clean.csv`, `desorption_clean.csv`, `selectivity_clean.csv`) serta tabel audit EDA (`eda_missing_audit.csv`, `eda_target_summary.csv`).
- `04_Model/`: tempat menyimpan hasil benchmark & evaluasi lintas-model (`baseline_metrics_groupkfold.csv`, `tuned_metrics_groupkfold.csv`, `per_study_errors.csv`), serta artefak `.joblib`/`.json` pada subfolder masing-masing:
  - `04_Model/adsorption_model/` (Target: `Tb_Removal_pct` dan `Tb_Capacity_mgg`)
  - `04_Model/desorption_model/` (Target: `Tb_Desorption_Efficiency_pct`)
  - `04_Model/selectivity_model/` (Target: `log10(Alpha_Tb_Eu)` dan `log10(Alpha_Tb_La)`)
- `05_Optimization/`: tempat menyimpan hasil optimasi parameter operasi (pH/molaritas asam, dosis adsorben, jenis ligan, eluen) dan analisis sensitivitas.
- `06_Visualization/`: tempat menyimpan seluruh gambar visualisasi (`.png`/`.svg`) dari tahap EDA, evaluasi model (*parity plots*), hingga analisis XAI/SHAP.
- `07_Dashboard/`: tempat menyimpan kode aplikasi dashboard interaktif (Streamlit/web app) yang memuat model terlatih dari `04_Model/`.

## 2. Integritas Audit Data (Jangan Diubah)
- Pertahankan `Tb_Capacity_mgg = NaN` pada `P014` (sengaja dikosongkan akibat inkonsistensi neraca massa 2x di jurnal asli).
- Pertahankan batas bawah `Kd_Tb` pada `P003` (batas deteksi ICP-MS `99.9%`) serta faktor koreksi skala `110%` pada `P003` dan `P025`.

## 3. Aturan Wajib Anti-Data Leakage
### A. Strategi Cross-Validation
- **DILARANG** menggunakan `KFold` acak atau `train_test_split` acak sebagai evaluasi utama.
- Gunakan **selalu** `GroupKFold(n_splits=min(5, n_unique_studies))` atau `LeaveOneGroupOut()` dengan `groups = df['Study_ID']`.
- Untuk `selectivity_raw.csv` (4 `Study_ID` unik per target), evaluasi utama otomatis menjadi `LeaveOneGroupOut` (*cross-material extrapolation*). Jika menambah evaluasi *condition-interpolation* (`StratifiedKFold` berdasarkan `Study_ID`), wajib diberi label eksplisit **`[INTERPOLATION ONLY — KNOWN MATERIAL]`**.

### B. Blacklist Kolom (Target & Post-Measurement Leakage)
- **Identifier & Metadata (wajib drop dari X di semua task):**
  `Study_ID`, `Author`, `Year`, `DOI`, `Source_Location`, `Adsorbent`, `Notes`, `Target_Ion`, `Kd_Unit_Definition`, `Selectivity_Definition`, `Eluent_Original_Unit`.
- **Adsorption (`04_Model/adsorption_model/`):** saat memprediksi `Tb_Removal_pct`, wajib drop `Tb_Capacity_mgg` (dan sebaliknya), serta drop `Eu_Removal_pct`, `Y_Removal_pct`, `La_Removal_pct`, `Ce_Removal_pct`, `Eu_Capacity_mgg`, `Tb_Kd`, `Tb_Selectivity`.
- **Selectivity (`04_Model/selectivity_model/`):** saat memprediksi `log10(Alpha_Tb_Eu)` atau `log10(Alpha_Tb_La)`, wajib drop seluruh `Kd_Tb`, `Kd_Eu`, `Kd_Y`, `Kd_La`, `Kd_Ce`, `Alpha_Tb_Eu`, `Alpha_Tb_Y`, `Alpha_Tb_La`, `Alpha_Tb_Ce`.
- **Desorption (`04_Model/desorption_model/`):** saat memprediksi `Tb_Desorption_Efficiency_pct`, wajib drop `Tb_Eluted_mgL`, `Co_Eluted_Eu_pct`, `Co_Eluted_Other_REE`, `Retention_After_Cycles_pct`, `Regeneration_Cycles`.

### C. Isolasi Preprocessing
- Seluruh `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, dan `TransformedTargetRegressor` wajib dibungkus di dalam `sklearn.pipeline.Pipeline` / `ColumnTransformer` dan hanya di-`fit` pada data training tiap fold.

## 4. Standar Feature Engineering & Reproduksibilitas
- Kunci `RANDOM_STATE = 42` di seluruh proses.
- Ekstraksi `Acid_Molarity_M` dan `Acid_Type` dari kolom `Notes` wajib memakai regex asam mineral spesifik: `(\d+(?:\.\d+)?)\s*M\s+(HNO3|HCl|H2SO4)` agar tidak salah menangkap garam (`NaNO3`) atau *ionic strength*.
- Gunakan `Effective_pH` (mengisi `pH` kosong pada medium asam >1 M dengan $-\log_{10}(\text{Acid\_Molarity\_M})$), `Tb_Loading_Ceiling_mgg = Initial_Tb_mgL / Adsorbent_Dose_gL`, `REE_Competition_Ratio`, taksonomi `FG_Family`, serta multi-hot motif kimia (`Has_Carboxyl`, `Has_Hydroxyl`, `Has_Amine_Nitrogen`, `Has_Phosphorus`, `Has_Ether_Carbonyl_Ligand`, `Has_Metal_Oxide_Site`).
- Selalu bandingkan model terhadap `DummyRegressor(strategy="mean")` dan laporkan metrik Out-of-Fold (`OOF_R2`, `OOF_RMSE`, `OOF_MAE`) serta residual per `Study_ID`.
