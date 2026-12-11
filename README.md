# PHOSPHOR-RESCUE-ML

**End-to-End Machine Learning, Explainable AI (SHAP), dan Constrained Process Optimization untuk Pemulihan Terbium ($\text{Tb}^{3+}$)**

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://phosphor-rescue-ml.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.13-blue)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.9.1-orange)
![Validation](https://img.shields.io/badge/CV-GroupKFold%20%2F%20LOGO-brightgreen)

**Live Interactive Dashboard:** https://phosphor-rescue-ml.streamlit.app

---

## 1. Ringkasan & Tujuan Ilmiah

**PHOSPHOR-RESCUE-ML** adalah pipeline *machine learning* bebas *data leakage* dan platform simulasi interaktif untuk memprediksi serta mengoptimalkan rantai proses pemulihan hidrometalurgi **Terbium ($\text{Tb}^{3+}$)** dari larutan sintetis maupun *real leachate* (limbah fosfor & *acid mine drainage* / AMD):

1. **Adsorption:** Memprediksi efisiensi penyisihan (`Tb_Removal_pct`, %) dan kapasitas serap (`Tb_Capacity_mgg`, mg/g).
2. **Selective Separation:** Memprediksi faktor pemisahan terhadap unsur tanah jarang (*rare earth elements* / REE) pesaing — $\log_{10}(\alpha_{\text{Tb/Eu}})$ dan $\log_{10}(\alpha_{\text{Tb/La}})$.
3. **Desorption & Elution:** Memprediksi efisiensi elusi (`Tb_Desorption_Efficiency_pct`, %) menggunakan *mineral acid*, *chelating agent*, *mixed acid-chelator*, dan *ion-exchange salt*.

Seluruh data dikurasi dan diaudit secara manual dari **14 jurnal ilmiah (`P001`–`P028`)** yang mencakup berbagai kelas material: *biosorbent*, *metal-organic framework* (MOF), *ligand-functionalized silica*, *magnetic biopolymer nanocomposite*, *inorganic ion exchanger*, hingga *activated carbon*.

---

## 2. Arsitektur Pipeline End-to-End

```mermaid
flowchart LR
    S1["Stage 1<br/>Literature & Raw Data<br/>01_Literature / 02_Raw_Data<br/>(Read-Only)"]
    S2["Stage 2<br/>EDA, Physicochemical FE<br/>& GroupKFold Baseline<br/>tb_ml_pipeline_stage2.py"]
    S3["Stage 3<br/>Nested GroupKFold/LOGO<br/>Tuning & Persistence<br/>tb_ml_pipeline_stage3.py"]
    S4["Stage 4<br/>SHAP XAI & Constrained<br/>Process Optimization<br/>tb_ml_pipeline_stage4.py"]
    S5["Stage 5<br/>Interactive Simulator<br/>& Research Dashboard<br/>07_Dashboard/app.py"]

    S1 --> S2 --> S3 --> S4 --> S5
```

---

## 3. Struktur Direktori Repository

```text
PHOSPHOR-RESCUE-ML/
├── .agent/rules/tb-ml-rules.md          # Aturan ketat anti-data-leakage & reproducibility
├── 01_Literature/
│   └── literature_database.xlsx         # Database bibliografi terkurasi (READ-ONLY)
├── 02_Raw_Data/                         # Dataset eksperimental mentah (READ-ONLY)
│   ├── adsorption_raw.csv               # 247 baris (14 studi)
│   ├── selectivity_raw.csv              # 50 baris (5 studi)
│   └── desorption_raw.csv               # 71 baris (9 studi)
├── 03_Clean_Data/                       # Dataset hasil feature engineering & tabel audit EDA
│   ├── adsorption_clean.csv
│   ├── selectivity_clean.csv
│   ├── desorption_clean.csv
│   ├── eda_missing_audit.csv
│   └── eda_target_summary.csv
├── 04_Model/                            # Metrik cross-validation & artefak model terlatih
│   ├── baseline_metrics_groupkfold.csv
│   ├── baseline_per_study_errors.csv
│   ├── tuned_metrics_groupkfold.csv
│   ├── tuned_per_study_errors.csv
│   ├── adsorption_model/                # tb_removal_model.joblib, tb_capacity_model.joblib + metadata
│   ├── selectivity_model/               # log10_alpha_tb_eu/la_model.joblib + interpolation metrics
│   └── desorption_model/                # tb_desorption_model.joblib + metadata
├── 05_Optimization/                     # Peringkat SHAP & kondisi optimal terkendala
│   ├── shap_feature_importance.csv
│   ├── permutation_importance.csv
│   ├── optimal_adsorption_conditions.csv
│   ├── optimal_selectivity_conditions.csv
│   ├── optimal_desorption_conditions.csv
│   └── optimization_summary_report.md
├── 06_Visualization/                    # Grafik EDA, Parity, SHAP, Pareto & Response Surface
├── 07_Dashboard/
│   └── app.py                           # Aplikasi Streamlit + Plotly 4 tab
├── tb_ml_pipeline_stage2.py             # Stage 2: EDA, Feature Engineering & Baseline
├── tb_ml_pipeline_stage3.py             # Stage 3: Nested GroupKFold/LOGO Tuning & Persistence
├── tb_ml_pipeline_stage4.py             # Stage 4: SHAP XAI & Constrained Optimization
└── requirements.txt                     # Daftar dependency versi terkunci untuk lokal & Streamlit Cloud
```

---

## 4. Dataset & Integritas Audit Ilmiah

### Ringkasan Target

| Domain | Dataset | Target | Baris Valid ($N$) | Studi Unik | Min | Median | Max |
|---|---|---|---:|---:|---:|---:|---:|
| Adsorption | `adsorption_raw.csv` | `Tb_Removal_pct` (%) | 233 | 14 | 0.00 | 79.18 | 100.00 |
| Adsorption | `adsorption_raw.csv` | `Tb_Capacity_mgg` (mg/g) | 197 | 12 | 0.00 | 4.98 | 103.23 |
| Selectivity | `selectivity_raw.csv` | `Alpha_Tb_Eu` | 41 | 4 | 0.41 | 1.89 | 73.89 |
| Selectivity | `selectivity_raw.csv` | `Alpha_Tb_La` | 37 | 4 | 0.41 | 5.62 | 1305.14 |
| Desorption | `desorption_raw.csv` | `Tb_Desorption_Efficiency_pct` (%) | 56 | 8 | 0.00 | 52.03 | 97.00 |

### Sumber Literatur Terkurasi (`P001`–`P028`)

| Study_ID | Author | Year | Adsorbent Type | Functional Group Family (`FG_Family`) |
|---|---|---:|---|---|
| `P001` | Huang | 2025 | Biosorbent (Bacteria) | `Phosphate_Biosorbent` |
| `P003` | Yu | 2026 | MOF | `MOF_Coordination` |
| `P004` | Javadian | 2020 | Magnetic Biopolymer Nanocomposite | `Carboxylate_Amine_Biopolymer` |
| `P005` | Javadian | 2020 | Magnetic Biopolymer Nanocomposite | `Carboxylate_Amine_Biopolymer` |
| `P006` | Demey | 2019 | Biosorbent (Torrefied Biomass) | `Carboxylate_Biopolymer` |
| `P007` | Holiski | 2024 | Extraction Chromatography Resin | `Organophosphorus_DGA_CMPO` |
| `P013` | Alcaraz | 2020 | Biosorbent (Cellulose) | `Carbon_Cellulose_Hydroxyl` |
| `P014` | Dong | 2022 | Biosorbent (Bacterial Spores) | `Phosphate_Biosorbent` |
| `P021` | Mekawy | 2025 | Metal Oxide-Biopolymer Composite | `Carboxylate_Biopolymer` |
| `P022` | Sakr | 2026 | Ligand-Functionalized Silica | `Organophosphorus_DGA_CMPO` |
| `P025` | Zhang | 2024 | MOF-Biopolymer Composite Hydrogel | `MOF_Coordination` |
| `P026` | Praneeth | 2024 | Ligand-Functionalized Silica | `Organophosphorus_DGA_CMPO` |
| `P027` | Abdel-Galil | 2021 | Inorganic Ion Exchanger | `Inorganic_Silanol_Vanadate` |
| `P028` | Alcaraz | 2021 | Activated Carbon | `Carbon_Cellulose_Hydroxyl` |

### Keputusan Audit Data yang Dipertahankan
- **`P014` (`Tb_Capacity_mgg = NaN`):** Sengaja dikosongkan karena terdapat ketidaksesuaian *mass balance* 2x pada tabel jurnal aslinya.
- **`P003` (batas bawah `Kd_Tb`):** Batas deteksi konservatif ICP-MS (*removal* 99,9%) dipertahankan apa adanya.
- **Koreksi skala digitasi `P003` & `P025`:** Faktor koreksi skala 110% yang sudah terverifikasi tetap dipertahankan pada data mentah.

---

## 5. Physicochemical Feature Engineering & Aturan Anti-Leakage

### Domain Features (`tb_ml_pipeline_stage2.py`)
- **Ekstraksi Medium Asam:** Mengekstrak `Acid_Molarity_M` dan `Acid_Type` (`HNO3`, `HCl`, `H2SO4`, atau `None`) dari kolom `Notes` menggunakan regex spesifik `(\d+(?:\.\d+)?)\s*M\s+(HNO3|HCl|H2SO4)` agar garam latar (seperti `NaNO3`) atau *ionic strength* tidak salah terbaca sebagai asam.
- **`Effective_pH`:** Memakai `pH` terukur pada medium *buffer*/asam lemah, dan mengisi medium asam kuat (>1 M) yang kosong dengan $-\log_{10}(C_{\text{acid}})$ dari `Acid_Molarity_M`.
- **Mass-Balance Ceiling & Kompetisi Ion:**
  - `Tb_Loading_Ceiling_mgg` $= C_{0,\text{Tb}} / D_{\text{ads}}$ (`Initial_Tb_mgL / Adsorbent_Dose_gL`), beserta transformasi $\log_{10}$.
  - `REE_Competition_Ratio` $= \max(C_{0,\text{Total REE}} - C_{0,\text{Tb}}, 0) / C_{0,\text{Tb}}$, beserta transformasi $\log(1+x)$.
- **Encoding Kimia Permukaan:** Taksonomi 7 kelas `FG_Family` ditambah 6 fitur *multi-hot* motif donor elektron (`Has_Carboxyl`, `Has_Hydroxyl`, `Has_Amine_Nitrogen`, `Has_Phosphorus`, `Has_Ether_Carbonyl_Ligand`, `Has_Metal_Oxide_Site`).
- **Deskriptor Desorpsi:** `Eluent_Category` (`Mineral_Acid`, `Chelating_Agent`, `Mixed_Acid_Chelator`, `Salt_IonExchange`), `Is_Strong_Mineral_Acid_Eluent`, `Total_Loaded_Tb_in_System_mgL`, serta transformasi $\log_{10}$ untuk konsentrasi eluen, *loaded Tb*, dan waktu elusi.

### Jaminan Anti-Data-Leakage
- **Hanya Grouped Cross-Validation:** Penggunaan `KFold` acak atau `train_test_split` acak dilarang sebagai evaluasi utama. Seluruh model dievaluasi dengan `GroupKFold(n_splits=min(5, n_unique_studies))` atau `LeaveOneGroupOut()` berdasarkan `Study_ID` untuk menguji generalisasi lintas-studi / lintas-material secara jujur.
- **Blacklist Target & Post-Measurement Leakage:** Fungsi `assert_no_leakage()` otomatis memblokir seluruh kolom identitas, pengukuran ion lain (`Eu_Removal_pct`, `Y_Removal_pct`, `Kd_*`, `Alpha_*`, `Tb_Eluted_mgL`, dll.), serta target silang (misalnya men-drop `Tb_Capacity_mgg` saat memprediksi `Tb_Removal_pct`).
- **Isolasi Preprocessing:** Seluruh `SimpleImputer`, `StandardScaler`, `OneHotEncoder(handle_unknown="ignore")`, dan `TransformedTargetRegressor` dibungkus di dalam `sklearn.pipeline.Pipeline` / `ColumnTransformer` dan hanya di-`fit` pada data *training* tiap *fold*.
- **Reproducibility:** `RANDOM_STATE = 42` dikunci di seluruh pipeline, dan setiap model selalu dibandingkan terhadap `DummyRegressor(strategy="mean")`.

---

## 6. Hasil Benchmark Model (Baseline Tahap 2 vs Tuned Tahap 3)

Delapan kandidat model terregulasi (`Ridge`, `SVR`, `RandomForest`, `ExtraTrees`, `HistGBM`, `XGBoost`, `LightGBM`, `CatBoost`) di-tuning menggunakan **Nested GroupKFold / LeaveOneGroupOut** (`RandomizedSearchCV`, metrik `neg_root_mean_squared_error`).

### Evaluasi Utama Out-of-Fold Cross-Study (`GroupKFold` / `LeaveOneGroupOut`)

| Task | CV Strategy | Model Terbaik (Tuned) | Dummy OOF $R^2$ / RMSE | Baseline Tahap 2 (Model Sama) OOF $R^2$ / RMSE / MAE | Tuned Tahap 3 OOF $R^2$ / RMSE / MAE |
|---|---|---|---:|---:|---:|
| `1a_Tb_Removal_pct` | `GroupKFold(5)` (14 studi) | `HistGBM` | -0.1114 / 32.6099 | 0.3097 / 25.7000 / 20.3275 | **0.2372 / 27.0163 / 22.8052** |
| `1b_Tb_Capacity_mgg` | `GroupKFold(5)` (12 studi) | `SVR` (raw scale) | -0.1730 / 19.9366 | 0.5175 / 12.7864 / 7.5462 | **0.5183 / 12.7759 / 7.2949** |
| `1b_Tb_Capacity_mgg_logTTR` *(pembanding)* | `GroupKFold(5)` (12 studi) | `RandomForest` | -0.1730 / 19.9366 | 0.3152 / 15.2326 / 8.5008 | **0.4872 / 13.1824 / 6.6342** |
| `2a_log10_Alpha_Tb_Eu` | `LeaveOneGroupOut` (4 studi) | `ExtraTrees` | -0.8845 / 1.0306 | -0.7875 / 1.0037 / 0.9262 | **-0.7347 / 0.9888 / 0.9155** |
| `2b_log10_Alpha_Tb_La` | `LeaveOneGroupOut` (4 studi) | `CatBoost` | -1.0230 / 1.8207 | -0.9020 / 1.7654 / 1.7002 | **-0.7545 / 1.6956 / 1.5947** |
| `3_Tb_Desorption_pct` | `GroupKFold(5)` (8 studi) | `XGBoost` | -0.1123 / 32.1058 | 0.3278 / 24.9582 / 19.3448 | **0.4051 / 23.4799 / 17.9777** |

### Evaluasi Sekunder Selektivitas: `[INTERPOLATION ONLY — KNOWN MATERIAL]`

Karena `selectivity_clean.csv` hanya memiliki **4 `Study_ID` unik per target**, ekstrapolasi lintas-material (`LeaveOneGroupOut`) menghasilkan $R^2$ negatif meskipun RMSE-nya tetap lebih baik dari `DummyRegressor`. Untuk mengukur akurasi interpolasi kondisi operasi (pH/molaritas asam) pada material yang sudah dikenal tanpa mencampur metrik ekstrapolasi, dilakukan evaluasi sekunder `StratifiedKFold(5)` berdasarkan `Study_ID` di `04_Model/selectivity_model/interpolation_metrics_known_material.csv`:

| Target (`[INTERPOLATION ONLY — KNOWN MATERIAL]`) | Model Terbaik | Dummy OOF $R^2$ / RMSE | Tuned OOF $R^2$ / RMSE / MAE |
|---|---|---:|---:|
| `2a_log10_Alpha_Tb_Eu` | `SVR` / `LightGBM` | -0.0048 / 0.7526 | **0.9375 / 0.1877 / 0.1195** |
| `2b_log10_Alpha_Tb_La` | `SVR` | -0.0065 / 1.2842 | **0.9830 / 0.1667 / 0.1117** |

---

## 7. Ringkasan Explainable AI (SHAP) & Optimasi Terkendala

### Fitur Fisikokimia Paling Dominan (SHAP)

| Task | Model & Explainer | Fitur #1 (Mean \|SHAP\|) | Fitur #2 (Mean \|SHAP\|) | Fitur #3 (Mean \|SHAP\|) |
|---|---|---|---|---|
| `1a_Tb_Removal_pct` | `HistGBM` (`TreeExplainer`) | `Log10_Tb_Loading_Ceiling` (8.672) | `Effective_pH` (7.280) | `Log10_Adsorbent_Dose_gL` (3.941) |
| `1b_Tb_Capacity_mgg` | `SVR` (`KernelExplainer` + Perm. Imp.) | `Log10_Tb_Loading_Ceiling` (3.541) | `Log10_Initial_Tb_mgL` (2.205) | `Log10_Particle_Size_um` (1.466) |
| `2a_log10_Alpha_Tb_Eu` | `ExtraTrees` (`TreeExplainer`) | `Adsorbent_Type_MOF` (0.162) | `Log10_Contact_Time_min` (0.099) | `Log1p_REE_Competition_Ratio` (0.097) |
| `2b_log10_Alpha_Tb_La` | `CatBoost` (`TreeExplainer`) | `Log1p_REE_Competition_Ratio` (0.119) | `Log10_Contact_Time_min` (0.086) | `Adsorbent_Type_MOF` (0.084) |
| `3_Tb_Desorption_pct` | `XGBoost` (`TreeExplainer`) | `Log10_Eluent_Conc_molL` (18.206) | `Adsorbent_Dose_gL` (2.121) | `Is_Strong_Mineral_Acid_Eluent` (1.795) |

### Top-1 Rekomendasi Kondisi Operasi Optimal (Strict Empirical Applicability Domain)

Seluruh *grid sweep* di `tb_ml_pipeline_stage4.py` dibatasi ketat di dalam rentang empiris `[min, max]` masing-masing `(Adsorbent_Type, FG_Family)` dan `Eluent_Category` agar tidak terjadi ekstrapolasi kondisi kimia yang tidak realistis:

- **Adsorption (Composite Score & Pareto Front):** `Magnetic Biopolymer Nanocomposite` (`Carboxylate_Amine_Biopolymer`), `Effective_pH = 5.5`, dosis `1.4 g/L`, waktu kontak `120 menit`, suhu `45 °C`, `Initial_Tb_mgL = 30.0 mg/L` → prediksi **`Tb_Removal_pct = 81.20%`** dan **`Tb_Capacity_mgg = 36.04 mg/g`** (`Composite_Score = 0.7723`, *Pareto-optimal*).
- **Selectivity:** `MOF` (`MOF_Coordination`), `Real_Leachate`, `Effective_pH = 4.0`, dosis `1.063 g/L`, waktu `300 menit`, suhu `20 °C`, `Initial_Tb_mgL = 0.75 mg/L` → prediksi $\alpha_{\text{Tb/Eu}} \approx 37.9$ (dengan $\log_{10} = 1.579$) dan $\alpha_{\text{Tb/La}} \approx 71.8$ (dengan $\log_{10} = 1.856$).
- **Desorption:** `Mineral_Acid` (`0.398–0.500 mol/L`) pada `Activated Carbon` (`Carbon_Cellulose_Hydroxyl`), waktu elusi `240 menit`, suhu `25 °C`, dosis `0.4 g/L`, `Loaded_Tb_mgg = 13.0 mg/g` → prediksi **`Tb_Desorption_Efficiency_pct = 79.66%`**.

<p align="center">
  <img src="06_Visualization/parity_1b_tb_capacity_mgg.png" width="48%" alt="Parity Plot Tb Capacity" />
  <img src="06_Visualization/opt_adsorption_pareto_front.png" width="48%" alt="Adsorption Pareto Front" />
</p>

---

## 8. Dashboard Interaktif (`07_Dashboard/app.py`)

Dashboard berbasis Streamlit + Plotly ini mengimpor langsung fungsi `engineer_adsorption_selectivity()` dan `engineer_desorption()` dari `tb_ml_pipeline_stage2.py` sehingga transformasi fitur saat *inference* 100% identik dengan saat *training*. Tersedia 4 tab utama:

1. **Dataset & Literature Explorer:** Filter interaktif berdasarkan `Study_ID`, `Adsorbent_Type`, `FG_Family`, dan `Matrix` lengkap dengan grafik distribusi Plotly dan tabel audit EDA.
2. **End-to-End $\text{Tb}^{3+}$ Simulator:** Prediksi berurutan *real-time* (Adsorption → Selectivity → Desorption dengan opsi *coupling* kapasitas ke `Loaded_Tb_mgg`), grafik *What-If Sweep* terhadap pH, serta **Applicability Domain Guardrail** otomatis yang memberi peringatan jika input keluar dari rentang empiris `[min, max]`.
3. **Model Benchmark & SHAP XAI:** Perbandingan Baseline vs Tuned, analisis error & bias per `Study_ID`, galeri *Parity Plots*, grafik SHAP (*Beeswarm*, *Bar*, *Dependence*), dan *Permutation Importance*.
4. **Process Optimization & Pareto Front:** Tabel rekomendasi top-10 beserta tombol unduh CSV/Markdown, visualisasi *Pareto front*, dan *response surface heatmaps*.

---

## 9. Cara Menjalankan (Quick Start)

### 1. Clone & Instalasi Dependency (Python 3.13)

```bash
git clone https://github.com/bowoop/PHOSPHOR-RESCUE-ML.git
cd PHOSPHOR-RESCUE-ML
python -m venv .venv
```

Instal paket dari `requirements.txt`:

```powershell
# Windows (PowerShell)
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```bash
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Menjalankan Dashboard Interaktif

```powershell
# Windows (PowerShell)
.\.venv\Scripts\python.exe -m streamlit run 07_Dashboard/app.py
```

```bash
# macOS / Linux
streamlit run 07_Dashboard/app.py
```

### 3. Reproduksi Ulang Pipeline (Opsional)

Jika ada penambahan data eksperimen baru di `02_Raw_Data/`, jalankan ulang Stage 2–4 secara berurutan:

```powershell
.\.venv\Scripts\python.exe tb_ml_pipeline_stage2.py
.\.venv\Scripts\python.exe tb_ml_pipeline_stage3.py
.\.venv\Scripts\python.exe tb_ml_pipeline_stage4.py
```

---

## Lisensi & Sitasi

Repository ini dikembangkan untuk riset akademik pemulihan unsur tanah jarang ($\text{Tb}^{3+}$) dan daur ulang fosfor berkelanjutan. Jika merujuk pada data eksperimen yang mendasari model ini, silakan sitasi 14 studi literatur asli yang terdata pada `01_Literature/literature_database.xlsx`.
