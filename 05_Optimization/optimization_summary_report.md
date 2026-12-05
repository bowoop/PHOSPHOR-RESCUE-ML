# PHOSPHOR-RESCUE-ML — Laporan Ringkas Tahap 4 (XAI SHAP & Optimasi Terkendala)

## 1. Ringkasan Model Terlatih & Performa OOF (GroupKFold / LeaveOneGroupOut)

| Task | Best Model | CV Strategy | OOF R² | OOF RMSE | OOF MAE | Target Transform |
|---|---|---|---:|---:|---:|---|
| Tb Removal (%) | HistGBM | GroupKFold(5) | 0.2372 | 27.0163 | 22.8052 | none |
| Tb Capacity (mg/g) | SVR | GroupKFold(5) | 0.5183 | 12.7759 | 7.2949 | none |
| log10(Alpha Tb/Eu) | ExtraTrees | LeaveOneGroupOut | -0.7347 | 0.9888 | 0.9155 | log10 |
| log10(Alpha Tb/La) | CatBoost | LeaveOneGroupOut | -0.7545 | 1.6956 | 1.5947 | log10 |
| Tb Desorption Efficiency (%) | XGBoost | GroupKFold(5) | 0.4051 | 23.4799 | 17.9777 | none |

## 2. Top-5 Fitur Paling Berpengaruh (SHAP)

### Tb Removal (%) (`1a_Tb_Removal_pct`, TreeExplainer)
- **#1 `Log10_Tb_Loading_Ceiling`** — Mean |SHAP| = `8.6721` (mean signed `-0.1899`)
- **#2 `Effective_pH`** — Mean |SHAP| = `7.2801` (mean signed `-0.0674`)
- **#3 `Log10_Adsorbent_Dose_gL`** — Mean |SHAP| = `3.9408` (mean signed `+0.4932`)
- **#4 `Has_Metal_Oxide_Site`** — Mean |SHAP| = `3.1337` (mean signed `+0.0981`)
- **#5 `Is_Multicomponent`** — Mean |SHAP| = `2.6446` (mean signed `-0.2209`)

### Tb Capacity (mg/g) (`1b_Tb_Capacity_mgg`, KernelExplainer + PermutationImportance)
- **#1 `Log10_Tb_Loading_Ceiling`** — Mean |SHAP| = `3.5412` (mean signed `+0.0087`)
- **#2 `Log10_Initial_Tb_mgL`** — Mean |SHAP| = `2.2048` (mean signed `+0.1503`)
- **#3 `Log10_Particle_Size_um`** — Mean |SHAP| = `1.4663` (mean signed `+0.0710`)
- **#4 `Has_Amine_Nitrogen`** — Mean |SHAP| = `1.3250` (mean signed `+0.0677`)
- **#5 `Effective_pH`** — Mean |SHAP| = `0.9818` (mean signed `-0.0373`)

### log10(Alpha Tb/Eu) (`2a_log10_Alpha_Tb_Eu`, TreeExplainer)
- **#1 `Adsorbent_Type_MOF`** — Mean |SHAP| = `0.1615` (mean signed `-0.0169`)
- **#2 `Log10_Contact_Time_min`** — Mean |SHAP| = `0.0988` (mean signed `-0.0040`)
- **#3 `Log1p_REE_Competition_Ratio`** — Mean |SHAP| = `0.0968` (mean signed `-0.0157`)
- **#4 `Has_Phosphorus`** — Mean |SHAP| = `0.0854` (mean signed `+0.0178`)
- **#5 `Has_Carboxyl`** — Mean |SHAP| = `0.0780` (mean signed `-0.0118`)

### log10(Alpha Tb/La) (`2b_log10_Alpha_Tb_La`, TreeExplainer)
- **#1 `Log1p_REE_Competition_Ratio`** — Mean |SHAP| = `0.1189` (mean signed `-0.0044`)
- **#2 `Log10_Contact_Time_min`** — Mean |SHAP| = `0.0863` (mean signed `+0.0024`)
- **#3 `Adsorbent_Type_MOF`** — Mean |SHAP| = `0.0841` (mean signed `-0.0044`)
- **#4 `Is_Real_Leachate`** — Mean |SHAP| = `0.0426` (mean signed `+0.0017`)
- **#5 `Has_Metal_Oxide_Site`** — Mean |SHAP| = `0.0326` (mean signed `+0.0001`)

### Tb Desorption Efficiency (%) (`3_Tb_Desorption_pct`, TreeExplainer)
- **#1 `Log10_Eluent_Conc_molL`** — Mean |SHAP| = `18.2059` (mean signed `+0.9536`)
- **#2 `Adsorbent_Dose_gL`** — Mean |SHAP| = `2.1214` (mean signed `-0.2268`)
- **#3 `Is_Strong_Mineral_Acid_Eluent`** — Mean |SHAP| = `1.7953` (mean signed `+0.2867`)
- **#4 `Log10_Elution_Time_min`** — Mean |SHAP| = `1.7104` (mean signed `-0.3410`)
- **#5 `Eluent_Category_Chelating_Agent`** — Mean |SHAP| = `0.8855` (mean signed `-0.1816`)

## 3. Rekomendasi Kondisi Operasi Optimal (Strict Empirical Applicability Domain)

> Seluruh simulasi dibatasi ketat pada rentang `[min, max]` empiris masing-masing pasangan `Adsorbent_Type` / `FG_Family` / `Eluent_Category` untuk mencegah ekstrapolasi non-fisik.

### A. Adsorpsi (Komposit Removal & Kapasitas + Pareto Front)
- **Top-1 Rekomendasi:** `Magnetic Biopolymer Nanocomposite` (`Carboxylate_Amine_Biopolymer`), `Effective_pH = 5.50`, `Acid_Molarity_M = 0.00 M` (`None`), dosis `1.400 g/L`, waktu `120.0 min`, suhu `45.0 °C`.
- **Prediksi:** `Tb_Removal_pct = 81.20%`, `Tb_Capacity_mgg = 36.04 mg/g`, `Composite_Score = 0.7723`.

### B. Selektivitas Pemisahan (Tb/Eu & Tb/La)
- **Top-1 Rekomendasi:** `MOF` (`MOF_Coordination`), `Effective_pH = 4.00`, `Acid_Molarity_M = 0.00 M` (`None`), dosis `1.063 g/L`.
- **Prediksi:** `log10(Alpha_Tb_Eu) = 1.579` (`Alpha ≈ 37.92`), `log10(Alpha_Tb_La) = 1.856` (`Alpha ≈ 71.85`).
- *Catatan Ilmiah:* Model selektivitas dilatih hanya pada 4 `Study_ID` unik per target; generalisasi lintas-material bersifat terbatas (*LeaveOneGroupOut* negatif R²), sehingga optimasi ini valid sebagai panduan komparatif di dalam keluarga material yang sudah teramati.

### C. Desorpsi & Elusi Tb3+
- **Top-1 Rekomendasi:** Eluen `Mineral_Acid` (`0.398 mol/L`) pada `Activated Carbon` (`Carbon_Cellulose_Hydroxyl`), waktu `240.0 min`, suhu `25.0 °C`.
- **Prediksi:** `Tb_Desorption_Efficiency_pct = 79.66%`.