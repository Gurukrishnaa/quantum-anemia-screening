# Handoff Guide for Member 2 (`kartheek` / `quantum-uq-paper`)

Both **Phase 1** (leakage-free data preprocessing) and **Phase 2** (classical baselines with 5×3 nested CV) are complete and ready for you to run `src/quantum_kernel.py` and `src/conformal_uq.py`.

---

## 1. Delivered Files & Exact Schemas

### Handoff #1 — Clean Datasets (`data/processed/`)
| File | Rows | Exact Columns | Notes |
| :--- | :---: | :--- | :--- |
| `data/processed/primary_clean.csv` | **722** | `patient_id, MCV, MCH, MCHC, RBC, label, fold` | `label`: `0` = 146, `1` = 576; `fold`: `0..4` (`144–145` rows/fold, `StratifiedKFold(random_state=42)`) |
| `data/processed/external_clean.csv` | **972** | `patient_id, MCV, MCH, MCHC, RBC, label` | `label`: `0` = 349, `1` = 623 (independent cohort) |
| `data/processed/feature_metadata.json` | — | JSON | Exact feature order (`["MCV", "MCH", "MCHC", "RBC"]`), units, bounds, missing counts, and full leakage audit |

- **Important:** Physically impossible sensor/entry errors were masked to `NaN` (not imputed before CV):
  - `primary_clean.csv`: `MCV`: 4, `MCH`: 7, `MCHC`: 7, `RBC`: 6 `NaN`s
  - `external_clean.csv`: `MCV`: 1, `RBC`: 1 `NaN`s
  - Make sure your `src/quantum_kernel.py` pipeline fits `SimpleImputer(strategy="median")` + `StandardScaler()` strictly inside each CV training fold.

### Handoff #2 — Classical Baseline Outputs (`results/`)
| File | Exact Columns / Contents |
| :--- | :--- |
| `results/predictions/classical_oof_probs.csv` | `patient_id, fold, y_true, prob_rf, prob_xgb, prob_svm_rbf` (`722` rows, no `NaN`s) |
| `results/predictions/classical_external_probs.csv` | `patient_id, y_true, prob_rf, prob_xgb, prob_svm_rbf` (`972` rows, no `NaN`s) |
| `results/metrics/classical_summary.json` | Nested CV Mean ± Std, pooled OOF metrics, per-fold metrics, external validation metrics, and best hyperparameters |
| `results/models/rf_model.pkl` | Refitted Random Forest `Pipeline` |
| `results/models/xgb_model.pkl` | Refitted XGBoost `Pipeline` |
| `results/models/svm_rbf_model.pkl` | Refitted RBF-SVM `Pipeline` |

---

## 2. Quick Schema Alignment Note (vs. `docs/member2_status.md`)

I did **not** edit your files (`src/quantum_kernel.py`, `src/conformal_uq.py`). Our files follow the canonical paths and names from `architecture_workflow_guide.md`, which differ slightly from `docs/member2_status.md`:

| Item | Actual File / Column Name (Member 1) | Expected in `docs/member2_status.md` |
| :--- | :--- | :--- |
| Primary ID column | `patient_id` | `sample_id` |
| Target column (data CSVs) | `label` | `target` |
| Classical OOF path | `results/predictions/classical_oof_probs.csv` | `results/classical_oof_probs.csv` |
| Classical External path | `results/predictions/classical_external_probs.csv` | `results/classical_external_probs.csv` |
| Classical prob columns | `prob_rf`, `prob_xgb`, `prob_svm_rbf` | `rf_prob`, `xgb_prob`, `rbf_svm_prob` |

Either pass these paths/column names via CLI args or add a tiny mapping dict in your scripts when loading them.

---

## 3. Data Cleaning & Leakage-Control Audit (For the Paper)

- **Target Leakage Dropped:** `HGB` & `HCT` (primary) and `Hb` & `PCV` (external) removed immediately with hard assertions.
- **Selected Features (4 qubits):** `MCV` (fL), `MCH` (pg), `MCHC` (g/dL), `RBC` ($10^6/\mu\text{L}$).
- **Primary Raw (`1,281` rows) → Clean (`722` rows):**
  - Excluded **131** non-anemia hematological disorders (`Thrombocytopenia`: 73, `Leukemia`: 47, `Leukemia with thrombocytopenia`: 11).
  - Removed **428** duplicate `(MCV, MCH, MCHC, RBC, label)` rows *before* CV splitting to prevent train–val leakage.
  - Masked corrupt entries (`MCV < 40` or `> 130`, `MCH > 45`, `MCHC < 20` or `> 42`, `RBC < 1.5` or `> 8.0`) to `NaN`.
- **External Raw (`1,000` rows) → Clean (`972` rows):**
  - Removed **28** exact duplicate rows; masked **2** corrupt values (`MCV = 29.6`, `RBC = 1.47`) to `NaN`.
- **Key Domain Shift (great for Discussion):** Median `MCHC` shifts from **31.1 g/dL** (primary) to **35.7 g/dL** (external).

---

## 4. Classical Baseline Results (5×3 Nested CV, Zero `Hb`/`HCT` Leakage)

| Model | Nested CV AUROC (Mean ± Std) | Nested CV AUPRC | Nested CV F1 | External AUROC | External AUPRC | External Sens | External Spec |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (`rf`)** | `0.9846 ± 0.0083` | `0.9962 ± 0.0020` | `0.9634 ± 0.0122` | `0.8415` | `0.8838` | `0.9711` | `0.2120` |
| **XGBoost (`xgb`)** | `0.9844 ± 0.0135` | `0.9960 ± 0.0036` | `0.9715 ± 0.0088` | `0.8704` | `0.9237` | `0.9567` | `0.3524` |
| **RBF-SVM (`svm_rbf`)** | `0.9791 ± 0.0086` | `0.9946 ± 0.0027` | `0.9639 ± 0.0131` | **`0.9430`** | **`0.9747`** | `0.9679` | `0.3238` |

**Paper highlight:** Tree ensembles slightly lead on in-distribution CV, but **kernel-based `RBF-SVM` achieves +7.3 to +10.2 higher AUROC on external OOD validation (`0.9430`)**. All three models show low specificity (`0.21–0.35`) at threshold `0.50` under shift — directly motivating your **Split-Conformal "Abstain / Refer to Lab"** layer.

---

## 5. What Member 1 Needs Back (Handoff #3 for Phase 3 Streamlit Demo)

Once you run `src/quantum_kernel.py` and `src/conformal_uq.py` on the real splits, please push to `main`:
1. `results/models/quantum_model.pkl` (or let us know the exact path if saved in `results/`)
2. `results/metrics/conformal_thresholds.json` (with `alpha` levels like `0.05` / `0.10` for `rf`, `xgb`, `svm_rbf`, `quantum_svm`)
3. `results/figures/` (`fig1_roc_curves`, `fig2_reliability_ece`, `fig3_coverage_referral`, `fig4_nisq_robustness` as PNGs for the Streamlit Model Comparison tab)
