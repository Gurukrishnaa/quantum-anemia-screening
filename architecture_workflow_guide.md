# Member 1 (`data-classical-app`) — Full Architecture, Workflow & Specs

**Project:** *Uncertainty-Aware Quantum Kernel Learning for Robust Anemia Screening from Hematological Biomarkers*  
**Your Branch:** `data-classical-app`  
**Your Ownership:** `data/`, `src/classical_baselines.py`, `app/streamlit_app.py`

---

## 1. End-to-End System Architecture

This diagram shows how your components (**[M1]**) connect with Member 2's components (**[M2]**) through clean, read-only file handoffs.

```text
[M1] Raw CBC Datasets (Primary + External)
         │
         ▼
[M1] Data Cleaning & Leakage Control (Drop Hb, HCT; Select 4–6 Features; Assign Fixed CV Folds)
         │
         ├──► data/processed/primary_clean.csv  ───────────────────────┐
         ├──► data/processed/external_clean.csv ───────────────────────┤
         │                                                             │
         ▼                                                             ▼
[M1] src/classical_baselines.py                               [M2] src/quantum_kernel.py
     • Nested CV (Outer 5-fold, Inner 3-fold)                      • Exact same CV folds
     • Models: Random Forest, XGBoost, RBF-SVM                     • 4–6 Qubit PennyLane QSVM
     • Exports: classical_oof_probs.csv                            • Shot & Depolarizing Noise
                classical_external_probs.csv                       • Exports: quantum_oof_probs.csv
                saved classical .pkl models                                   quantum_model.pkl
         │                                                             │
         └──────────────────────────┬──────────────────────────────────┘
                                    ▼
                        [M2] src/conformal_uq.py
                             • Split-Conformal Prediction ("Abstain / Refer to Lab")
                             • Expected Calibration Error (ECE) & Reliability Diagrams
                             • Exports: conformal_thresholds.json + IEEE Figures/Tables
                                    │
                                    ▼
[M1] app/streamlit_app.py  ◄────────┘
     • Loads saved models (.pkl) + conformal_thresholds.json
     • Interactive CBC biomarker input -> Anemia Risk + Clinical Safety Decision
```

---

## 2. Complete Repository File Structure

Keep this exact folder layout so imports and file paths work identically on both laptops.

```text
quantum-anemia-screening/
├── README.md                              # [SHARED] Project overview & setup instructions
├── requirements.txt                       # [SHARED] Pinned Python dependencies
├── .gitignore                             # [SHARED] Ignore __pycache__, .venv, raw zip files
│
├── data/                                  # [M1] OWNED BY YOU
│   ├── raw/                               # Original downloaded CSVs (never modified)
│   │   ├── primary_cbc_raw.csv
│   │   └── external_cbc_raw.csv
│   ├── processed/                         # Clean, leakage-free datasets (Handoff #1 to M2)
│   │   ├── primary_clean.csv              # Includes fixed `fold` column (0..4)
│   │   ├── external_clean.csv             # External validation set
│   │   └── feature_metadata.json          # Selected 4-6 feature names, min/max ranges for UI
│   └── preprocess.py                      # Script to reproduce raw -> processed cleaning
│
├── src/
│   ├── classical_baselines.py             # [M1] OWNED BY YOU (Nested CV for RF, XGB, RBF-SVM)
│   ├── quantum_kernel.py                  # [M2] Owned by Member 2
│   └── conformal_uq.py                    # [M2] Owned by Member 2
│
├── results/                               # [SHARED OUTPUTS] Generated artifacts (Handoffs)
│   ├── models/
│   │   ├── rf_model.pkl                   # [M1] Best refit Random Forest pipeline
│   │   ├── xgb_model.pkl                  # [M1] Best refit XGBoost pipeline
│   │   ├── svm_rbf_model.pkl              # [M1] Best refit RBF-SVM pipeline
│   │   └── quantum_model.pkl              # [M2] Refit Quantum-Kernel SVM
│   ├── predictions/
│   │   ├── classical_oof_probs.csv        # [M1] Handoff #2 to M2 (Primary OOF probs)
│   │   ├── classical_external_probs.csv   # [M1] Handoff #2 to M2 (External test probs)
│   │   └── quantum_oof_probs.csv          # [M2] Quantum OOF & external probs
│   ├── metrics/
│   │   ├── classical_summary.json         # [M1] Mean ± Std (AUROC, F1, Acc, Sensitivity, Specificity)
│   │   └── conformal_thresholds.json      # [M2] Handoff #3 to M1 (for Streamlit safety layer)
│   └── figures/                           # [M2] Publication-ready 300-DPI IEEE plots
│
├── app/                                   # [M1] OWNED BY YOU
│   └── streamlit_app.py                   # Interactive clinical screening web demo
│
└── docs/                                  # [M2] Owned by Member 2
    └── paper/                             # 6-page IEEE LaTeX / Word manuscript
```

---

## 3. Tech Stack & Libraries (Member 1)

Everything runs smoothly on a standard laptop CPU with **Python 3.10 or 3.11**.

| Category | Library | Purpose |
| :--- | :--- | :--- |
| **Data Handling** | `pandas`, `numpy` | Loading, cleaning, schema alignment, stratified splitting |
| **Classical ML** | `scikit-learn` | `StratifiedKFold`, `GridSearchCV`, `Pipeline`, `StandardScaler`, `RandomForestClassifier`, `SVC` (RBF) |
| **Gradient Boosting** | `xgboost` | `XGBClassifier` baseline |
| **Serialization** | `joblib` | Saving/loading trained scikit-learn pipelines (`.pkl`) |
| **Web Demo** | `streamlit`, `plotly` | Interactive web app, input sliders, risk gauge, referral alert banner |

---

## 4. Detailed Step-by-Step Workflow (`data-classical-app`)

### Stage A: Dataset Selection & Leakage Control (`data/preprocess.py`)
1. **Acquire Two Independent Public CBC Datasets:**
   * **Primary Dataset:** Used for Nested CV training, model selection, and conformal calibration (e.g., Kaggle/Mendeley Anemia CBC dataset with ~1,000+ rows).
   * **External Validation Dataset:** A completely separate public CBC dataset used *only* for final out-of-distribution testing (proves clinical generalization for IEEE reviewers).
2. **Enforce Strict Leakage Control:**
   * **Drop `Hb` (Hemoglobin) and `HCT` (Hematocrit)** immediately from the feature matrix $X$. Why? Anemia labels are clinically defined directly from `Hb`/`HCT` thresholds; keeping them causes trivial ~99.9% accuracy via target leakage.
   * Keep only **secondary CBC biomarkers** that exist in *both* the primary and external datasets (e.g., `MCV`, `MCH`, `MCHC`, `RDW`, `RBC`, and optionally `Gender` encoded as `0/1`).
3. **Lock 4–6 Features (Quantum Hardware Constraint):**
   * Because Member 2's PennyLane Quantum Kernel maps 1 feature per qubit (4–6 qubits), you must select the **exact 4 to 6 common features** present in both datasets and save their exact order in `data/processed/feature_metadata.json`.
4. **Data Cleaning & Fixed Folds:**
   * Harmonize column names and units across both datasets (e.g., ensure `MCV` is in fL, `MCH` in pg, `MCHC` in g/dL, `RBC` in $10^6/\mu\text{L}$).
   * Handle missing values (drop rows with missing target; impute missing features *inside* the CV pipeline using `SimpleImputer(strategy='median')`—never impute before splitting).
   * Assign a fixed `fold` column (`0, 1, 2, 3, 4`) using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on `primary_clean.csv`.

### Stage B: Classical Baselines (`src/classical_baselines.py`)
1. **Nested Cross-Validation Protocol (Zero Leakage):**
   * **Outer Loop:** 5-Fold Stratified CV using the pre-assigned `fold` column from `primary_clean.csv`.
   * **Inner Loop:** 3-Fold Stratified CV (`GridSearchCV` optimizing `roc_auc`) inside each outer training split.
   * **Pipeline Rule:** Wrap `SimpleImputer` $\rightarrow$ `StandardScaler` $\rightarrow$ `Model` inside a scikit-learn `Pipeline`. This guarantees scaling statistics are computed *only* on training folds.
2. **Models to Benchmark:**
   * **Random Forest (`RF`):** Tune `n_estimators`, `max_depth`, `min_samples_leaf`.
   * **XGBoost (`XGB`):** Tune `n_estimators`, `max_depth`, `learning_rate`, `subsample`.
   * **RBF-SVM (`SVM_RBF`):** Tune `C`, `gamma` with `probability=True` (needed for ROC, ECE, and Conformal Prediction).
3. **Metrics to Compute (Mean $\pm$ Std across 5 outer folds + External Set):**
   * AUROC, AUPRC, Accuracy, F1-Score, Sensitivity (Recall for Anemia), Specificity.
4. **Refit & Export:**
   * Save out-of-fold predicted probabilities (`y_prob`) for every patient in `primary_clean.csv`.
   * Refit the best pipeline of each model on 100% of `primary_clean.csv`, evaluate on `external_clean.csv`, save external probabilities, and export `.pkl` models to `results/models/`.

### Stage C: Streamlit Clinical Screening Demo (`app/streamlit_app.py`)
Build a clean, clinician-friendly web app for your project defense:
* **Left Sidebar (Patient CBC Inputs):** Numeric inputs/sliders for the 4–6 secondary biomarkers (bounded by realistic clinical ranges from `feature_metadata.json`) + a dropdown to pick the model (`Quantum-Kernel SVM`, `RBF-SVM`, `XGBoost`, `Random Forest`) + a slider for the Conformal Risk Tolerance ($\alpha$, e.g., `0.05` or `0.10`).
* **Main Panel (Clinical Decision Output):**
  1. **Predicted Probability:** Anemia risk score (0%–100%).
  2. **Conformal Safety Layer Badge:** Uses `conformal_thresholds.json` from Member 2 to display one of three clear clinical actions:
     * **Green (`Low Risk — Non-Anemic`):** Prediction set $= \{0\}$.
     * **Red (`High Risk — Likely Anemic`):** Prediction set $= \{1\}$.
     * **Amber (`ABSTAIN / REFER TO LAB`):** Prediction set $= \{0, 1\}$ (model is uncertain; flag for confirmatory Hemoglobin lab test).
  3. **Model Comparison Tab:** Displays the saved IEEE benchmark plots from `results/figures/` (ROC, ECE, Noise Robustness).

---

## 5. Strict Handoff Contracts (Schemas)

Follow these exact CSV/JSON schemas so Member 2's scripts run on your outputs without any debugging.

### Handoff #1: `data/processed/primary_clean.csv` (You $\rightarrow$ Member 2)
| `patient_id` | `MCV` | `MCH` | `MCHC` | `RDW` | `RBC` | `label` | `fold` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `0` | `82.4` | `27.1` | `32.9` | `14.2` | `4.51` | `0` | `2` |
| `1` | `68.5` | `21.0` | `30.6` | `17.8` | `3.92` | `1` | `0` |

*(Note: `external_clean.csv` has the exact same columns except `fold` is omitted.)*

### Handoff #2: `results/predictions/classical_oof_probs.csv` (You $\rightarrow$ Member 2)
| `patient_id` | `fold` | `y_true` | `prob_rf` | `prob_xgb` | `prob_svm_rbf` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `0` | `2` | `0` | `0.142` | `0.118` | `0.165` |
| `1` | `0` | `1` | `0.891` | `0.924` | `0.873` |

### Handoff #3: `results/metrics/conformal_thresholds.json` (Member 2 $\rightarrow$ You)
```json
{
  "alpha_0.10": {
    "rf": 0.782,
    "xgb": 0.815,
    "svm_rbf": 0.764,
    "quantum_svm": 0.791
  }
}
```

---

## 6. Git Workflow Rules (Zero Merge Conflicts)

1. Always work on your branch: `git checkout data-classical-app`.
2. **Never edit** `src/quantum_kernel.py`, `src/conformal_uq.py`, or `docs/paper/`.
3. Push your handoff files (`data/processed/*` and `results/predictions/classical_*.csv`) to `main` via Pull Request once Stage A and Stage B are verified.
4. Pull from `main` once Member 2 pushes `quantum_model.pkl` and `conformal_thresholds.json` to wire up the final Streamlit app.

---

## 7. Checklist of Reviewer Red Flags to Avoid

* [ ] **No `Hb` or `HCT` anywhere in $X$** (verify `assert 'Hb' not in X.columns`).
* [ ] **No preprocessing before CV** (all imputation and `StandardScaler` must live inside `sklearn.pipeline.Pipeline`).
* [ ] **Exact same feature set & folds** shared with Member 2 so Classical vs. Quantum comparisons are 100% fair.
* [ ] **Fixed random seeds (`random_state=42`)** everywhere for full reproducibility.