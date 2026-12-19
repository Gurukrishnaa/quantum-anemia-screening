# Member 1 (`data-classical-app`) — Phased Task Breakdown & Checklist

**Project:** *Uncertainty-Aware Quantum Kernel Learning for Robust Anemia Screening from Hematological Biomarkers*  
**Reference:** [architecture_workflow_guide.md](architecture_workflow_guide.md)

---

## Phase 0: Repository & Environment Setup
- [x] Create `requirements.txt` (pin `pandas`, `numpy`, `scikit-learn`, `xgboost`, `joblib`, `streamlit`, `plotly`).
- [x] Create `.gitignore` (ignore `__pycache__/`, `.venv/`, raw zip files, OS artifacts).
- [x] Set up local Python 3.10/3.11 virtual environment and verify all library imports.
- [x] Create the exact repository folder scaffold:
  - `data/raw/`, `data/processed/`
  - `src/`
  - `results/models/`, `results/predictions/`, `results/metrics/`, `results/figures/`
  - `app/`, `docs/paper/`
- [x] Create and switch to your feature branch: `git checkout -b data-classical-app`.

---

## Phase 1: Data Acquisition, Leakage Control & Preprocessing (`data/preprocess.py`)
- [ ] Acquire Primary public CBC dataset (~1,000+ rows) and save unmodified to `data/raw/primary_cbc_raw.csv`.
- [ ] Acquire External independent public CBC dataset and save unmodified to `data/raw/external_cbc_raw.csv`.
- [ ] Harmonize column names, binary target encoding (`label`: `0`/`1`), and clinical units across both datasets (`MCV` in fL, `MCH` in pg, `MCHC` in g/dL, `RBC` in $10^6/\mu\text{L}$, etc.).
- [ ] Enforce strict leakage control: drop `Hb` and `HCT` immediately from feature matrix $X$ (`assert 'Hb' not in X.columns` and `assert 'HCT' not in X.columns`).
- [ ] Select the exact 4–6 common secondary CBC biomarkers present in both datasets (matching the 4–6 qubit PennyLane constraint).
- [ ] Drop rows with missing target labels (leave feature imputation for inside the CV `Pipeline`).
- [ ] Assign fixed 5-fold stratified CV indices (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) as the `fold` column (`0..4`) on `primary_clean.csv`.
- [ ] Export Handoff #1 artifacts:
  - `data/processed/primary_clean.csv` (includes `patient_id`, 4–6 features, `label`, `fold`)
  - `data/processed/external_clean.csv` (same columns without `fold`)
  - `data/processed/feature_metadata.json` (exact feature order + clinical min/max ranges)
- [ ] Verify Handoff #1 schema and push `data/processed/*` to `main` via Pull Request for Member 2.

---

## Phase 2: Classical Baselines & Nested Cross-Validation (`src/classical_baselines.py`)
- [ ] Build leak-free `sklearn.pipeline.Pipeline` (`SimpleImputer(strategy='median')` $\rightarrow$ `StandardScaler()` $\rightarrow$ Model).
- [ ] Implement Nested CV: 5-fold outer loop (using pre-assigned `fold` column) + 3-fold inner `GridSearchCV` optimizing `roc_auc` with `random_state=42`.
- [ ] Tune & evaluate **Random Forest (`RF`)** (`n_estimators`, `max_depth`, `min_samples_leaf`).
- [ ] Tune & evaluate **XGBoost (`XGB`)** (`n_estimators`, `max_depth`, `learning_rate`, `subsample`).
- [ ] Tune & evaluate **RBF-SVM (`SVM_RBF`)** (`C`, `gamma`, `probability=True`).
- [ ] Compute Mean $\pm$ Std metrics across 5 outer folds and on `external_clean.csv` (AUROC, AUPRC, Accuracy, F1-Score, Sensitivity, Specificity) and save to `results/metrics/classical_summary.json`.
- [ ] Export Handoff #2 predictions:
  - `results/predictions/classical_oof_probs.csv` (`patient_id`, `fold`, `y_true`, `prob_rf`, `prob_xgb`, `prob_svm_rbf`)
  - `results/predictions/classical_external_probs.csv`
- [ ] Refit best pipelines on 100% of `primary_clean.csv` and save:
  - `results/models/rf_model.pkl`
  - `results/models/xgb_model.pkl`
  - `results/models/svm_rbf_model.pkl`
- [ ] Verify Handoff #2 schema and push `results/predictions/classical_*.csv` (and models/metrics) to `main` via Pull Request for Member 2.

---

## Phase 3: Integration & Streamlit Clinical Screening Demo (`app/streamlit_app.py`)
- [ ] Pull `main` after Member 2 pushes Handoff #3 (`results/models/quantum_model.pkl`, `results/metrics/conformal_thresholds.json`, `results/figures/*`).
- [ ] Build sidebar patient CBC inputs/sliders bounded by clinical ranges from `data/processed/feature_metadata.json`.
- [ ] Add model selector (`Quantum-Kernel SVM`, `RBF-SVM`, `XGBoost`, `Random Forest`) and conformal risk tolerance slider ($\alpha$, e.g., `0.05`, `0.10`).
- [ ] Implement main panel output:
  - Predicted anemia risk probability (`0%–100%`)
  - 3-tier Conformal Safety Layer badge:
    - Green (`Low Risk — Non-Anemic`): Prediction set $= \{0\}$
    - Red (`High Risk — Likely Anemic`): Prediction set $= \{1\}$
    - Amber (`ABSTAIN / REFER TO LAB`): Prediction set $= \{0, 1\}$
- [ ] Add Model Comparison tab rendering saved IEEE benchmark plots from `results/figures/` (ROC, ECE, Noise Robustness).

---

## Phase 4: Paper Contributions, Final Verification & Defense
- [ ] Run final audit against all Reviewer Red Flags:
  - [ ] No `Hb` or `HCT` anywhere in $X$
  - [ ] No preprocessing before CV (all imputation/scaling inside `Pipeline`)
  - [ ] Exact same feature set & folds shared with Member 2
  - [ ] Fixed `random_state=42` everywhere
- [ ] Draft Member 1 paper sections (*Introduction*, *Related Work*, *Dataset & Leakage Control*, *Classical Baselines*) for Member 2's assembly in `docs/paper/`.
- [ ] Perform end-to-end smoke test of `data/preprocess.py`, `src/classical_baselines.py`, and `app/streamlit_app.py` before final review/defense.
