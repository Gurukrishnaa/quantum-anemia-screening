# Member 2 Progress & Handoff Guide

**Branch:** `kartheek`  
**Scope:** `src/quantum_kernel.py`, `src/conformal_uq.py`, `docs/paper/`

---

## Completed

1. **Environment Verified**
   - Python `3.10.0` with `pennylane 0.42.3`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, and `joblib`.

2. **Quantum-Kernel SVM (`src/quantum_kernel.py`)**
   - 4–6 qubit PennyLane `ZZ`-feature-map kernel SVM with ring/linear entanglement.
   - Fast $O(N)$ statevector Gram matrix (`default.qubit`) and density-matrix Hilbert–Schmidt Gram matrix (`default.mixed`) for depolarizing noise sweeps.
   - Finite-shot projective sampling with PSD projection, plus direct compute-uncompute circuit verifier (`pair_kernel_shots_circuit`).
   - Built-in label-leakage guard blocking `Hb` / `HCT` columns.
   - Leak-free nested CV aligned to Member 1's outer `fold` column, external validation scoring, and Streamlit-ready bundle export (`predict_proba_from_bundle`).
   - Verified end-to-end with `--demo` (synthetic 5-feature CBC data in `results/demo/`).

3. **Split-Conformal UQ, Calibration & IEEE Plots (`src/conformal_uq.py`)**
   - Finite-sample valid Split-Conformal Prediction (LAC score `1 - P(y | x)`), supporting marginal `q_hat` and class-conditional Mondrian thresholds (`q_hat_0`, `q_hat_1`).
   - Leak-free fold-wise OOF conformal evaluation and single-patient helper (`conformal_predict_single`) for `app/streamlit_app.py`.
   - Clinical decision rule: `{0}` → Low Risk, `{1}` → High Risk, `{0,1}` or `{}` → **Abstain / Refer to Lab**.
   - Computes ROC-AUC, PR-AUC, F1, Sensitivity, Specificity, Brier, ECE, MCE, coverage, referral rate, and selective accuracy.
   - Exports `conformal_thresholds.json`, `conformal_sweep.csv`, `summary_metrics.csv`, `summary_table.tex`, and 4 IEEE figures (300 DPI PNG + vector PDF).
   - Verified end-to-end with `--demo` (outputs in `results/demo/`).

---

## Expected From Member 1 (Read-Only Inputs)

| File | Required Columns |
| :--- | :--- |
| `data/processed/primary_clean.csv` | `sample_id`, `target` (0/1), `fold` (0–4), and 4–6 unscaled CBC features (no `Hb`/`HCT`) |
| `data/processed/external_clean.csv` | `sample_id`, `target` (0/1), and the exact same 4–6 feature columns |
| `results/classical_oof_probs.csv` | `sample_id`, `fold`, `y_true`, `rf_prob`, `xgb_prob`, `rbf_svm_prob` |
| `results/classical_external_probs.csv` | *(Optional)* `sample_id`, `y_true`, `rf_prob`, `xgb_prob`, `rbf_svm_prob` |

---

## How to Run Once Member 1 Finishes

```powershell
python src/quantum_kernel.py
python src/conformal_uq.py
```

**Artifacts handed back to Member 1:**
- `results/quantum_model.pkl`
- `results/conformal_thresholds.json`

**Paper artifacts generated:**
- `results/summary_metrics.csv` and `results/summary_table.tex`
- `results/figures/fig1_roc_curves.{png,pdf}`
- `results/figures/fig2_reliability_ece.{png,pdf}`
- `results/figures/fig3_coverage_referral.{png,pdf}`
- `results/figures/fig4_nisq_robustness.{png,pdf}`

---

## Remaining Work (Member 2)

- Run both scripts on Member 1's exported real datasets and classical probabilities.
- Draft and assemble the 6-page IEEE 2-column paper in `docs/paper/`.
