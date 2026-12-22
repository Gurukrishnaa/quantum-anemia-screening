# Member 2 Status & Handoff #3 Guide

**Branch:** `kartheek`  
**Scope:** `src/quantum_kernel.py`, `src/conformal_uq.py`, `docs/paper/`  
**Status:** Technical pipeline complete on real datasets — ready for Member 1's Streamlit integration (`app/streamlit_app.py`).

---

## Completed Work

1. **4-Qubit Quantum-Kernel SVM (`src/quantum_kernel.py`)**
   - Aligned with Member 1's canonical schema (`patient_id`, `label`, `fold`, features `MCV, MCH, MCHC, RBC`).
   - Added fold-safe `SimpleImputer(strategy="median")` inside `AnglePreprocessor` to handle masked sensor `NaN`s.
   - Implemented **bandwidth-scaled ZZ encoding** (`zz_bandwidth`, tuning `(bandwidth, C)` strictly inside 5×3 nested CV) with exact PennyLane `default.qubit` broadcasting and `default.mixed` depolarizing noise simulation.
   - Added `pcv` to the leakage blocklist alongside `hb`/`hct`.
   - Verified `joblib.load("results/models/quantum_model.pkl")` compatibility (saved with standard `pickle`, works with both `pickle.load` and `joblib.load`).

2. **Split-Conformal UQ, Calibration & IEEE Figures (`src/conformal_uq.py`)**
   - Merged real quantum + classical OOF (`n=722`) and external OOD (`n=972`) predictions on `patient_id`.
   - Computed leak-free fold-wise conformal evaluation (`alpha=0.10`, plus sweep `0.02..0.30`), Mondrian class-conditional thresholds, ECE/MCE, Brier, ROC-AUC, PR-AUC, F1, sensitivity, specificity, and selective accuracy.
   - Generated `conformal_thresholds.json`, CSV/LaTeX summary tables, and 5 publication-grade IEEE figures (300 DPI `.png` + vector `.pdf`).

---

## Real Results Summary

### Primary 5-Fold OOF (`n=722`, target 90% coverage, `α = 0.10`)

| Model | AUROC | F1 | Brier | ECE | OOF Cov. | Refer % | Sel. Acc. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 0.9843 | 0.9633 | 0.0415 | 0.0245 | 0.9003 | 7.6% | 0.9745 |
| XGBoost | 0.9842 | 0.9714 | 0.0356 | 0.0097 | 0.9003 | 8.0% | 0.9789 |
| RBF-SVM | 0.9786 | 0.9638 | 0.0431 | 0.0313 | 0.9017 | 6.7% | 0.9659 |
| **Quantum Kernel SVM (4q)** | **0.9802** | **0.9705** | **0.0405** | **0.0276** | **0.9030** | **7.1%** | **0.9717** |

### External OOD Validation (`n=972`, primary-calibrated `q_hat`, `MCHC` shift `31.1 → 35.7 g/dL`)

| Model | AUROC | F1 | Brier | ECE | Ext. Cov. | Refer % | Sel. Acc. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 0.8415 | 0.8051 | 0.2320 | 0.2388 | 0.6451 | 11.4% | 0.7282 |
| XGBoost | 0.8704 | 0.8249 | 0.2286 | 0.2255 | 0.6718 | 11.0% | 0.7549 |
| RBF-SVM | 0.9430 | 0.8249 | 0.2070 | 0.2251 | 0.7006 | 7.7% | 0.7592 |
| **Quantum Kernel SVM (4q)** | **0.9421** | **0.8207** | **0.2122** | **0.2307** | **0.6924** | **8.1%** | **0.7536** |

### Key Quantum Insights
- **Bandwidth ablation:** Un-tuned canonical `ZZ` (`(π−xᵢ)(π−xⱼ)`) wrapped past `2π` (`0.9391` OOF, `0.7103` external). Bandwidth-tuned `ZZ` (`bw=0.1–0.2`) lifted performance to **`0.9805 ± 0.0078` nested CV AUROC** and **`0.9421` external AUROC**.
- **NISQ robustness (`results/metrics/quantum_robustness.csv`):**
  - Finite shots degrade small-bandwidth margins (`analytic: 0.9797` → `1024: 0.9315` → `256: 0.8926` → `64: 0.8565`).
  - Depolarizing noise (`default.mixed`) stays stable across `p=0.01–0.05` (`0.9792–0.9795` AUROC; Brier `0.0418 → 0.0426`).

---

## Handoff #3 Artifacts (For Member 1's `app/streamlit_app.py`)

| Artifact | Path | Usage |
| :--- | :--- | :--- |
| Quantum model bundle | `results/models/quantum_model.pkl` | Load with `joblib.load()` or `pickle.load()`; predict via `src.quantum_kernel.predict_proba_from_bundle(bundle, df)` |
| Conformal thresholds | `results/metrics/conformal_thresholds.json` | Contains `alpha_0.05`, `alpha_0.10` (`rf`, `xgb`, `svm_rbf`, `quantum_svm`) + full `models` metadata; helper: `src.conformal_uq.conformal_predict_single(prob, q_hat)` |
| Quantum predictions | `results/predictions/quantum_oof_probs.csv`, `quantum_external_probs.csv` | OOF (`n=722`) and external (`n=972`) probabilities |
| Tables & metrics | `results/metrics/quantum_metrics.json`, `quantum_robustness.csv`, `summary_metrics.csv`, `external_summary_metrics.csv`, `conformal_sweep.csv`, `summary_table.tex`, `external_summary_table.tex` | Paper & app comparisons |
| IEEE Figures (PNG + PDF) | `results/figures/fig1_roc_curves`, `fig2_reliability_ece`, `fig3_coverage_referral`, `fig4_nisq_robustness`, `fig5_external_roc` | Embed PNGs in Streamlit comparison tab; PDFs in LaTeX |

### Quick Integration Snippet for Streamlit

```python
import json, joblib, pandas as pd
from src.quantum_kernel import predict_proba_from_bundle
from src.conformal_uq import conformal_predict_single

bundle = joblib.load("results/models/quantum_model.pkl")
thresholds = json.load(open("results/metrics/conformal_thresholds.json"))

x_df = pd.DataFrame([{"MCV": 82.0, "MCH": 26.5, "MCHC": 32.0, "RBC": 4.3}])
prob = float(predict_proba_from_bundle(bundle, x_df)[0])
q_hat = thresholds["alpha_0.10"]["quantum_svm"]
decision = conformal_predict_single(prob, q_hat)
# decision -> {"prob_anemic", "prediction_set", "abstain", "action", "message"}
```

---

## Remaining Work (Member 2)

- Draft and assemble the 6-page IEEE 2-column conference paper in `docs/paper/` (and integrate Member 1's *Introduction*, *Related Work*, *Dataset*, and *Classical Baselines* sections).
- Verify `<15%` plagiarism and finalize presentation slides.
