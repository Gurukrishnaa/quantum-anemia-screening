# Uncertainty-Aware Quantum Kernel Learning for Robust Anemia Screening from Hematological Biomarkers

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PennyLane](https://img.shields.io/badge/Quantum-PennyLane-brightgreen.svg)](https://pennylane.ai/)
[![Streamlit](https://img.shields.io/badge/Demo-Streamlit-red.svg)](https://streamlit.io/)
[![Target Venue](https://img.shields.io/badge/Target-IEEE%20Conference-navy.svg)](#)

An uncertainty-aware clinical ML/QML pipeline for **anemia screening from secondary Complete Blood Count (CBC) biomarkers** without label leakage, combining **PennyLane Quantum Kernel SVMs**, **classical ensemble/kernel baselines**, and **Split-Conformal Prediction** for a calibrated **"Abstain / Refer to Lab"** clinical safety layer.

---

## Overview

In standard CBC-based anemia datasets, Hemoglobin (`Hb`) and Hematocrit (`HCT`) directly define the diagnostic label, leading to trivial data leakage when included as input features. This project investigates whether **secondary hematological indices** (`MCV`, `MCH`, `MCHC`, `RDW`, `RBC`, etc.) can support reliable anemia screening when paired with:

1. **Strict Leakage Control:** Dropping `Hb` and `HCT` and validating generalization on a second independent public CBC dataset.
2. **Quantum vs. Classical Benchmarking:** Comparing a 4–6 qubit **PennyLane Quantum-Kernel SVM** against **Random Forest**, **XGBoost**, and **RBF-SVM** under identical nested cross-validation splits.
3. **Clinical Uncertainty Quantification:** Wrapping all models in **Split-Conformal Prediction** to provide finite-sample coverage guarantees and an **"Abstain / Refer to Lab"** decision layer, alongside Expected Calibration Error (ECE) analysis.
4. **NISQ Robustness Evaluation:** Benchmarking quantum kernel performance under **finite-shot sampling** and **depolarizing noise** (`default.mixed`).

---

## Planned Repository Structure

```text
quantum-anemia-screening/
├── 2_member_project_plan.md     # Detailed 2-member split, handoff contracts & roadmap
├── README.md                    # Project overview and setup guide
├── data/
│   ├── raw/                     # Raw primary & external CBC datasets
│   └── processed/               # Cleaned, leakage-free splits (primary_clean.csv, external_clean.csv)
├── src/
│   ├── classical_baselines.py   # Nested CV for RF, XGBoost, RBF-SVM + OOF probabilities
│   ├── quantum_kernel.py        # 4–6 qubit PennyLane Quantum-Kernel SVM + noise simulations
│   └── conformal_uq.py          # Split-Conformal Prediction, ECE, and publication plots
├── app/
│   └── streamlit_app.py         # Interactive clinical screening & abstention web demo
├── results/                     # OOF probabilities, saved models, conformal thresholds & figures
└── docs/
    └── paper/                   # 6-page IEEE 2-column conference manuscript
```

---

## Team & Branching Workflow

To enable parallel development with zero file conflicts, the project is split across two dedicated feature branches:

| Member | Branch | Owned Scope | Key Deliverables |
| :--- | :--- | :--- | :--- |
| **Member 1** | `data-classical-app` | `data/`, `src/classical_baselines.py`, `app/streamlit_app.py` | Leakage-free preprocessing, feature selection, classical nested CV, Streamlit demo |
| **Member 2** | `quantum-uq-paper` | `src/quantum_kernel.py`, `src/conformal_uq.py`, `docs/paper/` | Quantum-Kernel SVM, noise/shot robustness, conformal UQ, IEEE figures & paper |

### Handoff Contracts
1. **Clean Splits (`Member 1 → Member 2`):** `data/processed/primary_clean.csv` and `data/processed/external_clean.csv` with fixed CV fold indices.
2. **Classical Outputs (`Member 1 → Member 2`):** `results/classical_oof_probs.csv` for unified Conformal UQ, ROC, and ECE comparisons.
3. **Final Artifacts (`Member 2 → Member 1`):** `results/quantum_model.pkl` and `results/conformal_thresholds.json` for integration into `app/streamlit_app.py`.

---

## Execution Roadmap

- **Phase 1:** Lock in primary & external CBC datasets with `Hb`/`HCT` removed and run classical baselines (`Member 1`); set up PennyLane environment and prototype quantum kernel (`Member 2`).
- **Phase 2:** Run Quantum-Kernel SVM (noiseless, finite-shot, depolarizing noise) and Split-Conformal UQ across all models (`Member 2`).
- **Phase 3:** Integrate saved models and conformal thresholds into the Streamlit app (`Member 1`); generate publication-grade ROC, ECE, coverage-vs-referral, and noise curves (`Member 2`).
- **Phase 4:** Assemble the 6-page IEEE 2-column manuscript in `docs/paper/`, verify `<15%` plagiarism, and prepare the final presentation.

---

## Target Deliverables
- Reproducible Python codebase for leakage-free classical & quantum anemia screening
- Interactive Streamlit clinical decision-support demo with **Abstain / Refer to Lab** alerts
- Publication-grade figures & tables (ROC-AUC, ECE reliability diagrams, coverage vs. referral rate, NISQ noise degradation)
- 6-page IEEE 2-column conference paper
