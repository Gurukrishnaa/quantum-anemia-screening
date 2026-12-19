# Project Plan & 2-Member Split
**Title:** *Uncertainty-Aware Quantum Kernel Learning for Robust Anemia Screening from Hematological Biomarkers*  
**Target Venue:** Indian IEEE Section Conference (ComNet, INDICON, CONECCT, or Springer LNNS/CCIS) — 6-page IEEE 2-column paper (<15% plagiarism)  
**Repository:** `quantum-anemia-screening`

---

## Core Architecture & Experiment Summary
1. **Data & Leakage Control:** Drop Hemoglobin (`Hb`) and Hematocrit (`HCT`) to prevent label leakage. Train strictly on secondary CBC indices (`MCV`, `MCH`, `MCHC`, `RDW`, `RBC`, etc.) using a primary public CBC dataset + a 2nd independent dataset for external validation.
2. **Models:** Compare classical baselines (Random Forest, XGBoost, RBF-SVM) against a 4–6 qubit PennyLane Quantum-Kernel SVM using nested cross-validation.
3. **Uncertainty & Robustness:** Wrap all models in Split-Conformal Prediction for an **"Abstain / Refer to Lab"** clinical safety layer, evaluate calibration (ECE), and benchmark robustness under finite-shot and depolarizing noise.
4. **Deliverables:** Reproducible Python codebase, interactive Streamlit web demo, publication-grade figures/tables (ROC, ECE, coverage vs. referral rate, noise curves), and the 6-page IEEE manuscript.

---

## 2-Member Role Split (Zero File Overlap)

### Member 1: Data Pipeline, Classical Baselines & Web Demo - GK
* **GitHub Branch:** `data-classical-app`
* **Owned Files & Directories:**
  * `data/` (raw datasets, cleaning scripts, train/val/external splits)
  * `src/classical_baselines.py`
  * `app/streamlit_app.py`
* **Core Responsibilities:**
  * Source and preprocess the primary and external validation CBC datasets; enforce leakage control by removing `Hb` and `HCT`.
  * Implement feature selection (top 4–6 secondary biomarkers) and export standardized processed datasets (`data/processed/`).
  * Build and run nested cross-validation for Random Forest, XGBoost, and RBF-SVM; export out-of-fold probabilities and metrics to `results/`.
  * Build the interactive Streamlit clinical screening demo (`app/streamlit_app.py`) that loads the saved models and conformal thresholds.
  * **Paper Contributions:** Draft *Introduction*, *Related Work*, *Dataset & Leakage Control*, and *Classical Baselines* sections.

---

### Member 2: Quantum Kernel, Uncertainty Quantification & Paper Assembly - Deloitte MVSK
* **GitHub Branch:** `quantum-uq-paper`
* **Owned Files & Directories:**
  * `src/quantum_kernel.py`
  * `src/conformal_uq.py`
  * `docs/paper/`
* **Core Responsibilities:**
  * Implement the 4–6 qubit PennyLane Quantum-Kernel SVM using fast statevector/density-matrix Gram matrix computation (laptop CPU-friendly) under the exact same nested CV splits.
  * Run finite-shot and depolarizing noise simulations (`default.mixed`) to generate quantum robustness curves.
  * Implement Split-Conformal Prediction (`src/conformal_uq.py`) for the "Abstain / Refer to Lab" safety layer and compute Expected Calibration Error (ECE) across both classical and quantum models.
  * Generate all publication-grade figures (ROC curves, ECE reliability diagrams, coverage vs. referral rate, noise degradation curves) and summary tables.
  * **Paper Contributions:** Draft *Quantum Kernel & Noise Methodology*, *Conformal Uncertainty Layer*, and *Results & Discussion*; assemble the final 6-page IEEE 2-column manuscript and verify <15% plagiarism.

---

## Clean Handoff Contracts (How You Sync Without Conflicts)

| Handoff | From → To | Shared Artifact (Read-Only for Receiver) |
| :--- | :--- | :--- |
| **1. Clean Splits** | Member 1 → Member 2 | `data/processed/primary_clean.csv` & `external_clean.csv` (with fixed CV fold indices) |
| **2. Classical Outputs** | Member 1 → Member 2 | `results/classical_oof_probs.csv` (for unified Conformal UQ & ROC/ECE plots) |
| **3. Final Artifacts** | Member 2 → Member 1 | `results/quantum_model.pkl` & `results/conformal_thresholds.json` (for Streamlit demo) |

---

## Execution Roadmap
* **Phase 1 (Step 1):** Member 1 locks in the primary & external CBC datasets and runs `src/classical_baselines.py`. Member 2 sets up the PennyLane environment and builds the quantum kernel prototype on synthetic/sample data.
* **Phase 2:** Member 2 runs `src/quantum_kernel.py` and `src/conformal_uq.py` on Member 1's exported splits and classical probabilities.
* **Phase 3:** Member 1 integrates final models/thresholds into `app/streamlit_app.py`. Member 2 generates all final IEEE plots/tables.
* **Phase 4:** Both members merge sections into `docs/paper/`, polish formatting, run plagiarism check (<15%), and prepare the final review presentation.