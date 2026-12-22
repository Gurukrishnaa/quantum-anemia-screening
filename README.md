# Uncertainty-Aware Quantum Kernel Learning for Robust Anemia Screening from Hematological Biomarkers

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![PennyLane](https://img.shields.io/badge/Quantum-PennyLane%200.42.3-brightgreen.svg)](https://pennylane.ai/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn%20%2B%20XGBoost-orange.svg)](https://scikit-learn.org/)
[![Conformal UQ](https://img.shields.io/badge/UQ-Split--Conformal%20(LAC)-purple.svg)](#5-split-conformal-uncertainty-quantification--calibration)
[![Streamlit](https://img.shields.io/badge/Demo-Streamlit-red.svg)](https://streamlit.io/)
[![Target Venue](https://img.shields.io/badge/Target-IEEE%206--Page%20Conference-navy.svg)](#10-ieee-6-page-manuscript-blueprint)

> **Status:** Complete & Audited — All 4 models (`RF`, `XGB`, `RBF-SVM`, `4-Qubit QK-SVM`), Split-Conformal UQ, NISQ noise/shot sweeps, external OOD validation (`n = 972`), 5 publication-grade 300-DPI IEEE figures, LaTeX tables, and interactive Streamlit clinical demo are finished and verified (**39/39 automated audit checks passed**).

---

## Table of Contents
1. [Abstract & Key Contributions](#1-abstract--key-contributions)
2. [End-to-End System Architecture](#2-end-to-end-system-architecture)
3. [Datasets, Cleaning & Leakage-Control Audit](#3-datasets-cleaning--leakage-control-audit)
4. [Models & Experimental Methodology](#4-models--experimental-methodology)
5. [Split-Conformal Uncertainty Quantification & Calibration](#5-split-conformal-uncertainty-quantification--calibration)
6. [Complete Experimental Results](#6-complete-experimental-results)
   - [6.1 Primary Cohort — 5×3 Nested CV (Mean ± Std)](#61-primary-cohort--53-nested-cv-mean--std)
   - [6.2 Primary Cohort — Pooled OOF + Conformal UQ (n = 722, α = 0.10)](#62-primary-cohort--pooled-oof--conformal-uq-n--722-α--010)
   - [6.3 External OOD Validation Cohort (n = 972, MCHC Shift)](#63-external-ood-validation-cohort-n--972-mchc-shift)
   - [6.4 Split-Conformal Thresholds & Coverage–Referral Trade-Off](#64-split-conformal-thresholds--coveragereferral-trade-off)
   - [6.5 Quantum Encoding Ablation & NISQ Robustness](#65-quantum-encoding-ablation--nisq-robustness)
7. [Publication Figures & LaTeX Artifacts](#7-publication-figures--latex-artifacts)
8. [Interactive Clinical Screening Demo (Streamlit)](#8-interactive-clinical-screening-demo-streamlit)
9. [Repository Structure & Reproducibility](#9-repository-structure--reproducibility)
10. [IEEE 6-Page Manuscript Blueprint](#10-ieee-6-page-manuscript-blueprint)
11. [Team Split & Key Limitations](#11-team-split--key-limitations)

---

## 1. Abstract & Key Contributions

Most machine-learning anemia screening studies inadvertently include Hemoglobin (`Hb`/`HGB`) and Hematocrit (`HCT`/`PCV`) as input features. Because clinical anemia diagnosis is defined directly by thresholds on those biomarkers, including them induces severe target leakage and inflated accuracies (~99.9%). This repository presents a **leakage-free, uncertainty-aware clinical screening framework** that operates strictly on **four secondary Complete Blood Count (CBC) indices** (`MCV`, `MCH`, `MCHC`, `RBC`) and compares three classical baselines (**Random Forest**, **XGBoost**, **RBF-SVM**) against a **4-qubit PennyLane Quantum-Kernel SVM (QK-SVM)** under identical 5×3 nested cross-validation splits and an independent external validation cohort (`n = 972`).

### Core Scientific Contributions (For Paper *Introduction* & *Conclusion*)
1. **Strict Multi-Layer Leakage Control:** Removes all direct diagnostic indicators (`HGB`, `HCT`, `Hb`, `PCV`), excludes 131 non-anemia hematological disorders (`Thrombocytopenia`, `Leukemia`), deduplicates **428** hidden duplicate red-cell profiles (`MCV, MCH, MCHC, RBC, label`) *prior* to cross-validation splitting, and keeps all imputation (`SimpleImputer(strategy="median")`) and scaling (`StandardScaler`) strictly inside training folds.
2. **Bandwidth-Tuned 4-Qubit Quantum Kernel SVM:** Demonstrates that canonical Havlíček `ZZ` encoding suffers severe $2\pi$ phase aliasing (`0.9391` OOF AUROC, `0.7103` external AUROC), whereas bandwidth-scaled `ZZ` encoding (`bw ∈ {0.1, 0.2}`) lifts performance to **`0.9805 ± 0.0078` nested CV AUROC** and **`0.9421` external OOD AUROC**—outperforming Random Forest by **`+10.1` points** and XGBoost by **`+7.2` points** under real-world inter-lab shift.
3. **Finite-Sample Conformal Clinical Safety Layer:** Wraps all four models in Split-Conformal Prediction (LAC nonconformity score `1 - P(y | x)`), enabling an **"Abstain / Refer to Lab"** action for ambiguous or atypical cases. At `α = 0.10`, **QK-SVM achieves the highest selective specificity (`0.9369`)** of all four models with a `7.1%` referral rate.
4. **Honest NISQ Hardware Characterization:** Quantifies quantum kernel behavior under finite-shot projective sampling (`64–1024` shots) and depolarizing noise (`default.mixed`, `p = 0.00–0.05`).
5. **Reproducible End-to-End Artifacts & Clinical Demo:** Ships byte-exact preprocessing, automated 39-check auditing, 5 publication-grade 300-DPI IEEE figures (PNG + PDF), LaTeX tables, and an interactive Streamlit screening app with PennyLane-free exact NumPy statevector parity (`2.716 × 10⁻¹⁶`).

> **Key framing for IEEE reviewers:** This work does *not* claim universal quantum supremacy on 4-feature tabular data. Instead, it establishes **competitive 4-qubit kernel generalization**, **superior tree-vs-kernel OOD robustness under inter-lab shift**, **best-in-class selective specificity under Split-Conformal abstention**, and **transparent NISQ limits**.

---

## 2. End-to-End System Architecture

```mermaid
flowchart TD
    subgraph S1["Stage 1: Data Acquisition & Leakage Control (data/preprocess.py)"]
        R1["Primary Raw CBC CSV<br/>(n = 1,281, 15 cols)"]
        R2["External Raw CBC CSV<br/>(n = 1,000, 9 cols)"]
        LC["Drop HGB, HCT, Hb, PCV<br/>Exclude Non-Anemia (n = 131)<br/>Deduplicate Before Split (428 / 28)<br/>Mask Corrupt Values to NaN"]
        P1["primary_clean.csv<br/>(n = 722, 4 feats, 5 folds)"]
        P2["external_clean.csv<br/>(n = 972, 4 feats, OOD)"]
        PM["feature_metadata.json"]
        R1 --> LC
        R2 --> LC
        LC --> P1
        LC --> P2
        LC --> PM
    end

    subgraph S2["Stage 2: Leak-Free 5×3 Nested CV Modeling"]
        CB["Classical Baselines (src/classical_baselines.py)<br/>Pipeline: MedianImputer → StandardScaler → Model<br/>RF · XGBoost · RBF-SVM"]
        QK["Quantum Kernel SVM (src/quantum_kernel.py)<br/>4-Qubit PennyLane H-RZ-ZZ (ring, reps=2)<br/>Bandwidth-Scaled Fidelity Kernel + SVC"]
        NS["NISQ Robustness Sweeps<br/>Finite Shots (64..1024) +<br/>Depolarizing Noise (p = 0.00..0.05)"]
        P1 --> CB
        P2 --> CB
        P1 --> QK
        P2 --> QK
        QK --> NS
    end

    subgraph S3["Stage 3: Conformal UQ, Calibration & Figures (src/conformal_uq.py)"]
        UQ["Split-Conformal Prediction (LAC + Mondrian)<br/>Nonconformity: s(x,y) = 1 - P(y|x)<br/>Calibration: ECE · MCE · Brier · Sweep α=0.02..0.30"]
        ART["IEEE Artifacts<br/>conformal_thresholds.json<br/>summary_table.tex · external_summary_table.tex<br/>fig1..fig5 (300-DPI PNG + Vector PDF)"]
        CB --> UQ
        QK --> UQ
        NS --> ART
        UQ --> ART
    end

    subgraph S4["Stage 4: Clinical Screening Demo (app/streamlit_app.py)"]
        UI["Interactive Streamlit App<br/>3-Tier Conformal Safety Banner<br/>{0} Low Risk | {1} High Risk | {0,1}/∅ ABSTAIN<br/>OOD Warning + Exact NumPy ZZ Fallback"]
        ART --> UI
        CB --> UI
        QK --> UI
        PM --> UI
    end
```

For full mathematical equations, module specifications, and the 6-page IEEE writing guide, see [architecture_workflow_guide.md](architecture_workflow_guide.md).

---

## 3. Datasets, Cleaning & Leakage-Control Audit

### 3.1 Dataset Provenance & Harmonization
| Cohort | Source | Raw Rows | Excluded Non-Anemia | Exact Duplicates Removed | Clean Rows | Class 0 (Non-Anemic) | Class 1 (Anemic) | Leakage Columns Dropped |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Primary (CV & Calibration)** | Kaggle — *Anemia Types Classification* (`diagnosed_cbc_data_v4.csv`) | `1,281` | `131` | `428` | **`722`** | `146` (`20.2%`) | `576` (`79.8%`) | `HGB`, `HCT` |
| **External (OOD Validation)** | GitHub — `pjbk/anemia-DSS` (`dataset.csv`) | `1,000` | `0` | `28` | **`972`** | `349` (`35.9%`) | `623` (`64.1%`) | `Hb`, `PCV` |

- **Excluded non-anemia disorders in primary cohort (`131` rows):** `Thrombocytopenia` (`73`), `Leukemia` (`47`), `Leukemia with thrombocytopenia` (`11`).
- **Hidden duplicate leakage caught:** Although raw primary data had only `49` full-row duplicates across 15 columns, **`428` rows** were exact duplicates on `(MCV, MCH, MCHC, RBC, label)`. Removing them *before* `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` eliminated silent train–validation memorization.
- **5-fold split sizes (`primary_clean.csv`):** Fold `0`: `145`, Fold `1`: `145`, Fold `2`: `144`, Fold `3`: `144`, Fold `4`: `144`.

### 3.2 Selected Secondary CBC Biomarkers (4-Qubit Constraint)
| Feature | Unit | Physiological Bounds | Primary Min–Max | Primary Median | External Median | Outliers Masked → `NaN` (Primary / External) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `MCV` | `fL` | `[40.0, 130.0]` | `46.6 – 122.1` | `84.75` | `80.70` | `4` / `1` |
| `MCH` | `pg` | `[10.0, 45.0]` | `11.4 – 41.2` | `26.50` | `28.70` | `7` / `0` |
| `MCHC` | `g/dL` | `[20.0, 42.0]` | `20.2 – 42.0` | **`31.10`** | **`35.70`** | `7` / `0` |
| `RBC` | `10⁶/µL` | `[1.5, 8.0]` | `1.91 – 6.90` | `4.445` | `4.11` | `6` / `1` |

> **Corrupt values masked (not imputed before CV):** Primary raw contained impossible entries such as `MCV = -79.3` / `990.0`, `MCH = 3117.0`, `MCHC = 11.5` / `92.8`, and `RBC = 1.36` / `90.8`. External raw had `MCV = 29.6` and `RBC = 1.47`. Masking them to `NaN` preserves all imputation inside each CV training fold.
>
> **Notable inter-lab domain shift:** Primary median `MCHC` is **`31.10 g/dL`** vs. external **`35.70 g/dL`** (`+4.6 g/dL` shift), making the external cohort a realistic stress test for out-of-distribution generalization and conformal coverage breakdown.

---

## 4. Models & Experimental Methodology

All four models share the **exact same 4 secondary CBC features** (`MCV`, `MCH`, `MCHC`, `RBC`), the **exact same outer 5-fold stratified split (`random_state=42`)**, and **zero pre-CV preprocessing** (`SimpleImputer(strategy="median") → StandardScaler() → Model` fit strictly inside each training fold). Inner hyperparameter selection uses 3-fold `StratifiedKFold` optimizing `roc_auc` (rank-based and robust to the `79.8%` anemic class imbalance).

### 4.1 Model Summary & Hyperparameter Tuning

| Model | Library | Hyperparameter Grid (3-Fold Inner CV) | Final Refit Best Hyperparameters |
| :--- | :--- | :--- | :--- |
| **Random Forest (`rf`)** | `scikit-learn` | `n_estimators ∈ {100,200,300}`, `max_depth ∈ {None,5,10}`, `min_samples_leaf ∈ {1,2,4}` | `n_estimators=300, max_depth=10, min_samples_leaf=1` |
| **XGBoost (`xgb`)** | `xgboost 2.1.4` | `n_estimators ∈ {100,200}`, `max_depth ∈ {3,5}`, `learning_rate ∈ {0.05,0.1}`, `subsample ∈ {0.8,1.0}` | `n_estimators=100, max_depth=5, learning_rate=0.1, subsample=1.0` |
| **RBF-SVM (`svm_rbf`)** | `scikit-learn` | `C ∈ {0.1,1,10,50}`, `gamma ∈ {"scale",0.01,0.1,1.0}`, `probability=True` | `C=10.0, gamma=0.01` |
| **Quantum Kernel SVM (`quantum_svm`)** | `PennyLane 0.42.3` | 4 qubits, `reps=2`, `ring` entanglement, `zz_bandwidth`: tune `(bandwidth, C)` | `bandwidth=0.1, C=50.0` (`class_weight=None`) |

---

### 4.2 Detailed Model Context (For Paper *Methodology* & *Discussion*)

#### 1. Random Forest (`rf`) — *Bagged Decision-Tree Ensemble*
- **Why included:** Standard clinical tabular baseline known for low variance, robustness to skewed feature distributions, and strong out-of-the-box performance on small medical cohorts (`n < 1,000`).
- **How it works:** Trains `B = 300` decorrelated decision trees on bootstrap resamples with random feature subsets at each split, outputting class probabilities as the mean posterior across trees:
  $$\hat{p}_{\text{RF}}(\mathbf{x}) = \frac{1}{B}\sum_{b=1}^{B} \hat{p}_b(y=1 \mid \mathbf{x})$$
- **Observed behavior:** Achieves the **highest primary in-distribution AUROC (`0.9846 ± 0.0083`)** and AUPRC (`0.9962 ± 0.0020`), but suffers the **largest drop on the external OOD cohort (`0.8415` AUROC, `0.2120` specificity)**. Because axis-aligned splits partition feature space using hard thresholds learned on the primary lab's `MCHC` distribution (`median = 31.1 g/dL`), the `+4.6 g/dL` inter-lab shift (`median = 35.7 g/dL`) pushes many healthy external patients across rigid anemic branches.

#### 2. XGBoost (`xgb`) — *Regularized Gradient-Boosted Trees*
- **Why included:** Widely regarded as the strongest classical baseline on structured healthcare/CBC datasets due to second-order gradient optimization and explicit complexity regularization.
- **How it works:** Builds additive regression trees $F_T(\mathbf{x}) = \sum_{t=1}^{T} \eta f_t(\mathbf{x})$ sequentially to minimize regularized binary log-loss:
  $$\mathcal{L}^{(t)} = \sum_{i=1}^{n} \ell\big(y_i, \hat{y}_i^{(t-1)} + f_t(\mathbf{x}_i)\big) + \gamma L + \frac{1}{2}\lambda \sum_{j=1}^{L} w_j^2$$
- **Observed behavior:** Delivers the **best primary calibration (`ECE = 0.0097`, `Brier = 0.0356`)**, highest primary **F1 (`0.9715 ± 0.0088`)**, and highest **selective accuracy (`0.9789`)** at `α = 0.10`. However, like Random Forest, its piecewise-constant decision boundaries degrade under the external `MCHC` covariate shift (`AUROC = 0.8704`, `-11.4` points from CV), confirming a fundamental limitation of tree-based partitioning under laboratory calibration drift.

#### 3. Classical RBF-Kernel SVM (`svm_rbf`) — *Smooth Distance-Based Kernel Baseline*
- **Why included:** Serves as the **exact classical counterpart** to the Quantum Kernel SVM—isolating the effect of the *quantum Hilbert-space feature map* from the *max-margin SVM classifier* and *Platt probability calibration* (`probability=True`).
- **How it works:** Maps standardized features implicitly into an infinite-dimensional RKHS via the radial basis function kernel:
  $$K_{\text{RBF}}(\mathbf{x}_i, \mathbf{x}_j) = \exp\!\left(-\gamma \|\mathbf{x}_i - \mathbf{x}_j\|_2^2\right)$$
  and solves a soft-margin convex optimization problem parameterized by $C$. Smooth, isotropic similarity decay avoids brittle axis-aligned threshold cuts.
- **Observed behavior:** Slightly trails trees on primary nested CV (`AUROC = 0.9791 ± 0.0086`, `F1 = 0.9639 ± 0.0131`), but **dramatically outperforms both tree ensembles on external OOD validation (`AUROC = 0.9430`, `AUPRC = 0.9746`)** — a **`+10.15` AUROC gain over Random Forest** and **`+7.26` over XGBoost**. Its wide selected bandwidth (`gamma = 0.01`, `C = 10.0`) creates smooth, globally coherent decision boundaries that preserve ranking even under shifted `MCHC` values.

#### 4. 4-Qubit Quantum Kernel SVM (`quantum_svm`) — *Hybrid Quantum–Classical Kernel Model*
- **Why included:** Core experimental model testing whether a shallow, NISQ-feasible parameterized quantum feature map (1 qubit per secondary CBC biomarker) can induce competitive, shift-robust decision boundaries when paired with a classical SVM and Split-Conformal safety layer.
- **Circuit architecture (PennyLane `0.42.3`):**
  - **Qubits & topology:** `4` qubits (`MCV → q0`, `MCH → q1`, `MCHC → q2`, `RBC → q3`), `reps = 2` repeated layers, **ring entanglement** `pairs = [(0,1), (1,2), (2,3), (3,0)]` so every feature interacts directly with its cyclic neighbors (capturing pairwise physiological ratios such as `MCV–MCH` and `MCHC–RBC`).
  - **Single-qubit layer:** `Hadamard` followed by `RZ(2·β·x_w)` on each wire `w ∈ {0, 1, 2, 3}`.
  - **Two-qubit entangling layer:** `CNOT(i, j) → RZ(2·β²·x_i·x_j) → CNOT(i, j)` for each pair `(i, j)` in the ring.
  - **Statevector & kernel evaluation:**
    - *Noiseless (`default.qubit`):* Batched $O(N)$ statevector simulation computing exact fidelity $K(\mathbf{x}_i, \mathbf{x}_j) = |\langle \psi(\mathbf{x}_i) | \psi(\mathbf{x}_j) \rangle|^2$, avoiding $O(N^2)$ pairwise circuit evaluations.
    - *Depolarizing noise (`default.mixed`):* Single- and two-qubit depolarizing channels ($p \in \{0.00, 0.01, 0.03, 0.05\}$) producing mixed density matrices $\rho_i$, evaluated via the Hilbert–Schmidt inner product $K(\mathbf{x}_i, \mathbf{x}_j) = \mathrm{Tr}(\rho_i \rho_j)$.
    - *Finite-shot noise:* Binomial projective sampling $\hat{K}_{ij} \sim \mathrm{Binomial}(S, K_{ij})/S$ ($S \in \{64, 256, 1024\}$) with symmetric PSD projection (plus a direct compute–uncompute circuit verifier).
- **Per-fold tuned hyperparameters (`nested CV`):**
  - Fold 0: `bw=0.1, C=1.0` (`AUROC = 0.9884`) · Fold 1: `bw=0.2, C=50.0` (`AUROC = 0.9893`) · Fold 2: `bw=0.1, C=50.0` (`AUROC = 0.9682`) · Fold 3: `bw=0.1, C=5.0` (`AUROC = 0.9766`) · Fold 4: `bw=0.2, C=10.0` (`AUROC = 0.9799`) · **Final refit:** `bw=0.1, C=50.0`.
- **Why bandwidth scaling (`zz_bandwidth`) is critical:** Standard Havlíček `ZZ` encoding ($\phi_{ij} = 2(\pi - x_i)(\pi - x_j)$) pushes rotation angles past $2\pi$, causing **phase aliasing** and kernel concentration (`0.9391` OOF / `0.7103` external AUROC). Scaling rotations by `β ∈ {0.1, 0.2}` keeps embeddings in a well-conditioned, non-wrapping regime—jumping **`+0.0414` OOF AUROC** and **`+0.2318` external AUROC**.
- **Noise trade-off:** Depolarizing noise (`p = 0.01–0.05`) rescales off-diagonal entries smoothly and barely alters ranking (`0.9792–0.9795` AUROC), whereas **finite-shot sampling (`64–1024` shots)** introduces additive variance that erodes small-bandwidth kernel margins (`0.9797 → 0.8565` AUROC at `64` shots).
- **Observed behavior:** Matches classical **RBF-SVM** on external OOD generalization (**`0.9421` vs. `0.9430` AUROC**), beats **Random Forest (`+10.06`)** and **XGBoost (`+7.17`)** under inter-lab shift, and achieves the **highest selective specificity (`0.9369`)** of all four models under Split-Conformal abstention (`α = 0.10`, `7.06%` referral rate).

---

### 4.3 Side-by-Side Inductive Bias & Clinical Role Comparison

| Dimension | Random Forest | XGBoost | RBF-SVM | Quantum Kernel SVM (4q) |
| :--- | :--- | :--- | :--- | :--- |
| **Model Family** | Bagged trees | Boosted trees | Classical kernel SVM | Quantum kernel SVM |
| **Decision Boundary** | Axis-aligned step | Additive step | Smooth isotropic RBF | Smooth entangled `ZZ` cosine/phase |
| **In-Distribution Strength** | Highest AUROC (`0.9846`) | Best F1 (`0.9715`) & ECE (`0.0097`) | Fast, well-behaved margin | Strong F1 (`0.9706`) & lowest Spec. variance |
| **External OOD Shift Robustness** | Low (`0.8415` AUROC) | Moderate (`0.8704` AUROC) | **High (`0.9430` AUROC)** | **High (`0.9421` AUROC)** |
| **Selective Spec. (`α = 0.10`)** | `0.8919` | `0.9052` | `0.9145` | **`0.9369` (Best)** |
| **Key Limitation** | Brittle under `MCHC` shift | Brittle under `MCHC` shift | Lower raw primary specificity (`0.8288`) | Phase wrapping far OOD; sensitive to low shot counts |
| **Inference Cost (CPU)** | Very fast | Very fast | Very fast | Fast analytic (`~0.45s` CV); slow `default.mixed` (`~65s`) |

---

## 5. Split-Conformal Uncertainty Quantification & Calibration

Given calibrated positive-class probability $\hat{p}(x) = P(y=1 \mid x)$:
- **LAC Nonconformity Score:** $s(x, y) = 1 - \hat{p}_y(x)$
- **Finite-Sample Conformal Quantile:** $\hat{q} = \mathrm{Quantile}_{\lceil (n+1)(1-\alpha) \rceil / n}(\{s(x_i, y_i)\}_{i=1}^n)$
- **Prediction Set:** $C_\alpha(x) = \{y \in \{0, 1\} : 1 - \hat{p}_y(x) \le \hat{q}\}$
- **3-Tier Clinical Safety Rule:**
  - $C_\alpha(x) = \{0\}$ → **Low Risk — Non-Anemic** (continue routine screening)
  - $C_\alpha(x) = \{1\}$ → **High Risk — Likely Anemic** (prioritize confirmatory `Hb` test)
  - $C_\alpha(x) \in \{\{0, 1\}, \emptyset\}$ → **ABSTAIN / REFER TO LAB** (defer automated triage; order confirmatory `Hb` lab test)
- Evaluated fold-wise (zero calibration leakage) for marginal `q_hat`, class-conditional Mondrian `(q_hat_0, q_hat_1)`, and sweep `α ∈ {0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30}`.

---

## 6. Complete Experimental Results

### 6.1 Primary Cohort — 5×3 Nested CV (Mean ± Std)
*(Source: `results/metrics/classical_summary.json` & `results/metrics/quantum_metrics.json`)*

| Model | AUROC | AUPRC | Accuracy | F1-Score | Sensitivity | Specificity | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **`0.9846 ± 0.0083`** | **`0.9962 ± 0.0020`** | `0.9404 ± 0.0206` | `0.9634 ± 0.0122` | **`0.9792 ± 0.0048`** | `0.7869 ± 0.0997` | — |
| **XGBoost** | `0.9844 ± 0.0135` | `0.9960 ± 0.0036` | **`0.9543 ± 0.0144`** | **`0.9715 ± 0.0088`** | `0.9740 ± 0.0061` | **`0.8768 ± 0.0792`** | — |
| **RBF-SVM** | `0.9791 ± 0.0086` | `0.9946 ± 0.0027` | `0.9418 ± 0.0217` | `0.9639 ± 0.0131` | `0.9705 ± 0.0099` | `0.8287 ± 0.1063` | — |
| **Quantum Kernel SVM (4q)** | `0.9805 ± 0.0078` | `0.9949 ± 0.0024` | `0.9529 ± 0.0120` | `0.9706 ± 0.0072` | `0.9722 ± 0.0065` | `0.8766 ± 0.0642` | `0.0405 ± 0.0064` |

*(Quantum Kernel SVM pooled OOF confusion matrix: `TP = 560, TN = 128, FP = 18, FN = 16`. Per-fold QK-SVM AUROC: Fold 0 `0.9884`, Fold 1 `0.9893`, Fold 2 `0.9682`, Fold 3 `0.9766`, Fold 4 `0.9799`.)*

### 6.2 Primary Cohort — Pooled OOF + Conformal UQ (`n = 722`, `α = 0.10`, target coverage `90%`)
*(Source: `results/metrics/summary_metrics.csv`)*

| Model | AUROC | AUPRC | F1 | Acc | Sens | Spec | Brier | ECE | MCE | OOF Cov. | Mondrian Pos. Cov. | Refer % | Sel. Acc. | Sel. F1 | Sel. Sens. | Sel. Spec. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | `0.9843` | `0.9961` | `0.9633` | `0.9404` | **`0.9792`** | `0.7877` | `0.0415` | `0.0245` | `0.2063` | `0.9003` | `0.9028` | `7.62%` | `0.9745` | `0.9848` | `0.9910` | `0.8919` |
| **XGBoost** | `0.9842` | `0.9958` | **`0.9714`** | **`0.9543`** | `0.9740` | **`0.8767`** | **`0.0356`** | **`0.0097`** | **`0.0698`** | `0.9003` | `0.9028` | `8.03%` | **`0.9789`** | **`0.9873`** | **`0.9945`** | `0.9052` |
| **RBF-SVM** | `0.9786` | `0.9944` | `0.9638` | `0.9418` | `0.9705` | `0.8288` | `0.0431` | `0.0313` | `0.2064` | `0.9017` | `0.8941` | **`6.65%`** | `0.9659` | `0.9793` | `0.9767` | `0.9145` |
| **Quantum Kernel SVM (4q)** | `0.9802` | `0.9948` | `0.9705` | `0.9529` | `0.9722` | **`0.8767`** | `0.0405` | `0.0276` | `0.3798` | **`0.9030`** | `0.9010` | `7.06%` | `0.9717` | `0.9830` | `0.9786` | **`0.9369`** |

### 6.3 External OOD Validation Cohort (`n = 972`, primary-calibrated `q̂`, `MCHC` shift `31.1 → 35.7 g/dL`)
*(Source: `results/metrics/external_summary_metrics.csv`)*

| Model | AUROC | AUPRC | F1 | Acc | Sens | Spec | Brier | ECE | MCE | Ext. Cov. | Refer % | Sel. Acc. | Sel. F1 | Sel. Sens. | Sel. Spec. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | `0.8415` | `0.8838` | `0.8051` | `0.6986` | **`0.9711`** | `0.2120` | `0.2320` | `0.2388` | **`0.6299`** | `0.6451` | `11.42%` | `0.7282` | `0.8357` | **`0.9867`** | `0.1240` |
| **XGBoost** | `0.8704` | `0.9237` | **`0.8249`** | **`0.7397`** | `0.9567` | **`0.3524`** | `0.2286` | `0.2255` | `0.6942` | `0.6718` | `11.01%` | `0.7549` | **`0.8481`** | `0.9753` | `0.2364` |
| **RBF-SVM** | **`0.9430`** | **`0.9746`** | **`0.8249`** | `0.7366` | `0.9679` | `0.3238` | **`0.2070`** | **`0.2251`** | `0.6686` | **`0.7006`** | **`7.72%`** | **`0.7592`** | `0.8468` | `0.9739` | **`0.2958`** |
| **Quantum Kernel SVM (4q)** | **`0.9421`** | **`0.9744`** | `0.8207` | `0.7284` | `0.9695` | `0.2980` | `0.2122` | `0.2307` | `0.6915` | `0.6924` | `8.13%` | `0.7536` | `0.8444` | `0.9755` | `0.2705` |

*(External QK-SVM confusion matrix: `TP = 604, TN = 104, FP = 245, FN = 19`. All four models show empirical coverage drop from `~90%` to `64.5–70.1%` and ECE rise from `~0.01–0.03` to `0.225–0.239` under inter-lab shift—clearly demonstrating why recalibration/domain adaptation matters before deployment.)*

### 6.4 Split-Conformal Thresholds & Coverage–Referral Trade-Off
*(Source: `results/metrics/conformal_thresholds.json` & `results/metrics/conformal_sweep.csv`)*

| Model | `q̂` (`α = 0.05`) | `q̂` (`α = 0.10`) | Mondrian `q̂₀` (`α = 0.10`) | Mondrian `q̂₁` (`α = 0.10`) |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest** | `0.5583` | `0.3176` | `0.6601` | `0.1522` |
| **XGBoost** | `0.4647` | `0.1861` | `0.6788` | `0.0825` |
| **RBF-SVM** | `0.5371` | `0.3257` | `0.6300` | `0.2115` |
| **Quantum Kernel SVM (4q)** | `0.4875` | `0.3024` | `0.5924` | `0.1768` |

**Representative `α` Sweep (Quantum Kernel SVM, `n = 722`):**
| `α` | Target Cov. | Empirical Cov. | Referral Rate | Selective Acc. | Selective Spec. |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.02` | `98%` | `0.9820` | `10.94%` | `0.9798` | `0.9500` |
| `0.05` | `95%` | `0.9515` | `0.28%` | `0.9528` | `0.8750` |
| `0.10` | `90%` | `0.9030` | `7.06%` | `0.9717` | `0.9369` |
| `0.15` | `85%` | `0.8532` | `13.16%` | `0.9825` | `0.9474` |
| `0.20` | `80%` | `0.7992` | `18.84%` | `0.9846` | `0.9398` |
| `0.30` | `70%` | `0.7036` | `28.95%` | `0.9903` | `0.9531` |

### 6.5 Quantum Encoding Ablation & NISQ Robustness
- **Encoding Ablation:** Un-tuned canonical `ZZ` (`(π − xᵢ)(π − xⱼ)`) wrapped past `2π` → `0.9391` OOF AUROC / `0.7103` external AUROC. Bandwidth-tuned `ZZ` (`bw ∈ {0.1, 0.2}`) lifted this to **`0.9805 ± 0.0078` nested CV AUROC** / **`0.9421` external AUROC** (`+0.0414` OOF, `+0.2318` external!).
- **Finite-Shot & Depolarizing Noise Sweeps** *(Source: `results/metrics/quantum_robustness.csv`)*:

| Sweep | Setting | Runtime (s) | AUROC | AUPRC | F1 | Accuracy | Sensitivity | Specificity | Brier |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Shots** | `analytic` | `0.453` | `0.9797` | `0.9947` | `0.9655` | `0.9446` | `0.9722` | `0.8356` | `0.0418` |
| **Shots** | `1024_shots` | `4.243` | `0.9315` | `0.9817` | `0.9187` | `0.8726` | `0.9028` | `0.7534` | `0.0908` |
| **Shots** | `256_shots` | `1.789` | `0.8926` | `0.9708` | `0.8935` | `0.8366` | `0.8594` | `0.7466` | `0.1263` |
| **Shots** | `64_shots` | `1.412` | `0.8565` | `0.9596` | `0.8722` | `0.8047` | `0.8351` | `0.6849` | `0.1558` |
| **Depolarizing** | `p = 0.00` | `0.453` | `0.9797` | `0.9947` | `0.9655` | `0.9446` | `0.9722` | `0.8356` | `0.0418` |
| **Depolarizing** | `p = 0.01` | `65.179` | `0.9792` | `0.9946` | `0.9664` | `0.9460` | `0.9722` | `0.8425` | `0.0419` |
| **Depolarizing** | `p = 0.03` | `68.052` | `0.9795` | `0.9947` | `0.9655` | `0.9446` | `0.9705` | `0.8425` | `0.0423` |
| **Depolarizing** | `p = 0.05` | `64.761` | `0.9795` | `0.9948` | `0.9672` | `0.9474` | `0.9722` | `0.8493` | `0.0426` |

---

## 7. Publication Figures & LaTeX Artifacts

| Figure / Table | Files | Suggested IEEE Paper Caption |
| :--- | :--- | :--- |
| **Fig. 1** | `results/figures/fig1_roc_curves.{png,pdf}` | *Primary 5-fold out-of-fold ROC curves comparing classical baselines and the 4-qubit Quantum Kernel SVM (`n = 722`, `Hb`/`HCT` excluded).* |
| **Fig. 2** | `results/figures/fig2_reliability_ece.{png,pdf}` | *Reliability diagrams and Expected Calibration Error (ECE) across all four screening models on the primary cohort.* |
| **Fig. 3** | `results/figures/fig3_coverage_referral.{png,pdf}` | *Split-Conformal empirical coverage and lab referral rate trade-off across error tolerances `α ∈ [0.02, 0.30]`.* |
| **Fig. 4** | `results/figures/fig4_nisq_robustness.{png,pdf}` | *NISQ robustness of the 4-qubit Quantum Kernel SVM under finite-shot sampling (`64–1024` shots) and depolarizing noise (`p = 0.00–0.05`).* |
| **Fig. 5** | `results/figures/fig5_external_roc.{png,pdf}` | *External out-of-distribution ROC curves (`n = 972`, `MCHC` shift `31.1 → 35.7 g/dL`), highlighting kernel superiority over tree ensembles.* |
| **Table I (LaTeX)** | `results/metrics/summary_table.tex` | *Primary cohort 5-fold OOF classification, calibration, and conformal metrics (`α = 0.10`).* |
| **Table II (LaTeX)** | `results/metrics/external_summary_table.tex` | *External OOD validation metrics using primary-calibrated conformal thresholds.* |

---

## 8. Interactive Clinical Screening Demo (Streamlit)

`app/streamlit_app.py` provides a 3-tab, defense-ready interface:
1. **Clinical Screening:** Live 3-tier conformal banner (`Low Risk {0}`, `High Risk {1}`, `ABSTAIN / REFER TO LAB`), Plotly risk gauge with conformal zones, biomarker cohort-position chart, 4-model consensus table, healthy reference range captions, and an automatic **OOD warning banner** flagging extreme values susceptible to quantum `RZ/ZZ` phase wrapping.
2. **Benchmarks & IEEE Figures:** Live primary & external tables plus all 5 300-DPI IEEE figures.
3. **Methodology & Leakage Audit:** Live JSON-backed audit summary (`Hb`/`HCT`/`HGB`/`PCV` exclusion, duplicate removal, `MCHC` shift, quantum configuration).

Includes **3 defense presets** (`α = 0.10`, `Quantum Kernel SVM`):
- **Healthy Reference Profile** (`86.0, 29.0, 33.5, 4.95`) → **`6.1%`**, Green `Low Risk {0}` (all 4 models agree)
- **Microcytic Hypochromic** (`71.0, 21.5, 29.4, 3.85`) → **`100.0%`**, Red `High Risk {1}` (all 4 models agree)
- **Borderline / Ambiguous Case** (`84.7, 27.2, 32.1, 4.85`) → **`48.9%`**, Amber `ABSTAIN / REFER TO LAB` (both kernel models abstain while `XGB = 7.0%`, `RF = 11.8%`!)

*(Compatibility note: Runs identically without PennyLane via an exact pure-NumPy `H-RZ-ZZ` statevector fallback verified against saved PennyLane encodings to **`2.716 × 10⁻¹⁶` max abs diff**, and reads `SimpleImputer.statistics_` directly to avoid cross-version `sklearn 1.7.2 → 1.9.1` pickle issues.)*

---

## 9. Repository Structure & Reproducibility

```text
quantum-anemia-screening/
├── README.md                              # Master IEEE paper-ready reference (this file)
├── architecture_workflow_guide.md         # Full technical architecture, math & paper blueprint
├── 2_member_project_plan.md               # Role split, handoffs & roadmap
├── requirements.txt                       # Python dependencies (classical + Streamlit)
├── .gitignore
├── data/
│   ├── raw/                               # Unmodified raw CBC CSVs (primary_cbc_raw.csv, external_cbc_raw.csv)
│   ├── processed/                         # Handoff #1: primary_clean.csv, external_clean.csv, feature_metadata.json
│   └── preprocess.py                      # Deterministic leakage-free preprocessing pipeline
├── src/
│   ├── classical_baselines.py             # 5×3 nested CV for RF, XGBoost, RBF-SVM
│   ├── quantum_kernel.py                  # 4-qubit PennyLane ZZ QK-SVM + shot/noise sweeps
│   └── conformal_uq.py                    # Split-Conformal UQ, ECE, tables & IEEE figures
├── results/
│   ├── models/                            # rf_model.pkl, xgb_model.pkl, svm_rbf_model.pkl, quantum_model.pkl
│   ├── predictions/                       # classical_{oof,external}_probs.csv, quantum_{oof,external}_probs.csv
│   ├── metrics/                           # JSON/CSV summaries, conformal_thresholds.json, .tex tables
│   └── figures/                           # fig1..fig5 (300-DPI PNG + vector PDF)
├── app/
│   └── streamlit_app.py                   # Interactive clinical screening & abstention web demo
└── docs/
    ├── member2_status.md                  # Member 2 completion report & Handoff #3 notes
    └── paper/                             # 6-page IEEE 2-column conference manuscript
```

### Quickstart Commands
```powershell
# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. Reproduce Handoff #1 clean splits (byte-exact deterministic)
python data/preprocess.py

# 3. Reproduce Handoff #2 classical baselines (5×3 nested CV)
python src/classical_baselines.py

# 4. (Requires PennyLane env) Reproduce Handoff #3 quantum kernel & conformal UQ
python src/quantum_kernel.py
python src/conformal_uq.py

# 5. Launch interactive clinical screening demo
streamlit run app/streamlit_app.py
```

---

## 10. IEEE 6-Page Manuscript Blueprint

| Section | Approx. Length | Primary Owner | Exact Key Evidence to Cite |
| :--- | :---: | :---: | :--- |
| **Abstract** | 150–200 words | Both | 4 secondary CBC indices, zero `Hb`/`HCT` leakage, `0.9805` CV / `0.9421` ext. AUROC, `93.7%` sel. spec. |
| **I. Introduction** | 0.75 pg | Member 1 | Target leakage problem in anemia ML; need for uncertainty-aware abstention |
| **II. Related Work** | 0.65 pg | Member 1 | CBC ML screening, QML kernels (`ZZ` feature map, bandwidth scaling), Split-Conformal prediction in healthcare |
| **III. Dataset & Leakage Control** | 0.75 pg | Member 1 | Section 3 table (`1,281 → 722`, `1,000 → 972`, 131 excluded, 428 hidden duplicates, `MCHC` shift) |
| **IV. Methodology** | 1.35 pg | M1 + M2 | Nested CV pipelines, 4-qubit `H-RZ-ZZ` circuit, fidelity vs. Hilbert–Schmidt kernel, LAC/Mondrian conformal UQ |
| **V. Results & Analysis** | 1.75 pg | Both | Tables I–II, Figs. 1–5, bandwidth ablation, NISQ noise/shot table, `OOD` coverage drop analysis |
| **VI. Discussion & Limitations** | 0.50 pg | Both | Honest non-supremacy framing, class imbalance (`79.8%` primary), shift recalibration need, prototype disclaimer |
| **VII. Conclusion & References** | 0.25 pg + refs | Both | Reproducible pipeline, clinical abstention takeaways, future real-hardware & domain-adaptation work |

---

## 11. Team Split & Key Limitations

- **Member 1 (`data-classical-app`):** `data/`, `src/classical_baselines.py`, `app/streamlit_app.py`
- **Member 2 (`kartheek` / `quantum-uq-paper`):** `src/quantum_kernel.py`, `src/conformal_uq.py`, `docs/paper/`
- **Limitations / Threats to Validity (cite directly in *Discussion*):**
  1. **Class imbalance:** Primary cohort is `79.8%` anemic (`576:146`), contributing to lower raw specificity under threshold `0.50` on the external set (`0.21–0.35`).
  2. **Distribution shift & coverage degradation:** Primary-calibrated conformal thresholds drop from `~90%` to `64.5–70.1%` coverage under the `+4.6 g/dL` `MCHC` shift; target-site recalibration or weighted conformal prediction is needed for deployment.
  3. **Quantum simulation vs. hardware:** Noise sweeps use simulated `default.mixed` channels and binomial shot noise rather than physical superconducting/ion-trap QPUs.
  4. **Research prototype:** Not clinically certified; must never replace confirmatory laboratory Hemoglobin measurement.
