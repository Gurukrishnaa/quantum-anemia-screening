# Complete System Architecture, Technical Specifications & IEEE Paper Blueprint

**Project:** *Uncertainty-Aware Quantum Kernel Learning for Robust Anemia Screening from Hematological Biomarkers*  
**Repository:** `quantum-anemia-screening`  
**Target Venue:** 6-page IEEE 2-column Conference Paper (ComNet / INDICON / CONECCT / Springer LNNS/CCIS), `<15%` plagiarism  
**Status:** Complete & Verified (**39/39 automated audit checks passed**)

---

## 1. High-Level End-to-End Architecture

```mermaid
flowchart LR
    subgraph DATA["1. Data & Leakage-Control Layer [M1]"]
        RAW1["Primary Raw<br/>diagnosed_cbc_data_v4.csv<br/>n=1,281 × 15"]
        RAW2["External Raw<br/>anemia-DSS dataset.csv<br/>n=1,000 × 9"]
        PREP["data/preprocess.py<br/>• Drop HGB, HCT, Hb, PCV<br/>• Exclude non-anemia (n=131)<br/>• Deduplicate features+label<br/>• Mask outliers → NaN<br/>• StratifiedKFold(5, seed=42)"]
        OUT1["primary_clean.csv<br/>n=722 · 4 feats · fold 0..4"]
        OUT2["external_clean.csv<br/>n=972 · 4 feats"]
        META["feature_metadata.json"]
        RAW1 --> PREP
        RAW2 --> PREP
        PREP --> OUT1
        PREP --> OUT2
        PREP --> META
    end

    subgraph MODEL["2. Leak-Free Nested CV Modeling Layer"]
        CL["src/classical_baselines.py [M1]<br/>5×3 Nested CV · roc_auc<br/>Imputer → Scaler → Model<br/>• Random Forest (rf)<br/>• XGBoost (xgb)<br/>• RBF-SVM (svm_rbf)"]
        QM["src/quantum_kernel.py [M2]<br/>5×3 Nested CV · Exact Folds<br/>Imputer → Scaler → H-RZ-ZZ (4q)<br/>• Analytic (default.qubit)<br/>• Finite Shots (64..1024)<br/>• Depolarizing (default.mixed)"]
        OUT1 --> CL
        OUT2 --> CL
        OUT1 --> QM
        OUT2 --> QM
    end

    subgraph UQ["3. Conformal UQ & Evaluation Layer [M2]"]
        CONF["src/conformal_uq.py<br/>• Split-Conformal LAC (1 - P)<br/>• Marginal & Mondrian q̂<br/>• ECE / MCE / Brier / ROC / PR<br/>• α sweep: 0.02 .. 0.30<br/>• 300-DPI IEEE Plots & LaTeX"]
        CL -->|"Handoff #2<br/>classical_*_probs.csv"| CONF
        QM -->|"quantum_*_probs.csv<br/>quantum_robustness.csv"| CONF
    end

    subgraph APP["4. Clinical Decision-Support Layer [M1]"]
        ST["app/streamlit_app.py<br/>• Sidebar CBC Sliders + Presets<br/>• 3-Tier Conformal Safety Badge<br/>• OOD Phase-Wrap Warning<br/>• Exact NumPy ZZ Fallback<br/>• IEEE Figures & Audit Tabs"]
        CONF -->|"Handoff #3<br/>conformal_thresholds.json<br/>fig1..fig5.png"| ST
        QM -->|"quantum_model.pkl"| ST
        CL -->|"rf/xgb/svm_rbf_model.pkl"| ST
        META --> ST
    end
```

---

## 2. Zero-Leakage Nested Cross-Validation Protocol

```mermaid
flowchart TD
    D["primary_clean.csv (n=722, fixed fold 0..4)"]
    O["Outer Loop (k = 0..4)<br/>Train: 4 folds (~578 rows) · Val: 1 fold (~144 rows)"]
    I["Inner Loop (3-Fold StratifiedKFold)<br/>GridSearchCV optimizing roc_auc"]
    P["Pipeline Fit Strictly on Inner Train:<br/>1. SimpleImputer(strategy='median')<br/>2. StandardScaler()<br/>3. Model (RF / XGB / RBF-SVM / QK-SVM)"]
    V["Predict Unseen Outer Validation Fold<br/>→ Collect Out-of-Fold Probability P(y=1|x)"]
    C["Fold-Safe Split-Conformal Evaluation<br/>Calibrate q̂ on 4 folds → Score held-out fold"]
    E["Refit Best Pipeline on 100% Primary<br/>→ Evaluate Once on external_clean.csv (n=972)"]

    D --> O --> I --> P --> V --> C
    V --> E
```

### Leakage Guarantees Verified by Automated Audit (`39/39 PASS`)
1. **Target Leakage:** Hard assertions block `hb`, `hgb`, `hemoglobin`, `haemoglobin`, `hct`, `hematocrit`, `haematocrit`, `pcv`, `packedcellvolume` in both `data/preprocess.py` and `src/classical_baselines.py` / `src/quantum_kernel.py`.
2. **Label Contamination:** Excluded `131` non-anemia hematological disorders (`Thrombocytopenia`: 73, `Leukemia`: 47, `Leukemia with thrombocytopenia`: 11) so `label = 0` represents strictly healthy controls.
3. **Train–Validation Memorization:** Removed **`428`** duplicate `(MCV, MCH, MCHC, RBC, label)` rows in primary (only 49 were raw full-row duplicates!) and `28` in external *before* CV splitting.
4. **Pre-CV Preprocessing Leakage:** Corrupt values (`MCV = -79.3 / 990`, `MCH = 3117`, `MCHC = 11.5 / 92.8`, `RBC = 1.36 / 90.8`) were masked to `NaN` (`24` primary `NaN`s, `2` external `NaN`s) and imputed strictly inside each training fold.
5. **Reproducibility:** `random_state = 42` fixed across splitting, tuning, and training; re-running `data/preprocess.py` yields **byte-exact identical** CSV/JSON outputs.

---

## 3. Mathematical Formulations (Copy-Ready for Paper *Methodology*)

### 3.1 4-Qubit Bandwidth-Scaled `ZZ` Quantum Feature Map
Standardized secondary CBC features $\mathbf{x} = [x_1, x_2, x_3, x_4]^\top \in \mathbb{R}^4$ (`MCV`, `MCH`, `MCHC`, `RBC`) are mapped into a 4-qubit Hilbert space via `reps = 2` layers with ring entanglement $E = \{(0,1), (1,2), (2,3), (3,0)\}$ and learnable bandwidth $\beta \in \{0.1, 0.2\}$:

$$U_\Phi(\mathbf{x}) = \prod_{r=1}^{\text{reps}} \left[ \left(\prod_{(i,j)\in E} \mathrm{CNOT}_{ij}\, R_Z\!\big(2\beta^2 x_i x_j\big)_j\, \mathrm{CNOT}_{ij}\right) \left(\bigotimes_{w=1}^{4} R_Z(2\beta x_w)\, H_w\right) \right]$$

- **Why bandwidth scaling matters:** Canonical Havlíček `ZZ` encoding ($\phi_{ij} = 2(\pi - x_i)(\pi - x_j)$) wraps past $2\pi$ (phase aliasing), collapsing performance to `0.9391` OOF / `0.7103` external AUROC. Tuning $\beta$ eliminates wrapping and lifts performance to **`0.9805 ± 0.0078` CV AUROC** and **`0.9421` external AUROC**.

### 3.2 Quantum Kernel Evaluation & NISQ Noise Models
- **Analytic Fidelity Kernel (`default.qubit`):** $K(\mathbf{x}_i, \mathbf{x}_j) = |\langle \psi(\mathbf{x}_i) | \psi(\mathbf{x}_j) \rangle|^2$ computed via $O(N)$ batched statevector evaluation.
- **Depolarizing Noise Kernel (`default.mixed`):** Single- and two-qubit depolarizing channels ($p \in \{0.00, 0.01, 0.03, 0.05\}$) yield density matrices $\rho_i$, evaluated via Hilbert–Schmidt inner product $K_{\text{noisy}}(\mathbf{x}_i, \mathbf{x}_j) = \mathrm{Tr}(\rho_i \rho_j)$.
- **Finite-Shot Sampling:** Compute–uncompute projective measurement noise simulated as $\hat{K}_{ij} \sim \mathrm{Binomial}(S, K_{ij}) / S$ ($S \in \{64, 256, 1024\}$) followed by PSD projection on symmetric Gram matrices.

### 3.3 Split-Conformal Prediction (LAC + Mondrian)
Using nonconformity score $s(\mathbf{x}, y) = 1 - \hat{p}_y(\mathbf{x})$ on calibration set $\mathcal{D}_{\text{cal}}$ of size $n$:

$$\hat{q} = \mathrm{Quantile}_{\frac{\lceil (n+1)(1-\alpha) \rceil}{n}}\!\left(\{s(\mathbf{x}_i, y_i)\}_{i \in \mathcal{D}_{\text{cal}}}\right), \qquad C_\alpha(\mathbf{x}) = \{y \in \{0, 1\} : 1 - \hat{p}_y(\mathbf{x}) \le \hat{q}\}$$

- **Marginal guarantee:** $\mathbb{P}(Y \in C_\alpha(X)) \ge 1 - \alpha$ under exchangeability.
- **Mondrian class-conditional variant:** Computes separate quantiles $(\hat{q}_0, \hat{q}_1)$ per true class to stabilize minority-class (`non-anemic`, `20.2%`) coverage.
- **Clinical triage rule:** `{0}` → *Low Risk — Non-Anemic*; `{1}` → *High Risk — Likely Anemic*; `{0, 1}` or `∅` → ***ABSTAIN / REFER TO LAB*** (confirmatory Hemoglobin assay).

### 3.4 Probability Calibration Metric (ECE)
$$\mathrm{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N} \left| \mathrm{acc}(B_m) - \mathrm{conf}(B_m) \right|$$

---

## 4. Complete Component Ownership & Handoff Contracts

| Handoff | Producer → Consumer | Artifact Path | Exact Verified Schema / Contents |
| :--- | :--- | :--- | :--- |
| **#1 Clean Splits** | M1 → M2 | `data/processed/primary_clean.csv` | `patient_id, MCV, MCH, MCHC, RBC, label, fold` (`722` rows, `24` masked `NaN`s) |
| **#1 External Split** | M1 → M2 | `data/processed/external_clean.csv` | `patient_id, MCV, MCH, MCHC, RBC, label` (`972` rows, `2` masked `NaN`s) |
| **#1 Metadata** | M1 → M2 + UI | `data/processed/feature_metadata.json` | Feature order, units, physiological bounds, cohort stats, leakage audit |
| **#2 Classical OOF** | M1 → M2 | `results/predictions/classical_oof_probs.csv` | `patient_id, fold, y_true, prob_rf, prob_xgb, prob_svm_rbf` (`722` rows) |
| **#2 Classical Ext.** | M1 → M2 | `results/predictions/classical_external_probs.csv` | `patient_id, y_true, prob_rf, prob_xgb, prob_svm_rbf` (`972` rows) |
| **#2 Classical Models** | M1 → UI | `results/models/{rf,xgb,svm_rbf}_model.pkl` | Refitted `Pipeline(SimpleImputer → StandardScaler → Model)` |
| **#2 Classical Summary** | M1 → Paper | `results/metrics/classical_summary.json` | Nested CV Mean ± Std, per-fold & external metrics, best params |
| **#3 Quantum Model** | M2 → UI | `results/models/quantum_model.pkl` | Bundle with `feature_names, config, imputer, std_scaler, train_encodings, svc` |
| **#3 Quantum Probs** | M2 → UQ / Paper | `results/predictions/quantum_{oof,external}_probs.csv` | `patient_id, [fold,] y_true, prob_quantum_svm` |
| **#3 Conformal Thresholds** | M2 → UI | `results/metrics/conformal_thresholds.json` | `alpha_0.05`, `alpha_0.10`, Mondrian `(q_hat_0, q_hat_1)`, full metrics |
| **#3 Robustness & Tables** | M2 → Paper | `results/metrics/{quantum_robustness,summary_metrics,external_summary_metrics,conformal_sweep}.csv`, `*.tex` | Shot/noise sweeps, full benchmark tables, LaTeX-ready exports |
| **#3 IEEE Figures** | M2 → UI + Paper | `results/figures/fig{1..5}_*.{png,pdf}` | 300-DPI PNG (Streamlit) + vector PDF (LaTeX) |

---

## 5. Master Results Summary (Single Source of Truth)

### 5.1 Primary Cohort (`n = 722`, 5×3 Nested CV Mean ± Std & Pooled OOF Conformal `α = 0.10`)
| Model | Nested CV AUROC | Nested CV AUPRC | Nested CV F1 | OOF Brier | OOF ECE | OOF Cov. | Refer % | Sel. Acc. | Sel. Spec. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **`0.9846 ± 0.0083`** | **`0.9962 ± 0.0020`** | `0.9634 ± 0.0122` | `0.0415` | `0.0245` | `0.9003` | `7.62%` | `0.9745` | `0.8919` |
| **XGBoost** | `0.9844 ± 0.0135` | `0.9960 ± 0.0036` | **`0.9715 ± 0.0088`** | **`0.0356`** | **`0.0097`** | `0.9003` | `8.03%` | **`0.9789`** | `0.9052` |
| **RBF-SVM** | `0.9791 ± 0.0086` | `0.9946 ± 0.0027` | `0.9639 ± 0.0131` | `0.0431` | `0.0313` | `0.9017` | **`6.65%`** | `0.9659` | `0.9145` |
| **Quantum Kernel SVM (4q)** | `0.9805 ± 0.0078` | `0.9949 ± 0.0024` | `0.9706 ± 0.0072` | `0.0405` | `0.0276` | **`0.9030`** | `7.06%` | `0.9717` | **`0.9369`** |

### 5.2 External OOD Validation (`n = 972`, `MCHC` shift `31.1 → 35.7 g/dL`)
| Model | Ext. AUROC | Ext. AUPRC | Ext. F1 | Ext. Sens. | Ext. Spec. | Ext. Brier | Ext. ECE | Ext. Cov. | Refer % | Sel. Acc. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | `0.8415` | `0.8838` | `0.8051` | **`0.9711`** | `0.2120` | `0.2320` | `0.2388` | `0.6451` | `11.42%` | `0.7282` |
| **XGBoost** | `0.8704` | `0.9237` | **`0.8249`** | `0.9567` | **`0.3524`** | `0.2286` | `0.2255` | `0.6718` | `11.01%` | `0.7549` |
| **RBF-SVM** | **`0.9430`** | **`0.9746`** | **`0.8249`** | `0.9679` | `0.3238` | **`0.2070`** | **`0.2251`** | **`0.7006`** | **`7.72%`** | **`0.7592`** |
| **Quantum Kernel SVM (4q)** | **`0.9421`** | **`0.9744`** | `0.8207` | `0.9695` | `0.2980` | `0.2122` | `0.2307` | `0.6924` | `8.13%` | `0.7536` |

### 5.3 NISQ Robustness & Encoding Ablation Summary
- **Encoding ablation:** Canonical `ZZ` (`0.9391` OOF / `0.7103` ext.) → Bandwidth-tuned `ZZ` (`0.9805` CV / `0.9421` ext.).
- **Finite-shot sensitivity:** `analytic` (`0.9797`) → `1024` shots (`0.9315`) → `256` shots (`0.8926`) → `64` shots (`0.8565`).
- **Depolarizing noise stability (`default.mixed`):** `p=0.00` (`0.9797`), `p=0.01` (`0.9792`), `p=0.03` (`0.9795`), `p=0.05` (`0.9795`).

---

## 6. Streamlit Clinical Demo Architecture (`app/streamlit_app.py`)

- **3-Tab Design:** *Clinical Screening* (live 3-tier banner, risk gauge, biomarker position chart, 4-model consensus table), *Benchmarks & IEEE Figures* (live CSV tables + `fig1`–`fig5`), and *Methodology & Leakage Audit* (live JSON audit).
- **PennyLane-Free Fallback:** Exact pure-NumPy implementation of `H-RZ-ZZ` matches saved PennyLane `train_encodings` to **`2.716 × 10⁻¹⁶` max abs diff**.
- **Cross-Version `sklearn` Resilience:** Reads `SimpleImputer.statistics_`, `StandardScaler.mean_/scale_`, and `MinMaxScaler.scale_/min_` directly in NumPy to eliminate `sklearn 1.7.2 → 1.9.1` pickle incompatibilities.
- **Clinical Safeguards:** Healthy adult reference range captions beneath every slider (`MCV 80–100 fL`, `MCH 27–33 pg`, `MCHC 32–36 g/dL`, `RBC 4.2–5.9 ×10⁶/µL`), automatic OOD phase-wrapping warning banner, and academic research disclaimer.
- **Warning-Free API:** Uses Streamlit's `width="stretch"` API throughout (zero deprecation warnings).

---

## 7. Reviewer Red-Flag Audit Checklist (Final Status)

- [x] **No `Hb`, `HGB`, `HCT`, or `PCV` anywhere in $X$** (verified across CSVs, metadata, and all 4 saved models).
- [x] **Zero pre-CV imputation or scaling** (`24` primary & `2` external masked `NaN`s preserved; pipelines fit strictly inside folds).
- [x] **Zero duplicate leakage** (`428` primary & `28` external duplicates removed before splitting).
- [x] **Exact same feature set, `patient_id`, `label`, and CV folds** shared between classical and quantum evaluations.
- [x] **Fixed `random_state = 42`** everywhere (`preprocess.py`, `classical_baselines.py`, `quantum_kernel.py`).
- [x] **Byte-exact deterministic reproducibility** verified by re-running `preprocess.py` into a clean temp directory.
- [x] **Balanced scientific claims** — frames results around leakage rigor, kernel OOD robustness, conformal selective specificity, and honest NISQ limits (no overclaimed "quantum supremacy").
