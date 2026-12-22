"""Quantum-Kernel SVM pipeline for leakage-free anemia screening.

Implements a 4-6 qubit PennyLane ZZ-feature-map quantum kernel SVM with:
- Fast O(N) statevector Gram matrix evaluation (default.qubit)
- Density-matrix depolarizing noise simulation (default.mixed)
- Finite-shot kernel sampling simulation (exact Binomial projection + optional
  direct PennyLane compute-uncompute circuit verification)
- Strict label-leakage guard rejecting Hb / HCT biomarkers
- Nested cross-validation aligned with Member 1's fixed outer folds
- External validation scoring and Streamlit-ready model bundle export

Expected handoff inputs (Member 1 -> Member 2):
- data/processed/primary_clean.csv   (patient_id, <4-6 features>, label, fold)
- data/processed/external_clean.csv  (patient_id, <same 4-6 features>, label)

Exported outputs (Member 2 -> Member 1 & conformal_uq.py):
- results/predictions/quantum_oof_probs.csv
- results/predictions/quantum_external_probs.csv (when external data is available)
- results/metrics/quantum_robustness.csv         (finite-shot & depolarizing noise sweep)
- results/metrics/quantum_metrics.json           (CV Mean±Std + pooled OOF + external metrics)
- results/models/quantum_model.pkl               (imputer + scaler + kernel config + SVC + refs)
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pennylane as qml
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC


# Columns prohibited as model features to prevent direct anemia label leakage.
LEAKAGE_COLUMN_TOKENS = (
    "hb",
    "hgb",
    "hemoglobin",
    "haemoglobin",
    "hct",
    "hematocrit",
    "haematocrit",
    "pcv",
)
META_COLUMNS = {"patient_id", "sample_id", "target", "label", "fold", "y_true", "id"}


@dataclass
class QuantumKernelConfig:
    """Configuration for the PennyLane ZZ-feature-map quantum kernel."""

    n_qubits: int
    reps: int = 2
    entanglement: str = "ring"  # "linear" or "ring"
    feature_map: str = "zz_bandwidth"  # "zz_bandwidth" or "zz_original"
    bandwidth: float = 0.2  # kernel bandwidth scale for "zz_bandwidth"
    noise_prob: float = 0.0  # single-qubit depolarizing probability in [0, 1]
    shots: Optional[int] = None  # None = analytic kernel; int = finite shots
    angle_low: float = 0.0
    angle_high: float = float(np.pi)
    seed: int = 42


def validate_feature_columns(feature_cols: Sequence[str], strict_qubits: bool = True) -> None:
    """Ensure selected features are leakage-free and fit the 4-6 qubit regime."""
    if not feature_cols:
        raise ValueError("No feature columns provided.")

    bad_cols = []
    for col in feature_cols:
        normalized = col.strip().lower().replace(" ", "_").replace("-", "_")
        tokens = normalized.split("_")
        if normalized in LEAKAGE_COLUMN_TOKENS or any(t in LEAKAGE_COLUMN_TOKENS for t in tokens):
            bad_cols.append(col)
    if bad_cols:
        raise ValueError(
            f"Label leakage detected! Drop hemoglobin/hematocrit columns: {bad_cols}"
        )

    if strict_qubits and not (4 <= len(feature_cols) <= 6):
        raise ValueError(
            f"Expected 4-6 secondary CBC features (qubits), got {len(feature_cols)}: {list(feature_cols)}"
        )


def infer_feature_columns(df: pd.DataFrame, explicit_cols: Optional[Sequence[str]] = None) -> List[str]:
    """Infer or validate the secondary CBC feature columns."""
    if explicit_cols is not None:
        missing = [c for c in explicit_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Requested feature columns missing from dataset: {missing}")
        cols = list(explicit_cols)
    else:
        cols = [c for c in df.columns if c.strip().lower() not in META_COLUMNS]
    validate_feature_columns(cols)
    return cols


def _entanglement_pairs(n_qubits: int, entanglement: str) -> List[Tuple[int, int]]:
    """Build qubit index pairs for ZZ entangling gates."""
    if entanglement not in {"linear", "ring"}:
        raise ValueError(f"Unsupported entanglement '{entanglement}'. Use 'linear' or 'ring'.")
    pairs = [(i, i + 1) for i in range(n_qubits - 1)]
    if entanglement == "ring" and n_qubits > 2:
        pairs.append((n_qubits - 1, 0))
    return pairs


def _apply_zz_feature_map(
    x: Sequence[float],
    n_qubits: int,
    reps: int,
    pairs: Sequence[Tuple[int, int]],
    feature_map: str = "zz_bandwidth",
    bandwidth: float = 0.2,
    noise_prob: float = 0.0,
) -> None:
    """Apply a repeated H-RZ-ZZ feature map with optional depolarizing noise.

    Supports:
    - "zz_bandwidth": bandwidth-scaled RZ(2*bw*x_i) + ZZ(2*(bw*x_i)*(bw*x_j))
      on standardized features (prevents 2*pi phase aliasing & kernel concentration).
    - "zz_original": canonical Havlicek et al. RZ(2*x_i) + ZZ(2*(pi-x_i)*(pi-x_j))
      on MinMax-scaled [0, pi] features (kept for ablation comparisons).
    """
    is_batched = hasattr(x, "ndim") and x.ndim == 2
    for _ in range(reps):
        for w in range(n_qubits):
            xw = x[:, w] if is_batched else x[w]
            theta = 2.0 * bandwidth * xw if feature_map == "zz_bandwidth" else 2.0 * xw
            qml.Hadamard(wires=w)
            qml.RZ(theta, wires=w)
            if noise_prob > 0.0:
                qml.DepolarizingChannel(noise_prob, wires=w)

        for i, j in pairs:
            xi = x[:, i] if is_batched else x[i]
            xj = x[:, j] if is_batched else x[j]
            if feature_map == "zz_bandwidth":
                phi_ij = 2.0 * (bandwidth * xi) * (bandwidth * xj)
            else:
                phi_ij = 2.0 * (np.pi - xi) * (np.pi - xj)
            qml.CNOT(wires=[i, j])
            qml.RZ(phi_ij, wires=j)
            qml.CNOT(wires=[i, j])
            if noise_prob > 0.0:
                qml.DepolarizingChannel(noise_prob, wires=i)
                qml.DepolarizingChannel(noise_prob, wires=j)


class AnglePreprocessor:
    """Fold-safe imputer + scaler mapping tabular CBC features into quantum angles."""

    def __init__(
        self,
        feature_map: str = "zz_bandwidth",
        angle_low: float = 0.0,
        angle_high: float = float(np.pi),
    ):
        self.feature_map = feature_map
        self.angle_low = angle_low
        self.angle_high = angle_high
        self.imputer = SimpleImputer(strategy="median")
        self.std_scaler = StandardScaler()
        self.angle_scaler = (
            MinMaxScaler(feature_range=(angle_low, angle_high), clip=True)
            if feature_map == "zz_original"
            else None
        )

    def fit(self, X: np.ndarray) -> "AnglePreprocessor":
        X_imp = self.imputer.fit_transform(X)
        X_std = self.std_scaler.fit_transform(X_imp)
        if self.angle_scaler is not None:
            self.angle_scaler.fit(X_std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_imp = self.imputer.transform(X)
        X_std = self.std_scaler.transform(X_imp)
        if self.angle_scaler is not None:
            return self.angle_scaler.transform(X_std)
        return X_std

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class QuantumKernelEvaluator:
    """Computes noiseless, noisy (default.mixed), and finite-shot Gram matrices."""

    def __init__(self, config: QuantumKernelConfig):
        self.config = config
        self.pairs = _entanglement_pairs(config.n_qubits, config.entanglement)
        self._pure_dev = qml.device("default.qubit", wires=config.n_qubits)
        self._mixed_dev = (
            qml.device("default.mixed", wires=config.n_qubits)
            if config.noise_prob > 0.0
            else None
        )
        self._state_qnode = qml.QNode(self._state_circuit, self._pure_dev)
        self._density_qnode = (
            qml.QNode(self._density_circuit, self._mixed_dev)
            if self._mixed_dev is not None
            else None
        )

    def _state_circuit(self, x: np.ndarray):
        _apply_zz_feature_map(
            x,
            n_qubits=self.config.n_qubits,
            reps=self.config.reps,
            pairs=self.pairs,
            feature_map=self.config.feature_map,
            bandwidth=self.config.bandwidth,
            noise_prob=0.0,
        )
        return qml.state()

    def _density_circuit(self, x: np.ndarray):
        _apply_zz_feature_map(
            x,
            n_qubits=self.config.n_qubits,
            reps=self.config.reps,
            pairs=self.pairs,
            feature_map=self.config.feature_map,
            bandwidth=self.config.bandwidth,
            noise_prob=self.config.noise_prob,
        )
        return qml.state()

    def encode_features(self, X: np.ndarray) -> np.ndarray:
        """Encode samples into statevectors (batched on default.qubit) or density matrices."""
        X_arr = np.asarray(X, dtype=np.float64)
        if self.config.noise_prob > 0.0:
            mats = [np.asarray(self._density_qnode(x), dtype=np.complex128).ravel() for x in X_arr]
            return np.vstack(mats)
        states = np.asarray(self._state_qnode(X_arr), dtype=np.complex128)
        if states.ndim == 1:
            return states[None, :]
        return states

    def compute_gram(
        self,
        X1: np.ndarray,
        X2: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
        ensure_psd: bool = True,
    ) -> np.ndarray:
        """Compute kernel matrix K(X1, X2) using O(|X1| + |X2|) circuit evaluations."""
        E1 = self.encode_features(X1)
        symmetric = X2 is None
        E2 = E1 if symmetric else self.encode_features(X2)

        if self.config.noise_prob > 0.0:
            # Hilbert-Schmidt overlap Tr(rho_i rho_j) for Hermitian density matrices.
            K = np.real(E1 @ E2.conj().T)
            K = np.clip(K, 0.0, 1.0)
        else:
            # Exact fidelity kernel |<psi_i | psi_j>|^2.
            overlaps = E1 @ E2.conj().T
            K = np.abs(overlaps) ** 2
            K = np.clip(K, 0.0, 1.0)

        if symmetric:
            K = 0.5 * (K + K.T)
            if self.config.noise_prob == 0.0:
                np.fill_diagonal(K, 1.0)

        if self.config.shots is not None:
            K = self._apply_finite_shots(K, symmetric=symmetric, rng=rng)
            if symmetric and ensure_psd:
                K = project_to_psd(K)

        return K

    def _apply_finite_shots(
        self,
        K_exact: np.ndarray,
        symmetric: bool,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Simulate compute-uncompute projective measurement sampling of size S."""
        shots = int(self.config.shots)
        if shots <= 0:
            raise ValueError("shots must be a positive integer.")
        gen = rng if rng is not None else np.random.default_rng(self.config.seed)
        probs = np.clip(K_exact, 0.0, 1.0)

        if symmetric:
            n = probs.shape[0]
            K_noisy = np.eye(n, dtype=np.float64) if self.config.noise_prob == 0.0 else probs.copy()
            iu = np.triu_indices(n, k=1)
            sampled = gen.binomial(shots, probs[iu]) / float(shots)
            K_noisy[iu] = sampled
            K_noisy[(iu[1], iu[0])] = sampled
            if self.config.noise_prob > 0.0:
                diag_idx = np.diag_indices(n)
                K_noisy[diag_idx] = gen.binomial(shots, probs[diag_idx]) / float(shots)
            return K_noisy

        return gen.binomial(shots, probs) / float(shots)

    def pair_kernel_shots_circuit(self, x1: np.ndarray, x2: np.ndarray, shots: int) -> float:
        """Direct PennyLane compute-uncompute circuit for verifying finite-shot overlap."""
        dev = qml.device("default.qubit", wires=self.config.n_qubits, shots=int(shots))

        @qml.qnode(dev)
        def _overlap_circuit(a: np.ndarray, b: np.ndarray):
            _apply_zz_feature_map(
                a,
                self.config.n_qubits,
                self.config.reps,
                self.pairs,
                feature_map=self.config.feature_map,
                bandwidth=self.config.bandwidth,
                noise_prob=0.0,
            )
            qml.adjoint(_apply_zz_feature_map)(
                b,
                self.config.n_qubits,
                self.config.reps,
                self.pairs,
                feature_map=self.config.feature_map,
                bandwidth=self.config.bandwidth,
                noise_prob=0.0,
            )
            return qml.probs(wires=range(self.config.n_qubits))

        probs = _overlap_circuit(x1, x2)
        return float(probs[0])


def project_to_psd(matrix: np.ndarray, min_eig: float = 1e-10) -> np.ndarray:
    """Project a noisy symmetric Gram matrix to the nearest PSD matrix."""
    sym = 0.5 * (matrix + matrix.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals_clipped = np.maximum(eigvals, min_eig)
    psd = (eigvecs * eigvals_clipped) @ eigvecs.T
    return 0.5 * (psd + psd.T)


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """Compute standard screening metrics including sensitivity, specificity, and Brier."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    y_pred = (y_prob >= threshold).astype(int)

    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")

    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(specificity),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def _tune_c_inner_cv(
    K_train: np.ndarray,
    y_train: np.ndarray,
    c_grid: Sequence[float],
    inner_splits: int,
    seed: int,
    class_weight: Optional[str] = "balanced",
) -> float:
    """Select best SVM regularization C using inner stratified CV on a precomputed kernel."""
    if len(c_grid) == 1:
        return float(c_grid[0])

    min_class_count = int(np.min(np.bincount(y_train)))
    n_splits = max(2, min(inner_splits, min_class_count))
    inner_cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    best_c = float(c_grid[0])
    best_score = -np.inf

    for c_val in c_grid:
        fold_aucs: List[float] = []
        for tr_idx, val_idx in inner_cv.split(np.zeros(len(y_train)), y_train):
            K_tr = K_train[np.ix_(tr_idx, tr_idx)]
            K_val = K_train[np.ix_(val_idx, tr_idx)]
            clf = SVC(
                kernel="precomputed",
                C=float(c_val),
                class_weight=class_weight,
                probability=True,
                random_state=seed,
            )
            clf.fit(K_tr, y_train[tr_idx])
            probs = clf.predict_proba(K_val)[:, 1]
            fold_aucs.append(roc_auc_score(y_train[val_idx], probs))

        mean_auc = float(np.mean(fold_aucs))
        if mean_auc > best_score:
            best_score = mean_auc
            best_c = float(c_val)

    return best_c


def run_nested_cv_quantum_svm(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    config: QuantumKernelConfig,
    c_grid: Sequence[float] = (0.1, 1.0, 5.0, 10.0, 50.0),
    bandwidth_grid: Optional[Sequence[float]] = None,
    inner_splits: int = 3,
    class_weight: Optional[str] = None,
    verbose: bool = True,
) -> Tuple[np.ndarray, List[Dict[str, float]]]:
    """Run leak-free nested CV tuning (bandwidth, C) on PennyLane quantum kernels."""
    unique_folds = np.sort(np.unique(folds))
    oof_probs = np.zeros(len(y), dtype=np.float64)
    fold_records: List[Dict[str, float]] = []

    if bandwidth_grid is None or config.feature_map != "zz_bandwidth":
        bw_candidates = [float(config.bandwidth)]
    else:
        bw_candidates = [float(b) for b in bandwidth_grid]

    for fold in unique_folds:
        t0 = time.perf_counter()
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        prep = AnglePreprocessor(config.feature_map, config.angle_low, config.angle_high)
        X_tr_ang = prep.fit_transform(X[tr_idx])
        X_va_ang = prep.transform(X[va_idx])

        rng = np.random.default_rng(config.seed + int(fold))
        best_bw = bw_candidates[0]
        best_c = float(c_grid[0])
        best_inner_auc = -np.inf
        best_K_tr: Optional[np.ndarray] = None
        best_E_tr: Optional[np.ndarray] = None
        best_evaluator: Optional[QuantumKernelEvaluator] = None

        min_class_count = int(np.min(np.bincount(y[tr_idx])))
        n_splits = max(2, min(inner_splits, min_class_count))
        inner_cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.seed + int(fold))
        inner_indices = list(inner_cv.split(np.zeros(len(tr_idx)), y[tr_idx]))

        for bw in bw_candidates:
            fold_cfg = QuantumKernelConfig(
                n_qubits=config.n_qubits,
                reps=config.reps,
                entanglement=config.entanglement,
                feature_map=config.feature_map,
                bandwidth=bw,
                noise_prob=config.noise_prob,
                shots=config.shots,
                angle_low=config.angle_low,
                angle_high=config.angle_high,
                seed=config.seed,
            )
            evaluator = QuantumKernelEvaluator(fold_cfg)
            E_tr = evaluator.encode_features(X_tr_ang)
            if fold_cfg.noise_prob > 0.0:
                K_tr_exact = np.clip(np.real(E_tr @ E_tr.conj().T), 0.0, 1.0)
            else:
                K_tr_exact = np.clip(np.abs(E_tr @ E_tr.conj().T) ** 2, 0.0, 1.0)
            K_tr_exact = 0.5 * (K_tr_exact + K_tr_exact.T)
            if fold_cfg.noise_prob == 0.0:
                np.fill_diagonal(K_tr_exact, 1.0)

            if fold_cfg.shots is not None:
                K_tr = project_to_psd(evaluator._apply_finite_shots(K_tr_exact, True, rng=rng))
            else:
                K_tr = K_tr_exact

            if len(bw_candidates) == 1 and len(c_grid) == 1:
                best_bw, best_c = bw, float(c_grid[0])
                best_K_tr, best_E_tr, best_evaluator = K_tr, E_tr, evaluator
                break

            for c_val in c_grid:
                inner_aucs: List[float] = []
                for itr, iva in inner_indices:
                    clf_in = SVC(
                        kernel="precomputed",
                        C=float(c_val),
                        class_weight=class_weight,
                        probability=True,
                        random_state=config.seed + int(fold),
                    )
                    clf_in.fit(K_tr[np.ix_(itr, itr)], y[tr_idx][itr])
                    probs_in = clf_in.predict_proba(K_tr[np.ix_(iva, itr)])[:, 1]
                    inner_aucs.append(roc_auc_score(y[tr_idx][iva], probs_in))
                mean_auc = float(np.mean(inner_aucs))
                if mean_auc > best_inner_auc:
                    best_inner_auc = mean_auc
                    best_bw = bw
                    best_c = float(c_val)
                    best_K_tr = K_tr
                    best_E_tr = E_tr
                    best_evaluator = evaluator

        assert best_K_tr is not None and best_E_tr is not None and best_evaluator is not None
        E_va = best_evaluator.encode_features(X_va_ang)
        if config.noise_prob > 0.0:
            K_va_exact = np.clip(np.real(E_va @ best_E_tr.conj().T), 0.0, 1.0)
        else:
            K_va_exact = np.clip(np.abs(E_va @ best_E_tr.conj().T) ** 2, 0.0, 1.0)
        K_va = (
            best_evaluator._apply_finite_shots(K_va_exact, False, rng=rng)
            if config.shots is not None
            else K_va_exact
        )

        clf = SVC(
            kernel="precomputed",
            C=best_c,
            class_weight=class_weight,
            probability=True,
            random_state=config.seed + int(fold),
        )
        clf.fit(best_K_tr, y[tr_idx])
        va_prob = clf.predict_proba(K_va)[:, 1]
        oof_probs[va_idx] = va_prob

        metrics = compute_binary_metrics(y[va_idx], va_prob)
        elapsed = time.perf_counter() - t0
        record = {
            "fold": int(fold),
            "best_bandwidth": float(best_bw),
            "best_C": float(best_c),
            "n_train": int(len(tr_idx)),
            "n_val": int(len(va_idx)),
            "runtime_sec": round(elapsed, 3),
            **metrics,
        }
        fold_records.append(record)
        if verbose:
            print(
                f"  Fold {int(fold)}: ROC-AUC={metrics['roc_auc']:.4f} | "
                f"PR-AUC={metrics['pr_auc']:.4f} | F1={metrics['f1']:.4f} | "
                f"Sens={metrics['sensitivity']:.4f} | Spec={metrics['specificity']:.4f} | "
                f"bw={best_bw} C={best_c} | {elapsed:.2f}s",
                flush=True,
            )

    return oof_probs, fold_records


def fit_final_quantum_bundle(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: Sequence[str],
    config: QuantumKernelConfig,
    best_c: float,
    class_weight: Optional[str] = None,
) -> Dict[str, object]:
    """Fit full-training quantum kernel SVM and package a Streamlit-ready bundle."""
    prep = AnglePreprocessor(config.feature_map, config.angle_low, config.angle_high)
    X_ang = prep.fit_transform(X_train)

    evaluator = QuantumKernelEvaluator(config)
    train_encodings = evaluator.encode_features(X_ang)

    if config.noise_prob > 0.0:
        K_train = np.clip(np.real(train_encodings @ train_encodings.conj().T), 0.0, 1.0)
    else:
        K_train = np.clip(np.abs(train_encodings @ train_encodings.conj().T) ** 2, 0.0, 1.0)
    K_train = 0.5 * (K_train + K_train.T)
    if config.noise_prob == 0.0:
        np.fill_diagonal(K_train, 1.0)

    clf = SVC(
        kernel="precomputed",
        C=float(best_c),
        class_weight=class_weight,
        probability=True,
        random_state=config.seed,
    )
    clf.fit(K_train, y_train)

    return {
        "model_name": "quantum_kernel_svm",
        "serialization": "pickle",
        "pennylane_version": qml.__version__,
        "feature_names": list(feature_names),
        "config": asdict(config),
        "best_C": float(best_c),
        "class_weight": class_weight,
        "imputer": prep.imputer,
        "std_scaler": prep.std_scaler,
        "angle_scaler": prep.angle_scaler,
        "train_angles": X_ang,
        "train_encodings": train_encodings,
        "svc": clf,
    }


def predict_proba_from_bundle(bundle: Dict[str, object], X_new: np.ndarray | pd.DataFrame) -> np.ndarray:
    """Predict positive-class probabilities P(y=1) from a saved quantum_model.pkl bundle."""
    feature_names: List[str] = bundle["feature_names"]
    if isinstance(X_new, pd.DataFrame):
        missing = [c for c in feature_names if c not in X_new.columns]
        if missing:
            raise ValueError(f"Missing required features for inference: {missing}")
        X_arr = X_new[feature_names].to_numpy(dtype=np.float64)
    else:
        X_arr = np.asarray(X_new, dtype=np.float64)

    imputer = bundle.get("imputer")
    X_imp = imputer.transform(X_arr) if imputer is not None else X_arr
    X_std = bundle["std_scaler"].transform(X_imp)
    angle_scaler = bundle.get("angle_scaler")
    X_ang = angle_scaler.transform(X_std) if angle_scaler is not None else X_std

    cfg = QuantumKernelConfig(**bundle["config"])
    evaluator = QuantumKernelEvaluator(cfg)
    E_new = evaluator.encode_features(X_ang)
    E_train = bundle["train_encodings"]

    if cfg.noise_prob > 0.0:
        K_new = np.clip(np.real(E_new @ E_train.conj().T), 0.0, 1.0)
    else:
        K_new = np.clip(np.abs(E_new @ E_train.conj().T) ** 2, 0.0, 1.0)

    return bundle["svc"].predict_proba(K_new)[:, 1]


def run_robustness_sweep(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    base_config: QuantumKernelConfig,
    noise_levels: Iterable[float],
    shot_levels: Iterable[Optional[int]],
    fixed_c: float,
    class_weight: Optional[str] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Benchmark quantum kernel performance across depolarizing noise & finite shots."""
    rows: List[Dict[str, object]] = []

    # 1. Finite-shot sweep (noiseless base)
    for shots in shot_levels:
        cfg = QuantumKernelConfig(
            n_qubits=base_config.n_qubits,
            reps=base_config.reps,
            entanglement=base_config.entanglement,
            feature_map=base_config.feature_map,
            bandwidth=base_config.bandwidth,
            noise_prob=0.0,
            shots=shots,
            angle_low=base_config.angle_low,
            angle_high=base_config.angle_high,
            seed=base_config.seed,
        )
        label = "analytic" if shots is None else f"{shots}_shots"
        t0 = time.perf_counter()
        oof, _ = run_nested_cv_quantum_svm(
            X,
            y,
            folds,
            cfg,
            c_grid=(fixed_c,),
            bandwidth_grid=None,
            inner_splits=2,
            class_weight=class_weight,
            verbose=False,
        )
        m = compute_binary_metrics(y, oof)
        dt = time.perf_counter() - t0
        if verbose:
            print(
                f"[Robustness - Shots] {label:10s} | AUC={m['roc_auc']:.4f} | "
                f"F1={m['f1']:.4f} | Brier={m['brier']:.4f} | {dt:.2f}s",
                flush=True,
            )
        rows.append(
            {
                "sweep_type": "shots",
                "noise_prob": 0.0,
                "shots": -1 if shots is None else int(shots),
                "setting": label,
                "runtime_sec": round(dt, 3),
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
                "f1": m["f1"],
                "accuracy": m["accuracy"],
                "sensitivity": m["sensitivity"],
                "specificity": m["specificity"],
                "brier": m["brier"],
            }
        )

    # 2. Depolarizing noise sweep (default.mixed, analytic)
    for p in noise_levels:
        if p == 0.0:
            existing = [r for r in rows if r["noise_prob"] == 0.0 and r["shots"] == -1]
            if existing:
                dup = dict(existing[0])
                dup["sweep_type"] = "depolarizing_noise"
                dup["setting"] = "p=0.00"
                rows.append(dup)
                continue

        cfg = QuantumKernelConfig(
            n_qubits=base_config.n_qubits,
            reps=base_config.reps,
            entanglement=base_config.entanglement,
            feature_map=base_config.feature_map,
            bandwidth=base_config.bandwidth,
            noise_prob=float(p),
            shots=None,
            angle_low=base_config.angle_low,
            angle_high=base_config.angle_high,
            seed=base_config.seed,
        )
        t0 = time.perf_counter()
        oof, _ = run_nested_cv_quantum_svm(
            X,
            y,
            folds,
            cfg,
            c_grid=(fixed_c,),
            bandwidth_grid=None,
            inner_splits=2,
            class_weight=class_weight,
            verbose=False,
        )
        m = compute_binary_metrics(y, oof)
        dt = time.perf_counter() - t0
        if verbose:
            print(
                f"[Robustness - Noise] p={p:.3f} | AUC={m['roc_auc']:.4f} | "
                f"F1={m['f1']:.4f} | Brier={m['brier']:.4f} | {dt:.2f}s",
                flush=True,
            )
        rows.append(
            {
                "sweep_type": "depolarizing_noise",
                "noise_prob": float(p),
                "shots": -1,
                "setting": f"p={p:.3f}",
                "runtime_sec": round(dt, 3),
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
                "f1": m["f1"],
                "accuracy": m["accuracy"],
                "sensitivity": m["sensitivity"],
                "specificity": m["specificity"],
                "brier": m["brier"],
            }
        )

    return pd.DataFrame(rows)


def generate_synthetic_cbc_dataset(
    n_primary: int = 160,
    n_external: int = 80,
    n_folds: int = 5,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Create a realistic secondary-CBC synthetic dataset (no Hb/HCT) for standalone testing."""
    rng = np.random.default_rng(seed)
    features = ["MCV", "MCH", "MCHC", "RDW", "RBC"]

    def _sample(n: int, shift: float = 0.0, prefix: str = "P") -> pd.DataFrame:
        y = rng.binomial(1, 0.45, size=n)
        # Clinically plausible overlapping secondary indices (microcytic/mixed anemia tendencies).
        mcv = np.where(y == 1, rng.normal(76.5 + shift, 8.5, n), rng.normal(88.5 + shift, 6.0, n))
        mch = np.where(y == 1, rng.normal(24.5 + 0.3 * shift, 3.4, n), rng.normal(29.8 + 0.3 * shift, 2.2, n))
        mchc = np.where(y == 1, rng.normal(31.2, 1.8, n), rng.normal(33.4, 1.2, n))
        rdw = np.where(y == 1, rng.normal(15.6, 2.0, n), rng.normal(12.9, 1.0, n))
        rbc = np.where(y == 1, rng.normal(4.15, 0.65, n), rng.normal(4.85, 0.45, n))

        return pd.DataFrame(
            {
                "sample_id": [f"{prefix}_{i:04d}" for i in range(n)],
                "target": y,
                "MCV": np.clip(mcv, 52.0, 115.0),
                "MCH": np.clip(mch, 15.0, 40.0),
                "MCHC": np.clip(mchc, 26.0, 38.0),
                "RDW": np.clip(rdw, 10.5, 25.0),
                "RBC": np.clip(rbc, 2.2, 7.0),
            }
        )

    primary = _sample(n_primary, shift=0.0, prefix="PRI")
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = np.zeros(len(primary), dtype=int)
    for fold_idx, (_, va_idx) in enumerate(skf.split(primary, primary["target"])):
        folds[va_idx] = fold_idx
    primary.insert(2, "fold", folds)

    external = _sample(n_external, shift=1.0, prefix="EXT")
    return primary, external, features


def _get_id_series(df: pd.DataFrame) -> np.ndarray:
    for col in ("patient_id", "sample_id", "id"):
        if col in df.columns:
            return df[col].to_numpy()
    return np.arange(len(df))


def _get_target_column(df: pd.DataFrame) -> str:
    for col in ("label", "target"):
        if col in df.columns:
            return col
    raise ValueError("Dataset must contain a 'label' or 'target' column (0/1).")


def _load_or_assign_folds(df: pd.DataFrame, target_col: str, n_splits: int, seed: int) -> np.ndarray:
    if "fold" in df.columns:
        return df["fold"].to_numpy(dtype=int)
    print(f"[WARN] 'fold' column not found; generating {n_splits}-fold StratifiedKFold.")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.zeros(len(df), dtype=int)
    for fold_idx, (_, va_idx) in enumerate(skf.split(df, df[target_col])):
        folds[va_idx] = fold_idx
    return folds


def _summarize_fold_metrics(fold_records: Sequence[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    keys = ("roc_auc", "pr_auc", "accuracy", "f1", "sensitivity", "specificity", "brier")
    out: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = [float(r[k]) for r in fold_records]
        out[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
    return out


def _parse_float_list(raw: str) -> List[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_shot_list(raw: str) -> List[Optional[int]]:
    items: List[Optional[int]] = []
    for tok in raw.split(","):
        t = tok.strip().lower()
        if not t:
            continue
        if t in {"none", "analytic", "inf"}:
            items.append(None)
        else:
            items.append(int(t))
    return items


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PennyLane Quantum-Kernel SVM for leakage-free anemia screening."
    )
    parser.add_argument("--primary", type=Path, default=Path("data/processed/primary_clean.csv"))
    parser.add_argument("--external", type=Path, default=Path("data/processed/external_clean.csv"))
    parser.add_argument("--metadata", type=Path, default=Path("data/processed/feature_metadata.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--features", type=str, default=None, help="Comma-separated feature names.")
    parser.add_argument("--reps", type=int, default=2, help="ZZ feature map repetitions.")
    parser.add_argument("--entanglement", choices=["linear", "ring"], default="ring")
    parser.add_argument(
        "--feature-map",
        choices=["zz_bandwidth", "zz_original"],
        default="zz_bandwidth",
        help="zz_bandwidth prevents phase aliasing; zz_original is kept for ablation.",
    )
    parser.add_argument(
        "--bandwidth-grid",
        type=str,
        default="0.1,0.2,0.3,0.5",
        help="Comma-separated kernel bandwidth grid tuned inside inner CV.",
    )
    parser.add_argument("--c-grid", type=str, default="0.1,1.0,5.0,10.0,50.0")
    parser.add_argument("--inner-splits", type=int, default=3)
    parser.add_argument(
        "--class-weight",
        choices=["balanced", "none"],
        default="none",
        help="SVM class_weight setting ('none' matches classical baselines, or 'balanced').",
    )
    parser.add_argument("--noise-levels", type=str, default="0.0,0.01,0.03,0.05,0.10")
    parser.add_argument("--shot-levels", type=str, default="none,1024,256,64")
    parser.add_argument("--skip-robustness", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run standalone on synthetic CBC data and save to results/demo/ (no Member 1 files needed).",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    out_dir = Path("results/demo") if (args.demo and args.output_dir == Path("results")) else args.output_dir
    pred_dir = out_dir if args.demo else (out_dir / "predictions")
    metrics_dir = out_dir if args.demo else (out_dir / "metrics")
    models_dir = out_dir if args.demo else (out_dir / "models")
    for d in (out_dir, pred_dir, metrics_dir, models_dir):
        d.mkdir(parents=True, exist_ok=True)

    class_weight = None if args.class_weight == "none" else args.class_weight

    if args.demo:
        print("[MODE] Standalone synthetic CBC demo (writes to results/demo/)")
        primary_df, external_df, feature_cols = generate_synthetic_cbc_dataset(seed=args.seed)
        data_source = "synthetic_demo"
    else:
        if not args.primary.exists():
            raise FileNotFoundError(
                f"Primary dataset not found at {args.primary}. "
                "Wait for Member 1's handoff or run with --demo to test standalone."
            )
        primary_df = pd.read_csv(args.primary)
        external_df = pd.read_csv(args.external) if args.external.exists() else None
        if args.features:
            explicit = [c.strip() for c in args.features.split(",") if c.strip()]
        elif args.metadata.exists():
            meta = json.loads(args.metadata.read_text(encoding="utf-8"))
            explicit = meta.get("feature_order")
        else:
            explicit = None
        feature_cols = infer_feature_columns(primary_df, explicit_cols=explicit)
        data_source = str(args.primary)

    validate_feature_columns(feature_cols)
    target_col = _get_target_column(primary_df)
    patient_ids = _get_id_series(primary_df)
    X = primary_df[feature_cols].to_numpy(dtype=np.float64)
    y = primary_df[target_col].to_numpy(dtype=int)
    folds = _load_or_assign_folds(primary_df, target_col=target_col, n_splits=5, seed=args.seed)
    c_grid = _parse_float_list(args.c_grid)
    bw_grid = _parse_float_list(args.bandwidth_grid) if args.feature_map == "zz_bandwidth" else None

    cfg = QuantumKernelConfig(
        n_qubits=len(feature_cols),
        reps=args.reps,
        entanglement=args.entanglement,
        feature_map=args.feature_map,
        bandwidth=bw_grid[0] if bw_grid else 1.0,
        noise_prob=0.0,
        shots=None,
        seed=args.seed,
    )

    n_nan = int(np.isnan(X).sum())
    print(
        f"[Quantum SVM] PennyLane {qml.__version__} | n={len(y)} | "
        f"qubits={cfg.n_qubits} ({feature_cols}) | map={cfg.feature_map} | reps={cfg.reps} | "
        f"ent={cfg.entanglement} | class_weight={class_weight} | NaNs_to_impute_in_fold={n_nan}",
        flush=True,
    )
    oof_probs, fold_records = run_nested_cv_quantum_svm(
        X,
        y,
        folds,
        cfg,
        c_grid=c_grid,
        bandwidth_grid=bw_grid,
        inner_splits=args.inner_splits,
        class_weight=class_weight,
        verbose=True,
    )
    overall_cv = compute_binary_metrics(y, oof_probs)
    nested_mean_std = _summarize_fold_metrics(fold_records)
    print(
        f"[Nested CV Mean±Std] AUROC={nested_mean_std['roc_auc']['mean']:.4f}±{nested_mean_std['roc_auc']['std']:.4f} | "
        f"AUPRC={nested_mean_std['pr_auc']['mean']:.4f}±{nested_mean_std['pr_auc']['std']:.4f} | "
        f"F1={nested_mean_std['f1']['mean']:.4f}±{nested_mean_std['f1']['std']:.4f}"
    )
    print(
        f"[OOF Pooled] ROC-AUC={overall_cv['roc_auc']:.4f} | "
        f"PR-AUC={overall_cv['pr_auc']:.4f} | F1={overall_cv['f1']:.4f} | "
        f"Sens={overall_cv['sensitivity']:.4f} | Spec={overall_cv['specificity']:.4f} | "
        f"Brier={overall_cv['brier']:.4f}"
    )

    # Save OOF predictions aligned with Member 1's canonical schema.
    oof_df = pd.DataFrame(
        {
            "patient_id": patient_ids,
            "fold": folds,
            "y_true": y,
            "prob_quantum_svm": oof_probs,
        }
    )
    oof_path = pred_dir / "quantum_oof_probs.csv"
    oof_df.to_csv(oof_path, index=False)

    # Select mode of outer best (bandwidth, C) for final full-training model bundle.
    best_bw_values = [r["best_bandwidth"] for r in fold_records]
    best_c_values = [r["best_C"] for r in fold_records]
    final_bw = float(pd.Series(best_bw_values).mode().iloc[0])
    final_c = float(pd.Series(best_c_values).mode().iloc[0])
    final_cfg = QuantumKernelConfig(
        n_qubits=cfg.n_qubits,
        reps=cfg.reps,
        entanglement=cfg.entanglement,
        feature_map=cfg.feature_map,
        bandwidth=final_bw,
        noise_prob=0.0,
        shots=None,
        angle_low=cfg.angle_low,
        angle_high=cfg.angle_high,
        seed=cfg.seed,
    )
    print(f"[Final Refit] feature_map={final_cfg.feature_map} | bandwidth={final_bw} | C={final_c}", flush=True)
    bundle = fit_final_quantum_bundle(
        X, y, feature_cols, final_cfg, best_c=final_c, class_weight=class_weight
    )
    model_path = models_dir / "quantum_model.pkl"
    with open(model_path, "wb") as fh:
        pickle.dump(bundle, fh)

    # External validation scoring if external_clean.csv is present.
    external_metrics = None
    ext_path = None
    if external_df is not None:
        validate_feature_columns(feature_cols)
        ext_target_col = _get_target_column(external_df)
        ext_missing = [c for c in feature_cols if c not in external_df.columns]
        if ext_missing:
            raise ValueError(f"External dataset missing feature columns: {ext_missing}")
        ext_ids = _get_id_series(external_df)
        ext_probs = predict_proba_from_bundle(bundle, external_df)
        ext_out = pd.DataFrame(
            {
                "patient_id": ext_ids,
                "y_true": external_df[ext_target_col].to_numpy(dtype=int),
                "prob_quantum_svm": ext_probs,
            }
        )
        ext_path = pred_dir / "quantum_external_probs.csv"
        ext_out.to_csv(ext_path, index=False)
        external_metrics = compute_binary_metrics(ext_out["y_true"].to_numpy(), ext_probs)
        print(
            f"[External] ROC-AUC={external_metrics['roc_auc']:.4f} | "
            f"PR-AUC={external_metrics['pr_auc']:.4f} | F1={external_metrics['f1']:.4f} | "
            f"Sens={external_metrics['sensitivity']:.4f} | Spec={external_metrics['specificity']:.4f} | "
            f"Brier={external_metrics['brier']:.4f}"
        )

    # Robustness sweep (finite-shot sampling + default.mixed depolarizing noise).
    robustness_path = None
    if not args.skip_robustness:
        noise_levels = _parse_float_list(args.noise_levels)
        shot_levels = _parse_shot_list(args.shot_levels)
        rob_df = run_robustness_sweep(
            X,
            y,
            folds,
            final_cfg,
            noise_levels=noise_levels,
            shot_levels=shot_levels,
            fixed_c=final_c,
            class_weight=class_weight,
        )
        robustness_path = metrics_dir / "quantum_robustness.csv"
        rob_df.to_csv(robustness_path, index=False)

    # Summary JSON metadata (aligned side-by-side with classical_summary.json).
    metrics_payload = {
        "data_source": data_source,
        "is_synthetic_demo": bool(args.demo),
        "pennylane_version": qml.__version__,
        "feature_order": feature_cols,
        "n_primary": int(len(y)),
        "n_external": int(len(external_df)) if external_df is not None else 0,
        "config": asdict(final_cfg),
        "class_weight": class_weight,
        "final_bandwidth": final_bw,
        "final_C": final_c,
        "nested_cv_mean_std": nested_mean_std,
        "oof_metrics": overall_cv,
        "fold_metrics": fold_records,
        "external_metrics": external_metrics,
        "artifacts": {
            "oof_probs": str(oof_path),
            "external_probs": str(ext_path) if ext_path else None,
            "model_bundle": str(model_path),
            "robustness_csv": str(robustness_path) if robustness_path else None,
        },
    }
    metrics_path = metrics_dir / "quantum_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"[Saved] model={model_path} | oof={oof_path} | metrics={metrics_path}")


if __name__ == "__main__":
    main()
