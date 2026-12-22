"""Split-Conformal Uncertainty Quantification, ECE calibration & IEEE plotting.

Unifies classical (RF, XGBoost, RBF-SVM) and quantum (PennyLane QK-SVM)
out-of-fold probabilities under a single clinical safety & evaluation framework:
- Finite-sample valid Split-Conformal Prediction (marginal + Mondrian class-conditional)
- Clinical "Abstain / Refer to Lab" decision rule for ambiguous/empty prediction sets
- Fold-safe OOF conformal evaluation (zero calibration leakage)
- External validation coverage & referral shift analysis
- Expected Calibration Error (ECE), MCE, Brier score, ROC-AUC, PR-AUC, F1, Sens/Spec
- Publication-grade 300 DPI PNG + PDF IEEE figures and LaTeX summary table

Expected handoff inputs (read-only):
- results/predictions/quantum_oof_probs.csv        (patient_id, fold, y_true, prob_quantum_svm)
- results/predictions/classical_oof_probs.csv      (patient_id, fold, y_true, prob_rf, prob_xgb, prob_svm_rbf)
- results/predictions/quantum_external_probs.csv   (optional external validation)
- results/predictions/classical_external_probs.csv (optional external validation)
- results/metrics/quantum_robustness.csv           (optional finite-shot & depolarizing noise sweep)

Exported outputs:
- results/metrics/conformal_thresholds.json        (handoff to Member 1's app/streamlit_app.py)
- results/metrics/summary_metrics.csv
- results/metrics/summary_table.tex
- results/metrics/conformal_sweep.csv
- results/figures/fig1_roc_curves.{png,pdf}
- results/figures/fig2_reliability_ece.{png,pdf}
- results/figures/fig3_coverage_referral.{png,pdf}
- results/figures/fig4_nisq_robustness.{png,pdf}
- results/figures/fig5_external_roc.{png,pdf}      (when external validation files exist)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


# Human-readable labels and colorblind-safe Okabe-Ito palette for IEEE figures.
MODEL_LABELS: Dict[str, str] = {
    "prob_quantum_svm": "Quantum Kernel SVM",
    "prob_rf": "Random Forest",
    "prob_xgb": "XGBoost",
    "prob_svm_rbf": "RBF-SVM",
    # Legacy aliases for backwards compatibility with earlier demo files
    "quantum_svm_prob": "Quantum Kernel SVM",
    "rf_prob": "Random Forest",
    "xgb_prob": "XGBoost",
    "rbf_svm_prob": "RBF-SVM",
}
MODEL_COLORS: Dict[str, str] = {
    "prob_quantum_svm": "#0072B2",  # blue
    "prob_rf": "#009E73",  # bluish green
    "prob_xgb": "#D55E00",  # vermillion
    "prob_svm_rbf": "#CC79A7",  # reddish purple
    "quantum_svm_prob": "#0072B2",
    "rf_prob": "#009E73",
    "xgb_prob": "#D55E00",
    "rbf_svm_prob": "#CC79A7",
}
MODEL_STYLES: Dict[str, str] = {
    "prob_quantum_svm": "-",
    "prob_rf": "--",
    "prob_xgb": "-.",
    "prob_svm_rbf": ":",
    "quantum_svm_prob": "-",
    "rf_prob": "--",
    "xgb_prob": "-.",
    "rbf_svm_prob": ":",
}
DEFAULT_ALPHAS: Tuple[float, ...] = (0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)


def _is_prob_col(col: str) -> bool:
    return col.startswith("prob_") or col.endswith("_prob")


def _model_key(col: str) -> str:
    if col.startswith("prob_"):
        return col[len("prob_") :]
    if col.endswith("_prob"):
        return col[: -len("_prob")]
    return col


def _configure_ieee_style() -> None:
    """Apply clean, compact publication-ready matplotlib styling."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def _prob_column_name(col: str) -> str:
    if col in MODEL_LABELS:
        return MODEL_LABELS[col]
    return _model_key(col).replace("_", " ").title()


def _color_for(col: str, fallback_idx: int = 0) -> str:
    palette = ["#0072B2", "#009E73", "#D55E00", "#CC79A7", "#E69F00", "#56B4E9"]
    return MODEL_COLORS.get(col, palette[fallback_idx % len(palette)])


def _style_for(col: str) -> str:
    return MODEL_STYLES.get(col, "-")


# ---------------------------------------------------------------------------
# Conformal Prediction Core (Sadinle, Lei & Wasserman 2019 LAC score)
# ---------------------------------------------------------------------------

def nonconformity_scores(y_true: np.ndarray, p_pos: np.ndarray) -> np.ndarray:
    """Compute LAC nonconformity score s_i = 1 - P(y_i | x_i)."""
    y = np.asarray(y_true, dtype=int)
    p1 = np.clip(np.asarray(p_pos, dtype=float), 0.0, 1.0)
    p_true = np.where(y == 1, p1, 1.0 - p1)
    return 1.0 - p_true


def finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    """Return finite-sample valid conformal threshold q_hat at level alpha."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    if n == 0:
        raise ValueError("Cannot compute conformal quantile on empty calibration set.")
    rank = int(math.ceil((n + 1) * (1.0 - alpha)))
    idx = min(max(rank - 1, 0), n - 1)
    return float(s[idx])


def fit_mondrian_thresholds(y_cal: np.ndarray, p_pos_cal: np.ndarray, alpha: float) -> Tuple[float, float]:
    """Fit class-conditional (Mondrian) thresholds (q_hat_0, q_hat_1)."""
    y = np.asarray(y_cal, dtype=int)
    scores = nonconformity_scores(y, p_pos_cal)
    q0 = finite_sample_quantile(scores[y == 0], alpha)
    q1 = finite_sample_quantile(scores[y == 1], alpha)
    return q0, q1


def conformal_prediction_sets(
    p_pos: np.ndarray,
    q_hat: float,
    q_hat_0: Optional[float] = None,
    q_hat_1: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return boolean inclusion matrix (in_0, in_1) for classes {0, 1}."""
    p1 = np.clip(np.asarray(p_pos, dtype=float), 0.0, 1.0)
    p0 = 1.0 - p1
    t0 = q_hat if q_hat_0 is None else q_hat_0
    t1 = q_hat if q_hat_1 is None else q_hat_1
    in_0 = (1.0 - p0) <= t0
    in_1 = (1.0 - p1) <= t1
    return in_0, in_1


def conformal_predict_single(
    prob_pos: float,
    q_hat: float,
    q_hat_0: Optional[float] = None,
    q_hat_1: Optional[float] = None,
) -> Dict[str, object]:
    """Single-patient helper for Member 1's app/streamlit_app.py."""
    in_0_arr, in_1_arr = conformal_prediction_sets(
        np.array([prob_pos], dtype=float), q_hat=q_hat, q_hat_0=q_hat_0, q_hat_1=q_hat_1
    )
    pred_set: List[int] = []
    if bool(in_0_arr[0]):
        pred_set.append(0)
    if bool(in_1_arr[0]):
        pred_set.append(1)

    if pred_set == [0]:
        action = "LOW_RISK_NON_ANEMIC"
        message = "Confident negative screen (Low anemia risk)"
        abstain = False
    elif pred_set == [1]:
        action = "HIGH_RISK_ANEMIC"
        message = "Confident positive screen (High anemia risk — confirm clinically)"
        abstain = False
    else:
        action = "ABSTAIN_REFER_TO_LAB"
        message = "Uncertain prediction — Abstain / Refer to Lab (CBC Hemoglobin test)"
        abstain = True

    return {
        "prob_anemic": round(float(prob_pos), 4),
        "prediction_set": pred_set,
        "abstain": abstain,
        "action": action,
        "message": message,
    }


def evaluate_prediction_sets(
    y_true: np.ndarray,
    p_pos: np.ndarray,
    in_0: np.ndarray,
    in_1: np.ndarray,
) -> Dict[str, float]:
    """Compute coverage, abstention/referral rate, set size & selective accuracy."""
    y = np.asarray(y_true, dtype=int)
    p1 = np.clip(np.asarray(p_pos, dtype=float), 0.0, 1.0)
    covered = np.where(y == 1, in_1, in_0)
    set_size = in_0.astype(int) + in_1.astype(int)
    singleton_mask = set_size == 1
    ambiguous_mask = set_size == 2
    empty_mask = set_size == 0
    refer_mask = ~singleton_mask  # both {0,1} and fail-safe {} refer to lab

    if np.any(singleton_mask):
        y_sel = y[singleton_mask]
        y_pred_sel = in_1[singleton_mask].astype(int)
        sel_acc = float(accuracy_score(y_sel, y_pred_sel))
        sel_f1 = float(f1_score(y_sel, y_pred_sel, zero_division=0))
        sel_sens = float(recall_score(y_sel, y_pred_sel, zero_division=0)) if np.any(y_sel == 1) else float("nan")
        sel_spec = (
            float(np.sum((y_pred_sel == 0) & (y_sel == 0)) / np.sum(y_sel == 0))
            if np.any(y_sel == 0)
            else float("nan")
        )
    else:
        sel_acc = sel_f1 = sel_sens = sel_spec = float("nan")

    # Anemic-class coverage (sensitivity of the prediction set itself).
    pos_mask = y == 1
    neg_mask = y == 0
    pos_cov = float(np.mean(covered[pos_mask])) if np.any(pos_mask) else float("nan")
    neg_cov = float(np.mean(covered[neg_mask])) if np.any(neg_mask) else float("nan")

    return {
        "empirical_coverage": float(np.mean(covered)),
        "pos_coverage": pos_cov,
        "neg_coverage": neg_cov,
        "referral_rate": float(np.mean(refer_mask)),
        "ambiguous_rate": float(np.mean(ambiguous_mask)),
        "empty_rate": float(np.mean(empty_mask)),
        "avg_set_size": float(np.mean(set_size)),
        "selective_coverage": float(np.mean(singleton_mask)),
        "selective_accuracy": sel_acc,
        "selective_f1": sel_f1,
        "selective_sensitivity": sel_sens,
        "selective_specificity": sel_spec,
        "mean_prob": float(np.mean(p1)),
    }


def cross_conformal_eval(
    y_true: np.ndarray,
    p_pos: np.ndarray,
    folds: np.ndarray,
    alpha: float,
    mondrian: bool = False,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Leak-free fold-wise conformal evaluation: calibrate on K-1 folds, test on fold k."""
    unique_folds = np.sort(np.unique(folds))
    in_0_all = np.zeros(len(y_true), dtype=bool)
    in_1_all = np.zeros(len(y_true), dtype=bool)
    q_hats: List[float] = []
    q0_list: List[float] = []
    q1_list: List[float] = []

    for f in unique_folds:
        cal_mask = folds != f
        te_mask = folds == f
        if mondrian:
            q0, q1 = fit_mondrian_thresholds(y_true[cal_mask], p_pos[cal_mask], alpha)
            i0, i1 = conformal_prediction_sets(p_pos[te_mask], q_hat=0.0, q_hat_0=q0, q_hat_1=q1)
            q0_list.append(q0)
            q1_list.append(q1)
        else:
            scores_cal = nonconformity_scores(y_true[cal_mask], p_pos[cal_mask])
            qh = finite_sample_quantile(scores_cal, alpha)
            i0, i1 = conformal_prediction_sets(p_pos[te_mask], q_hat=qh)
            q_hats.append(qh)
        in_0_all[te_mask] = i0
        in_1_all[te_mask] = i1

    metrics = evaluate_prediction_sets(y_true, p_pos, in_0_all, in_1_all)
    if mondrian:
        q_summary = {"q_hat_0_mean": float(np.mean(q0_list)), "q_hat_1_mean": float(np.mean(q1_list))}
    else:
        q_summary = {"q_hat_mean": float(np.mean(q_hats)), "q_hat_std": float(np.std(q_hats))}
    return metrics, q_summary


# ---------------------------------------------------------------------------
# Calibration (ECE, MCE) & Standard Screening Metrics
# ---------------------------------------------------------------------------

def compute_ece_mce(
    y_true: np.ndarray,
    p_pos: np.ndarray,
    n_bins: int = 10,
) -> Tuple[float, float, pd.DataFrame]:
    """Compute equal-width Expected/Maximum Calibration Error and bin table."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(p_pos, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    mce = 0.0
    rows: List[Dict[str, float]] = []
    n = len(y)

    for b in range(n_bins):
        low, high = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (p >= low) & (p <= high)
        else:
            mask = (p >= low) & (p < high)
        count = int(np.sum(mask))
        if count == 0:
            rows.append(
                {
                    "bin": b,
                    "bin_center": 0.5 * (low + high),
                    "count": 0,
                    "mean_prob": float("nan"),
                    "empirical_pos_rate": float("nan"),
                    "abs_gap": 0.0,
                }
            )
            continue
        mean_p = float(np.mean(p[mask]))
        emp_rate = float(np.mean(y[mask]))
        gap = abs(emp_rate - mean_p)
        ece += (count / n) * gap
        mce = max(mce, gap)
        rows.append(
            {
                "bin": b,
                "bin_center": 0.5 * (low + high),
                "count": count,
                "mean_prob": mean_p,
                "empirical_pos_rate": emp_rate,
                "abs_gap": gap,
            }
        )

    return float(ece), float(mce), pd.DataFrame(rows)


def compute_classification_metrics(
    y_true: np.ndarray,
    p_pos: np.ndarray,
    threshold: float = 0.5,
    n_bins: int = 10,
) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(p_pos, dtype=float), 0.0, 1.0)
    pred = (p >= threshold).astype(int)
    tn = int(np.sum((pred == 0) & (y == 0)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    ece, mce, _ = compute_ece_mce(y, p, n_bins=n_bins)

    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "sensitivity": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(spec),
        "brier": float(brier_score_loss(y, p)),
        "ece": ece,
        "mce": mce,
    }


# ---------------------------------------------------------------------------
# Publication-Grade Figures (PNG 300 DPI + Vector PDF)
# ---------------------------------------------------------------------------

def _save_fig(fig: plt.Figure, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"))
    fig.savefig(out_base.with_suffix(".pdf"))
    plt.close(fig)


def plot_roc_curves(
    df: pd.DataFrame,
    model_cols: Sequence[str],
    out_dir: Path,
    filename: str = "fig1_roc_curves",
    title_suffix: str = "",
) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    y = df["y_true"].to_numpy(dtype=int)

    for idx, col in enumerate(model_cols):
        p = df[col].to_numpy(dtype=float)
        fpr, tpr, _ = roc_curve(y, p)
        auc = roc_auc_score(y, p)
        ax.plot(
            fpr,
            tpr,
            color=_color_for(col, idx),
            linestyle=_style_for(col),
            linewidth=1.8,
            label=f"{_prob_column_name(col)} (AUC = {auc:.3f})",
        )

    ax.plot([0, 1], [0, 1], color="#888888", linestyle="--", linewidth=1.0, label="Chance (AUC = 0.500)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title(f"ROC Curves — Secondary CBC Screening{title_suffix}")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.legend(loc="lower right", frameon=True)
    _save_fig(fig, out_dir / filename)


def plot_reliability_diagrams(
    df: pd.DataFrame,
    model_cols: Sequence[str],
    out_dir: Path,
    n_bins: int = 10,
) -> None:
    y = df["y_true"].to_numpy(dtype=int)
    n_models = len(model_cols)
    ncols = 2 if n_models > 1 else 1
    nrows = math.ceil(n_models / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.9 * ncols, 3.2 * nrows), squeeze=False)

    for idx, col in enumerate(model_cols):
        ax = axes[idx // ncols, idx % ncols]
        p = np.clip(df[col].to_numpy(dtype=float), 0.0, 1.0)
        ece, _, bin_df = compute_ece_mce(y, p, n_bins=n_bins)
        brier = brier_score_loss(y, p)

        valid = bin_df.dropna(subset=["mean_prob", "empirical_pos_rate"])
        color = _color_for(col, idx)

        ax.plot([0, 1], [0, 1], color="#777777", linestyle="--", linewidth=1.0, label="Perfect")
        ax.plot(
            valid["mean_prob"],
            valid["empirical_pos_rate"],
            marker="o",
            markersize=4.5,
            color=color,
            linewidth=1.6,
            label=f"ECE = {ece:.3f}\nBrier = {brier:.3f}",
        )
        # Subtle confidence histogram on bottom.
        ax_hist = ax.twinx()
        ax_hist.hist(p, bins=n_bins, range=(0.0, 1.0), color=color, alpha=0.14, edgecolor="none")
        ax_hist.set_ylim(0, max(len(p) * 0.9, 1.0))
        ax_hist.set_yticks([])
        ax_hist.spines["top"].set_visible(False)
        ax_hist.spines["right"].set_visible(False)

        ax.set_title(_prob_column_name(col))
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Empirical Positive Fraction")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.legend(loc="upper left", frameon=True, fontsize=7.5)

    for extra in range(n_models, nrows * ncols):
        axes[extra // ncols, extra % ncols].axis("off")

    fig.suptitle("Reliability Diagrams & Calibration Error (ECE)", fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_fig(fig, out_dir / "fig2_reliability_ece")


def plot_coverage_and_referral(sweep_df: pd.DataFrame, model_cols: Sequence[str], out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.5))

    target_vals = np.sort(sweep_df["target_coverage"].unique())
    ax1.plot(
        [target_vals.min(), target_vals.max()],
        [target_vals.min(), target_vals.max()],
        color="#666666",
        linestyle="--",
        linewidth=1.0,
        label="Ideal (y = x)",
    )

    for idx, col in enumerate(model_cols):
        sub = sweep_df[sweep_df["model_col"] == col].sort_values("target_coverage")
        color = _color_for(col, idx)
        ls = _style_for(col)
        label = _prob_column_name(col)
        ax1.plot(
            sub["target_coverage"],
            sub["empirical_coverage"],
            marker="o",
            markersize=4,
            color=color,
            linestyle=ls,
            linewidth=1.6,
            label=label,
        )
        ax2.plot(
            sub["target_coverage"],
            sub["referral_rate"] * 100.0,
            marker="s",
            markersize=4,
            color=color,
            linestyle=ls,
            linewidth=1.6,
            label=label,
        )

    ax1.set_title("(a) Finite-Sample Conformal Coverage")
    ax1.set_xlabel("Target Coverage (1 - α)")
    ax1.set_ylabel("Empirical Coverage (OOF)")
    ax1.legend(loc="upper left", frameon=True, fontsize=7.5)

    ax2.set_title("(b) Clinical Abstention / Referral Rate")
    ax2.set_xlabel("Target Coverage (1 - α)")
    ax2.set_ylabel("Refer to Lab Rate (%, {0,1} or {})")
    ax2.legend(loc="upper left", frameon=True, fontsize=7.5)

    fig.tight_layout()
    _save_fig(fig, out_dir / "fig3_coverage_referral")


def plot_nisq_robustness(rob_df: pd.DataFrame, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.4))

    # Panel (a): Finite-shot sweep.
    shots_df = rob_df[rob_df["sweep_type"] == "shots"].copy()
    if not shots_df.empty:
        # Order finite shots ascending, then analytic on right.
        shots_df["sort_key"] = np.where(shots_df["shots"] < 0, 1e12, shots_df["shots"])
        shots_df = shots_df.sort_values("sort_key")
        x_labels = ["∞" if s < 0 else str(int(s)) for s in shots_df["shots"]]
        x_pos = np.arange(len(x_labels))

        ax1.plot(x_pos, shots_df["roc_auc"], marker="o", color="#0072B2", linewidth=1.8, label="ROC-AUC")
        ax1.plot(x_pos, shots_df["f1"], marker="s", color="#009E73", linestyle="--", linewidth=1.6, label="F1")
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(x_labels)
        ax1.set_xlabel("Measurement Shots per Kernel Entry")
        ax1.set_ylabel("Score")
        ax1.set_ylim(0.3, 1.02)
        ax1.set_title("(a) Finite-Shot Sampling Robustness")
        ax1.legend(loc="lower right", frameon=True)

    # Panel (b): Depolarizing noise sweep.
    noise_df = rob_df[rob_df["sweep_type"] == "depolarizing_noise"].sort_values("noise_prob")
    if not noise_df.empty:
        ax2.plot(
            noise_df["noise_prob"],
            noise_df["roc_auc"],
            marker="o",
            color="#0072B2",
            linewidth=1.8,
            label="ROC-AUC",
        )
        ax2.plot(
            noise_df["noise_prob"],
            noise_df["brier"],
            marker="^",
            color="#D55E00",
            linestyle="--",
            linewidth=1.6,
            label="Brier Score",
        )
        ax2.axhline(0.5, color="#888888", linestyle=":", linewidth=1.0, label="Random AUC (0.5)")
        ax2.set_xlabel("Depolarizing Noise Probability (p)")
        ax2.set_ylabel("Metric Value")
        ax2.set_ylim(0.0, 1.05)
        ax2.set_title("(b) Depolarizing Noise (default.mixed)")
        ax2.legend(loc="best", frameon=True)

    fig.tight_layout()
    _save_fig(fig, out_dir / "fig4_nisq_robustness")


# ---------------------------------------------------------------------------
# Data Loading, Demo Classical Generator & LaTeX Export
# ---------------------------------------------------------------------------

def _merge_prob_frames(
    quantum_df: Optional[pd.DataFrame],
    classical_df: Optional[pd.DataFrame],
    is_external: bool = False,
) -> pd.DataFrame:
    if quantum_df is None and classical_df is None:
        raise ValueError("No probability files provided.")
    if classical_df is None:
        return quantum_df.copy()
    if quantum_df is None:
        return classical_df.copy()

    id_col = None
    for candidate in ("patient_id", "sample_id", "id"):
        if candidate in quantum_df.columns and candidate in classical_df.columns:
            id_col = candidate
            break

    if id_col is not None:
        q_cols = [id_col] + [c for c in quantum_df.columns if _is_prob_col(c)]
        merged = classical_df.merge(quantum_df[q_cols], on=id_col, how="inner")
        if len(merged) != len(classical_df):
            raise ValueError(
                f"ID mismatch on '{id_col}' between quantum ({len(quantum_df)}) and classical ({len(classical_df)}) files."
            )
        return merged

    if len(quantum_df) != len(classical_df):
        raise ValueError("Row count mismatch between quantum and classical probability files.")
    merged = classical_df.copy()
    for c in quantum_df.columns:
        if _is_prob_col(c):
            merged[c] = quantum_df[c].to_numpy()
    return merged


def _synthesize_demo_classical_probs(quantum_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Create plausible classical comparison probabilities for standalone --demo testing only."""
    rng = np.random.default_rng(seed)
    y = quantum_df["y_true"].to_numpy(dtype=int)
    q_col = "prob_quantum_svm" if "prob_quantum_svm" in quantum_df.columns else "quantum_svm_prob"
    p_clip = np.clip(quantum_df[q_col].to_numpy(dtype=float), 1e-3, 1 - 1e-3)
    base_logit = np.log(p_clip / (1.0 - p_clip))

    def _jitter(bias: float, scale: float, noise: float) -> np.ndarray:
        z = scale * base_logit + bias * (2 * y - 1) + rng.normal(0.0, noise, len(y))
        return 1.0 / (1.0 + np.exp(-z))

    keep_cols = [c for c in ("patient_id", "sample_id", "fold", "y_true") if c in quantum_df.columns]
    out = quantum_df[keep_cols].copy()
    out["prob_rf"] = _jitter(bias=0.18, scale=1.05, noise=0.65)
    out["prob_xgb"] = _jitter(bias=0.25, scale=1.15, noise=0.72)
    out["prob_svm_rbf"] = _jitter(bias=0.08, scale=0.95, noise=0.50)
    return out


def export_latex_table(
    summary_df: pd.DataFrame,
    alpha: float,
    out_path: Path,
    caption: Optional[str] = None,
    label: str = "tab:main_results",
) -> None:
    """Export an IEEE-ready booktabs LaTeX table summarizing all models."""
    cap = caption or (
        f"Comparison of Screening, Calibration, and Split-Conformal Metrics "
        f"($\\alpha={alpha:.2f}$, Target Coverage {int(round((1 - alpha) * 100))}\\%)"
    )
    lines = [
        "% Auto-generated by src/conformal_uq.py",
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{cap}}}",
        f"\\label{{{label}}}",
        "\\setlength{\\tabcolsep}{3.8pt}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Model & AUC & F1 & Brier & ECE & Cov. & Refer\\% & Sel. Acc. \\\\",
        "\\midrule",
    ]
    for _, row in summary_df.iterrows():
        lines.append(
            f"{row['model']} & "
            f"{row['roc_auc']:.3f} & "
            f"{row['f1']:.3f} & "
            f"{row['brier']:.3f} & "
            f"{row['ece']:.3f} & "
            f"{row['empirical_coverage']:.3f} & "
            f"{row['referral_rate'] * 100:.1f} & "
            f"{row['selective_accuracy']:.3f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    out_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Split-Conformal UQ, calibration analysis, and IEEE plots."
    )
    parser.add_argument("--quantum-oof", type=Path, default=Path("results/predictions/quantum_oof_probs.csv"))
    parser.add_argument("--classical-oof", type=Path, default=Path("results/predictions/classical_oof_probs.csv"))
    parser.add_argument("--quantum-ext", type=Path, default=Path("results/predictions/quantum_external_probs.csv"))
    parser.add_argument("--classical-ext", type=Path, default=Path("results/predictions/classical_external_probs.csv"))
    parser.add_argument("--robustness-csv", type=Path, default=Path("results/metrics/quantum_robustness.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--alpha", type=float, default=0.10, help="Primary target miscoverage rate (default 0.10 -> 90% coverage).")
    parser.add_argument("--n-bins", type=int, default=10, help="Bins for ECE reliability diagram.")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run standalone using results/demo/quantum_*.csv + synthetic classical baselines.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    _configure_ieee_style()

    if args.demo:
        base_dir = Path("results/demo")
        out_dir = base_dir if args.output_dir == Path("results") else args.output_dir
        metrics_dir = out_dir
        fig_dir = out_dir / "figures"
        q_oof_path = base_dir / "quantum_oof_probs.csv"
        q_ext_path = base_dir / "quantum_external_probs.csv"
        rob_path = base_dir / "quantum_robustness.csv"
        if not q_oof_path.exists():
            raise FileNotFoundError(
                f"Demo input missing: {q_oof_path}. Run `python src/quantum_kernel.py --demo` first."
            )
        print("[MODE] Standalone conformal UQ demo (reads/writes results/demo/)")
        q_oof = pd.read_csv(q_oof_path)
        c_oof = _synthesize_demo_classical_probs(q_oof, seed=42)
        q_ext = pd.read_csv(q_ext_path) if q_ext_path.exists() else None
        c_ext = _synthesize_demo_classical_probs(q_ext, seed=99) if q_ext is not None else None
        is_demo = True
    else:
        out_dir = args.output_dir
        metrics_dir = out_dir / "metrics"
        fig_dir = out_dir / "figures"
        q_oof = pd.read_csv(args.quantum_oof) if args.quantum_oof.exists() else None
        c_oof = pd.read_csv(args.classical_oof) if args.classical_oof.exists() else None
        q_ext = pd.read_csv(args.quantum_ext) if args.quantum_ext.exists() else None
        c_ext = pd.read_csv(args.classical_ext) if args.classical_ext.exists() else None
        rob_path = args.robustness_csv
        is_demo = False

    for d in (out_dir, metrics_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    oof_df = _merge_prob_frames(q_oof, c_oof, is_external=False)
    if "y_true" not in oof_df.columns:
        raise ValueError("Merged OOF table must include 'y_true'.")
    y_oof = oof_df["y_true"].to_numpy(dtype=int)
    folds = oof_df["fold"].to_numpy(dtype=int) if "fold" in oof_df.columns else None

    model_cols = [c for c in oof_df.columns if _is_prob_col(c)]
    if not model_cols:
        raise ValueError("No probability columns ('prob_*' or '*_prob') found in OOF table.")

    # Consistent display ordering: RF, XGB, RBF-SVM, Quantum Kernel SVM.
    preferred_keys = ["rf", "xgb", "svm_rbf", "rbf_svm", "quantum_svm"]
    model_cols = sorted(
        model_cols,
        key=lambda c: preferred_keys.index(_model_key(c))
        if _model_key(c) in preferred_keys
        else 99,
    )

    ext_df = _merge_prob_frames(q_ext, c_ext, is_external=True) if (q_ext is not None or c_ext is not None) else None

    # 1. Sweep across alpha levels for coverage vs. referral curves.
    sweep_rows: List[Dict[str, object]] = []
    for alpha in DEFAULT_ALPHAS:
        for col in model_cols:
            p = oof_df[col].to_numpy(dtype=float)
            if folds is not None:
                c_metrics, q_info = cross_conformal_eval(y_oof, p, folds, alpha=alpha, mondrian=False)
                q_val = q_info["q_hat_mean"]
            else:
                q_val = finite_sample_quantile(nonconformity_scores(y_oof, p), alpha=alpha)
                in_0, in_1 = conformal_prediction_sets(p, q_hat=q_val)
                c_metrics = evaluate_prediction_sets(y_oof, p, in_0, in_1)

            sweep_rows.append(
                {
                    "model_col": col,
                    "model": _prob_column_name(col),
                    "alpha": float(alpha),
                    "target_coverage": round(1.0 - float(alpha), 4),
                    "q_hat": q_val,
                    **c_metrics,
                }
            )
    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(metrics_dir / "conformal_sweep.csv", index=False)

    # 2. Compact Streamlit lookup tables for alpha_0.05 and alpha_0.10.
    compact_by_alpha: Dict[str, Dict[str, float]] = {}
    for a_std in sorted({0.05, 0.10, round(float(args.alpha), 2)}):
        key = f"alpha_{a_std:.2f}"
        compact_by_alpha[key] = {}
        for col in model_cols:
            p = oof_df[col].to_numpy(dtype=float)
            qh = finite_sample_quantile(nonconformity_scores(y_oof, p), alpha=a_std)
            compact_by_alpha[key][_model_key(col)] = round(qh, 6)

    # 3. Detailed summary & Streamlit-ready conformal_thresholds.json at target args.alpha.
    summary_rows: List[Dict[str, object]] = []
    ext_rows: List[Dict[str, object]] = []
    thresholds_payload: Dict[str, object] = {
        "is_synthetic_demo": is_demo,
        "alpha": float(args.alpha),
        "target_coverage": round(1.0 - float(args.alpha), 4),
        "method": "split_conformal_lac",
        "nonconformity_score": "1 - P(y | x)",
        "decision_rule": {
            "singleton_0": "LOW_RISK_NON_ANEMIC",
            "singleton_1": "HIGH_RISK_ANEMIC",
            "set_0_1": "ABSTAIN_REFER_TO_LAB",
            "empty_set": "ABSTAIN_REFER_TO_LAB",
        },
        **compact_by_alpha,
        "models": {},
    }

    for col in model_cols:
        p = oof_df[col].to_numpy(dtype=float)
        cls_m = compute_classification_metrics(y_oof, p, threshold=0.5, n_bins=args.n_bins)

        # Full-OOF conformal thresholds for deployment in Streamlit.
        scores_full = nonconformity_scores(y_oof, p)
        q_hat_full = finite_sample_quantile(scores_full, alpha=args.alpha)
        q0_full, q1_full = fit_mondrian_thresholds(y_oof, p, alpha=args.alpha)

        # Leak-free fold-wise OOF conformal evaluation (reported in paper).
        if folds is not None:
            marg_m, _ = cross_conformal_eval(y_oof, p, folds, alpha=args.alpha, mondrian=False)
            mond_m, _ = cross_conformal_eval(y_oof, p, folds, alpha=args.alpha, mondrian=True)
        else:
            in_0, in_1 = conformal_prediction_sets(p, q_hat=q_hat_full)
            marg_m = evaluate_prediction_sets(y_oof, p, in_0, in_1)
            m0, m1 = conformal_prediction_sets(p, q_hat=0.0, q_hat_0=q0_full, q_hat_1=q1_full)
            mond_m = evaluate_prediction_sets(y_oof, p, m0, m1)

        ext_summary = None
        if ext_df is not None and col in ext_df.columns and "y_true" in ext_df.columns:
            ye = ext_df["y_true"].to_numpy(dtype=int)
            pe = ext_df[col].to_numpy(dtype=float)
            ext_cls = compute_classification_metrics(ye, pe, threshold=0.5, n_bins=args.n_bins)
            ei0, ei1 = conformal_prediction_sets(pe, q_hat=q_hat_full)
            ext_conf = evaluate_prediction_sets(ye, pe, ei0, ei1)
            ext_summary = {**ext_cls, **ext_conf}
            ext_rows.append(
                {
                    "model_col": col,
                    "model": _prob_column_name(col),
                    "alpha": float(args.alpha),
                    "q_hat_from_primary": q_hat_full,
                    **ext_summary,
                }
            )

        row = {
            "model_col": col,
            "model": _prob_column_name(col),
            "alpha": float(args.alpha),
            "q_hat": q_hat_full,
            "q_hat_0": q0_full,
            "q_hat_1": q1_full,
            **cls_m,
            **marg_m,
            "mondrian_pos_coverage": mond_m["pos_coverage"],
            "mondrian_referral_rate": mond_m["referral_rate"],
        }
        summary_rows.append(row)

        mk = _model_key(col)
        thresholds_payload["models"][mk] = {
            "prob_column": col,
            "display_name": _prob_column_name(col),
            "calibration_n": int(len(y_oof)),
            "q_hat": round(q_hat_full, 6),
            "mondrian_q_hat_0": round(q0_full, 6),
            "mondrian_q_hat_1": round(q1_full, 6),
            "oof_metrics": {k: round(float(v), 6) for k, v in cls_m.items()},
            "oof_conformal": {k: round(float(v), 6) for k, v in marg_m.items()},
            "external_validation": (
                {k: round(float(v), 6) for k, v in ext_summary.items()}
                if ext_summary is not None
                else None
            ),
        }

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(metrics_dir / "summary_metrics.csv", index=False)
    export_latex_table(summary_df, alpha=args.alpha, out_path=metrics_dir / "summary_table.tex")

    if ext_rows:
        ext_summary_df = pd.DataFrame(ext_rows)
        ext_summary_df.to_csv(metrics_dir / "external_summary_metrics.csv", index=False)
        export_latex_table(
            ext_summary_df,
            alpha=args.alpha,
            out_path=metrics_dir / "external_summary_table.tex",
            caption=(
                f"External Validation (Independent Cohort, $n={len(ext_df)}$) with "
                f"Primary-Calibrated Split-Conformal Thresholds ($\\alpha={args.alpha:.2f}$)"
            ),
            label="tab:external_results",
        )

    thresh_path = metrics_dir / "conformal_thresholds.json"
    thresh_path.write_text(json.dumps(thresholds_payload, indent=2), encoding="utf-8")

    # 4. Generate publication-grade figures.
    plot_roc_curves(oof_df, model_cols, fig_dir, filename="fig1_roc_curves", title_suffix=" (Primary OOF)")
    plot_reliability_diagrams(oof_df, model_cols, fig_dir, n_bins=args.n_bins)
    plot_coverage_and_referral(sweep_df, model_cols, fig_dir)
    if rob_path.exists():
        rob_df = pd.read_csv(rob_path)
        plot_nisq_robustness(rob_df, fig_dir)
    if ext_df is not None and "y_true" in ext_df.columns:
        plot_roc_curves(
            ext_df,
            [c for c in model_cols if c in ext_df.columns],
            fig_dir,
            filename="fig5_external_roc",
            title_suffix=" (External OOD)",
        )

    print(f"[Conformal UQ — Primary OOF] alpha={args.alpha:.2f} (target coverage {(1 - args.alpha) * 100:.0f}%)")
    disp_cols = [
        "model",
        "roc_auc",
        "f1",
        "brier",
        "ece",
        "empirical_coverage",
        "referral_rate",
        "selective_accuracy",
    ]
    print(summary_df[disp_cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    if ext_rows:
        print(f"\n[Conformal UQ — External OOD] (n={len(ext_df)}, primary-calibrated q_hat)")
        print(pd.DataFrame(ext_rows)[disp_cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n[Saved] {thresh_path}")
    print(f"[Figures] {fig_dir}")


if __name__ == "__main__":
    main()
