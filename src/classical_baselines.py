"""Phase 2: Classical Baselines with Leak-Free Nested Cross-Validation.

Benchmarks three classical models on the leakage-free secondary CBC datasets
exported by ``data/preprocess.py``:
  1. Random Forest (``rf``)
  2. XGBoost (``xgb``)
  3. RBF-kernel SVM (``svm_rbf``)

Protocol (zero leakage):
  - Outer loop: exact pre-assigned 5-fold stratified ``fold`` column (0..4).
  - Inner loop: 3-fold ``StratifiedKFold`` ``GridSearchCV`` optimizing ``roc_auc``.
  - Every model is wrapped inside ``Pipeline([SimpleImputer(median), StandardScaler, Model])``
    so imputation and scaling statistics are fit strictly on training folds only.

Outputs (Handoff #2 artifacts):
  - ``results/predictions/classical_oof_probs.csv``
  - ``results/predictions/classical_external_probs.csv``
  - ``results/metrics/classical_summary.json``
  - ``results/models/{rf,xgb,svm_rbf}_model.pkl``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

RANDOM_STATE: int = 42
INNER_FOLDS: int = 3
DECISION_THRESHOLD: float = 0.5
FORBIDDEN_FEATURES = {"hb", "hgb", "hemoglobin", "haemoglobin", "hct", "hematocrit", "pcv"}


def _build_model_specs() -> Dict[str, Tuple[Pipeline, Dict[str, List[Any]]]]:
    """Return leak-free Pipeline and hyperparameter grid for each classical baseline."""
    rf_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                RandomForestClassifier(
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_grid: Dict[str, List[Any]] = {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [None, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
    }

    xgb_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                XGBClassifier(
                    random_state=RANDOM_STATE,
                    eval_metric="logloss",
                    n_jobs=1,
                ),
            ),
        ]
    )
    xgb_grid: Dict[str, List[Any]] = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [3, 5],
        "model__learning_rate": [0.05, 0.1],
        "model__subsample": [0.8, 1.0],
    }

    svm_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                SVC(
                    kernel="rbf",
                    probability=True,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    svm_grid: Dict[str, List[Any]] = {
        "model__C": [0.1, 1.0, 10.0, 50.0],
        "model__gamma": ["scale", 0.01, 0.1, 1.0],
    }

    return {
        "rf": (rf_pipe, rf_grid),
        "xgb": (xgb_pipe, xgb_grid),
        "svm_rbf": (svm_pipe, svm_grid),
    }


def _compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = DECISION_THRESHOLD,
) -> Dict[str, float]:
    """Compute AUROC, AUPRC, Accuracy, F1, Sensitivity, and Specificity."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")

    return {
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
    }


def _aggregate_fold_metrics(fold_metrics: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Aggregate per-fold metric dictionaries into mean and std."""
    keys = fold_metrics[0].keys()
    summary: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = np.array([m[k] for m in fold_metrics], dtype=float)
        summary[k] = {
            "mean": round(float(np.nanmean(vals)), 4),
            "std": round(float(np.nanstd(vals, ddof=1)), 4) if len(vals) > 1 else 0.0,
        }
    return summary


def _assert_no_leakage(features: List[str]) -> None:
    """Verify no Hemoglobin/Hematocrit aliases are present in the feature matrix."""
    for feat in features:
        norm = "".join(ch for ch in feat.lower() if ch.isalnum())
        assert norm not in FORBIDDEN_FEATURES, (
            f"LEAKAGE DETECTED: forbidden column '{feat}' found in features!"
        )
    assert "Hb" not in features and "HCT" not in features


def _verify_handoff_outputs(
    oof_df: pd.DataFrame,
    ext_df: pd.DataFrame,
    primary_rows: int,
    external_rows: int,
) -> None:
    """Validate Handoff #2 CSV schemas strictly."""
    expected_oof_cols = ["patient_id", "fold", "y_true", "prob_rf", "prob_xgb", "prob_svm_rbf"]
    expected_ext_cols = ["patient_id", "y_true", "prob_rf", "prob_xgb", "prob_svm_rbf"]

    assert list(oof_df.columns) == expected_oof_cols, f"OOF schema mismatch: {list(oof_df.columns)}"
    assert list(ext_df.columns) == expected_ext_cols, f"EXT schema mismatch: {list(ext_df.columns)}"
    assert len(oof_df) == primary_rows, f"OOF row count mismatch: {len(oof_df)} != {primary_rows}"
    assert len(ext_df) == external_rows, f"EXT row count mismatch: {len(ext_df)} != {external_rows}"
    assert not oof_df.isna().any().any(), "NaN values found in classical_oof_probs.csv!"
    assert not ext_df.isna().any().any(), "NaN values found in classical_external_probs.csv!"

    for col in ("prob_rf", "prob_xgb", "prob_svm_rbf"):
        assert ((oof_df[col] >= 0.0) & (oof_df[col] <= 1.0)).all(), f"Out-of-bounds probs in {col}"
        assert ((ext_df[col] >= 0.0) & (ext_df[col] <= 1.0)).all(), f"Out-of-bounds probs in {col}"


def run_classical_baselines(project_root: Path) -> None:
    """Execute nested CV training, external evaluation, and export Handoff #2 artifacts."""
    processed_dir = project_root / "data" / "processed"
    primary_path = processed_dir / "primary_clean.csv"
    external_path = processed_dir / "external_clean.csv"
    metadata_path = processed_dir / "feature_metadata.json"

    for p in (primary_path, external_path, metadata_path):
        if not p.exists():
            raise FileNotFoundError(f"Required Handoff #1 input missing: {p}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    features: List[str] = list(metadata["feature_order"])
    _assert_no_leakage(features)

    primary_df = pd.read_csv(primary_path)
    external_df = pd.read_csv(external_path)

    X_primary = primary_df[features].copy()
    y_primary = primary_df["label"].astype(int).to_numpy()
    folds = primary_df["fold"].astype(int).to_numpy()
    unique_folds = sorted(np.unique(folds).tolist())

    X_external = external_df[features].copy()
    y_external = external_df["label"].astype(int).to_numpy()

    oof_df = pd.DataFrame(
        {
            "patient_id": primary_df["patient_id"].astype(int),
            "fold": folds,
            "y_true": y_primary,
        }
    )
    ext_df = pd.DataFrame(
        {
            "patient_id": external_df["patient_id"].astype(int),
            "y_true": y_external,
        }
    )

    models_dir = project_root / "results" / "models"
    preds_dir = project_root / "results" / "predictions"
    metrics_dir = project_root / "results" / "metrics"
    for d in (models_dir, preds_dir, metrics_dir):
        d.mkdir(parents=True, exist_ok=True)

    summary_payload: Dict[str, Any] = {
        "feature_order": features,
        "n_primary": int(len(primary_df)),
        "n_external": int(len(external_df)),
        "outer_folds": len(unique_folds),
        "inner_folds": INNER_FOLDS,
        "decision_threshold": DECISION_THRESHOLD,
        "random_state": RANDOM_STATE,
        "models": {},
    }

    model_specs = _build_model_specs()
    for model_name, (pipeline, param_grid) in model_specs.items():
        print(f"\n=== Nested CV: {model_name.upper()} ===")
        oof_probs = np.full(len(primary_df), np.nan, dtype=float)
        fold_metrics_list: List[Dict[str, float]] = []
        fold_best_params: List[Dict[str, Any]] = []

        for fold_id in unique_folds:
            val_mask = folds == fold_id
            train_mask = ~val_mask

            X_tr, y_tr = X_primary.iloc[train_mask], y_primary[train_mask]
            X_va, y_va = X_primary.iloc[val_mask], y_primary[val_mask]

            inner_cv = StratifiedKFold(
                n_splits=INNER_FOLDS,
                shuffle=True,
                random_state=RANDOM_STATE + fold_id,
            )
            search = GridSearchCV(
                estimator=pipeline,
                param_grid=param_grid,
                scoring="roc_auc",
                cv=inner_cv,
                n_jobs=-1,
                refit=True,
            )
            search.fit(X_tr, y_tr)

            probs_va = search.best_estimator_.predict_proba(X_va)[:, 1]
            oof_probs[val_mask] = probs_va

            metrics_va = _compute_metrics(y_va, probs_va)
            fold_metrics_list.append(metrics_va)
            fold_best_params.append(search.best_params_)
            print(
                f"  Fold {fold_id}: AUROC={metrics_va['auroc']:.4f}, "
                f"AUPRC={metrics_va['auprc']:.4f}, F1={metrics_va['f1']:.4f}, "
                f"Sens={metrics_va['sensitivity']:.4f}, Spec={metrics_va['specificity']:.4f}"
            )

        assert not np.isnan(oof_probs).any(), f"Missing OOF predictions for {model_name}"
        oof_overall = {k: round(v, 4) for k, v in _compute_metrics(y_primary, oof_probs).items()}
        cv_summary = _aggregate_fold_metrics(fold_metrics_list)

        # Refit final GridSearchCV on 100% of primary_clean.csv for external test & deployment.
        final_cv = StratifiedKFold(
            n_splits=INNER_FOLDS,
            shuffle=True,
            random_state=RANDOM_STATE,
        )
        final_search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="roc_auc",
            cv=final_cv,
            n_jobs=-1,
            refit=True,
        )
        final_search.fit(X_primary, y_primary)
        best_model = final_search.best_estimator_

        ext_probs = best_model.predict_proba(X_external)[:, 1]
        ext_metrics = {k: round(v, 4) for k, v in _compute_metrics(y_external, ext_probs).items()}

        model_path = models_dir / f"{model_name}_model.pkl"
        joblib.dump(best_model, model_path)

        oof_df[f"prob_{model_name}"] = np.round(oof_probs, 6)
        ext_df[f"prob_{model_name}"] = np.round(ext_probs, 6)

        summary_payload["models"][model_name] = {
            "nested_cv_mean_std": cv_summary,
            "nested_cv_oof_pooled": oof_overall,
            "external_validation": ext_metrics,
            "final_best_params": final_search.best_params_,
            "outer_fold_best_params": fold_best_params,
            "outer_fold_metrics": [
                {k: round(v, 4) for k, v in m.items()} for m in fold_metrics_list
            ],
            "model_path": str(model_path.relative_to(project_root)).replace("\\", "/"),
        }

        print(
            f"  [CV Mean±Std] AUROC={cv_summary['auroc']['mean']:.4f}±{cv_summary['auroc']['std']:.4f}, "
            f"AUPRC={cv_summary['auprc']['mean']:.4f}±{cv_summary['auprc']['std']:.4f}, "
            f"F1={cv_summary['f1']['mean']:.4f}±{cv_summary['f1']['std']:.4f}"
        )
        print(
            f"  [External]    AUROC={ext_metrics['auroc']:.4f}, "
            f"AUPRC={ext_metrics['auprc']:.4f}, F1={ext_metrics['f1']:.4f}, "
            f"Sens={ext_metrics['sensitivity']:.4f}, Spec={ext_metrics['specificity']:.4f}"
        )

    _verify_handoff_outputs(oof_df, ext_df, len(primary_df), len(external_df))

    oof_out = preds_dir / "classical_oof_probs.csv"
    ext_out = preds_dir / "classical_external_probs.csv"
    summary_out = metrics_dir / "classical_summary.json"

    oof_df.to_csv(oof_out, index=False)
    ext_df.to_csv(ext_out, index=False)
    summary_out.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print(f"\n[OK] Saved {oof_out}")
    print(f"[OK] Saved {ext_out}")
    print(f"[OK] Saved {summary_out}")
    print(f"[OK] Saved refitted models in {models_dir}")


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    try:
        run_classical_baselines(project_root)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
