"""Phase 1: Data Cleaning, Leakage Control, and Fixed CV Fold Generation.

Reads unmodified primary and external CBC datasets from ``data/raw/``,
enforces strict target-leakage control by dropping Hemoglobin (Hb/HGB) and
Hematocrit (HCT/PCV) indicators, harmonizes column names and binary labels,
excludes non-anemia hematological diagnoses (e.g., Thrombocytopenia, Leukemia),
deduplicates exact rows before CV splitting, masks physically impossible
sensor/entry errors to NaN, selects 4-6 common secondary CBC biomarkers
(matching the 4-6 qubit PennyLane constraint), assigns fixed 5-fold stratified
CV indices, and exports Handoff #1 artifacts to ``data/processed/``.

Important:
    Feature imputation and scaling are intentionally NOT performed here so that
    all statistics are fit strictly inside each CV training fold.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

RANDOM_STATE: int = 42
N_FOLDS: int = 5
MIN_FEATURES: int = 4
MAX_FEATURES: int = 6

# Priority order for selecting 4-6 common secondary CBC biomarkers.
CANONICAL_FEATURE_ORDER: Tuple[str, ...] = (
    "MCV",
    "MCH",
    "MCHC",
    "RDW",
    "RBC",
    "Gender",
)

# Forbidden leakage columns (lowercased, alphanumeric-stripped matching).
LEAKAGE_ALIASES: Tuple[str, ...] = (
    "hb",
    "hgb",
    "hemoglobin",
    "haemoglobin",
    "hct",
    "hematocrit",
    "haematocrit",
    "pcv",
    "packedcellvolume",
)

# Explicit column alias map -> canonical name.
COLUMN_ALIASES: Dict[str, Tuple[str, ...]] = {
    "MCV": ("mcv", "meancorpuscularvolume"),
    "MCH": ("mch", "meancorpuscularhemoglobin", "meancorpuscularhaemoglobin"),
    "MCHC": (
        "mchc",
        "meancorpuscularhemoglobinconcentration",
        "meancorpuscularhaemoglobinconcentration",
    ),
    "RDW": ("rdw", "rdwcv", "rdwsd", "redcelldistributionwidth"),
    "RBC": ("rbc", "redbloodcells", "redbloodcellcount"),
    "Gender": ("gender", "sex"),
    "label": ("label", "result", "diagnosis", "decisionclass", "anemia", "target", "class"),
}

# Canonical units documented in feature_metadata.json.
FEATURE_UNITS: Dict[str, str] = {
    "MCV": "fL",
    "MCH": "pg",
    "MCHC": "g/dL",
    "RDW": "%",
    "RBC": "10^6/uL",
    "Gender": "0=Female, 1=Male",
}

# Generous physiological bounds used to mask corrupt data-entry errors to NaN
# (NOT imputed here — SimpleImputer inside CV Pipeline handles NaNs safely).
PHYSIOLOGICAL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "MCV": (40.0, 130.0),
    "MCH": (10.0, 45.0),
    "MCHC": (20.0, 42.0),
    "RDW": (8.0, 35.0),
    "RBC": (1.5, 8.0),
    "Gender": (0.0, 1.0),
}

# Text labels considered non-anemic (class 0).
NON_ANEMIC_STRINGS: Tuple[str, ...] = (
    "0",
    "healthy",
    "normal",
    "non-anemic",
    "nonanemic",
    "non anemic",
    "not anemic",
    "no",
    "negative",
    "false",
)

# Text labels considered explicitly anemic (class 1).
ANEMIC_STRINGS: Tuple[str, ...] = (
    "1",
    "anemic",
    "anemia",
    "anaemic",
    "anaemia",
    "yes",
    "positive",
    "true",
)

# Non-anemia hematological disorders explicitly excluded from binary anemia screening.
EXCLUDED_DIAGNOSES: Tuple[str, ...] = (
    "thrombocytopenia",
    "leukemia",
    "leukemia with thrombocytopenia",
)


def _normalize_key(name: str) -> str:
    """Lowercase and strip non-alphanumeric characters for robust matching."""
    return "".join(ch for ch in str(name).strip().lower() if ch.isalnum())


def _harmonize_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Rename known column aliases to canonical names and drop leakage columns."""
    rename_map: Dict[str, str] = {}
    dropped_leakage: List[str] = []

    alias_to_canonical: Dict[str, str] = {
        alias: canonical
        for canonical, aliases in COLUMN_ALIASES.items()
        for alias in aliases
    }

    for col in df.columns:
        key = _normalize_key(col)
        if key in LEAKAGE_ALIASES:
            dropped_leakage.append(col)
            continue
        if key in alias_to_canonical:
            target = alias_to_canonical[key]
            if target not in rename_map.values():
                rename_map[col] = target

    cleaned = df.drop(columns=dropped_leakage, errors="ignore").rename(columns=rename_map)
    return cleaned, dropped_leakage


def _encode_gender(series: pd.Series) -> pd.Series:
    """Encode Gender/Sex values to numeric 0/1 (NaN preserved for pipeline imputation)."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    mapping = {
        "f": 0.0,
        "female": 0.0,
        "woman": 0.0,
        "0": 0.0,
        "m": 1.0,
        "male": 1.0,
        "man": 1.0,
        "1": 1.0,
    }
    normalized = series.astype(str).str.strip().str.lower()
    return normalized.map(mapping)


def _encode_binary_label(
    series: pd.Series,
    dataset_name: str,
) -> Tuple[pd.Series, Dict[str, int]]:
    """Convert anemia diagnosis labels to 0 (Healthy) / 1 (Anemic).

    Non-anemia hematological disorders listed in ``EXCLUDED_DIAGNOSES`` are mapped
    to ``None`` (dropped explicitly) and counted in the returned audit dictionary.
    """
    excluded_counts: Dict[str, int] = {}

    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce")
        unique_vals = sorted(numeric.dropna().unique().tolist())
        if not set(unique_vals).issubset({0, 1, 0.0, 1.0}):
            raise ValueError(
                f"{dataset_name}: Expected binary numeric label in {{0, 1}}, found {unique_vals}."
            )
        return numeric.astype("Int64"), excluded_counts

    def _map_one(val: object) -> Optional[int]:
        if pd.isna(val):
            return None
        raw_text = str(val).strip()
        text = raw_text.lower()
        if text in {"", "nan", "none", "null"}:
            return None
        if text in EXCLUDED_DIAGNOSES:
            excluded_counts[raw_text] = excluded_counts.get(raw_text, 0) + 1
            return None
        if text in NON_ANEMIC_STRINGS:
            return 0
        if text in ANEMIC_STRINGS or "anemi" in text or "anaemi" in text or "deficienc" in text:
            return 1
        raise ValueError(
            f"{dataset_name}: Unrecognized label value '{val}'. "
            "Add an explicit mapping or exclusion rule before running preprocess.py."
        )

    mapped = series.apply(_map_one)
    return pd.Series(mapped, index=series.index, dtype="Int64"), excluded_counts


def _select_features(
    primary_df: pd.DataFrame,
    external_df: pd.DataFrame,
    requested_features: Optional[List[str]] = None,
) -> List[str]:
    """Select 4-6 common secondary CBC features present in both datasets."""
    if requested_features is not None:
        features = [f.strip() for f in requested_features]
        missing_primary = [f for f in features if f not in primary_df.columns]
        missing_external = [f for f in features if f not in external_df.columns]
        if missing_primary or missing_external:
            raise ValueError(
                f"Requested features missing — primary: {missing_primary}, external: {missing_external}"
            )
    else:
        features = [
            f
            for f in CANONICAL_FEATURE_ORDER
            if f in primary_df.columns and f in external_df.columns
        ]

    if not (MIN_FEATURES <= len(features) <= MAX_FEATURES):
        raise ValueError(
            f"Expected {MIN_FEATURES}-{MAX_FEATURES} common secondary CBC features for "
            f"4-6 qubit quantum kernel, found {len(features)}: {features}. "
            f"Primary columns: {list(primary_df.columns)} | External columns: {list(external_df.columns)}"
        )

    for feat in features:
        assert _normalize_key(feat) not in LEAKAGE_ALIASES, (
            f"LEAKAGE DETECTED: forbidden column '{feat}' appeared in selected features!"
        )
    assert "Hb" not in features and "HCT" not in features, (
        "LEAKAGE DETECTED: 'Hb' or 'HCT' appeared in selected features!"
    )
    return features


def _clean_dataframe(
    df: pd.DataFrame,
    features: List[str],
    dataset_name: str,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Encode features/target, exclude non-anemia disorders, deduplicate, and mask outliers.

    Feature NaNs (including masked corrupt values) are preserved intentionally so
    that median imputation happens strictly inside each CV training fold.
    """
    if "label" not in df.columns:
        raise ValueError(
            f"{dataset_name}: Could not locate target column. Available columns: {list(df.columns)}"
        )

    out = pd.DataFrame(index=df.index)
    for feat in features:
        if feat == "Gender":
            out[feat] = _encode_gender(df[feat])
        else:
            out[feat] = pd.to_numeric(df[feat], errors="coerce")

    labels, excluded_counts = _encode_binary_label(df["label"], dataset_name)
    out["label"] = labels

    raw_rows = len(out)
    out = out.dropna(subset=["label"]).copy()
    out["label"] = out["label"].astype(int)
    dropped_target_total = raw_rows - len(out)
    excluded_total = sum(excluded_counts.values())
    dropped_missing_target = dropped_target_total - excluded_total

    # Deduplicate exact rows BEFORE fold assignment to prevent train-val leakage.
    before_dedup = len(out)
    out = out.drop_duplicates(subset=[*features, "label"], keep="first").copy()
    dropped_duplicates = before_dedup - len(out)

    # Mask physically impossible sensor/entry errors to NaN (imputed inside CV).
    outliers_masked: Dict[str, int] = {}
    for feat in features:
        if feat in PHYSIOLOGICAL_BOUNDS:
            lo, hi = PHYSIOLOGICAL_BOUNDS[feat]
            bad_mask = (out[feat] < lo) | (out[feat] > hi)
            count = int(bad_mask.sum())
            outliers_masked[feat] = count
            if count > 0:
                out.loc[bad_mask, feat] = np.nan

    out = out.reset_index(drop=True)
    out.insert(0, "patient_id", np.arange(len(out), dtype=int))

    # Strict final leakage assertions on feature columns.
    feature_cols = [c for c in out.columns if c not in {"patient_id", "label", "fold"}]
    for col in feature_cols:
        assert _normalize_key(col) not in LEAKAGE_ALIASES, f"Leakage column found: {col}"
    assert "Hb" not in feature_cols and "HCT" not in feature_cols

    audit: Dict[str, object] = {
        "raw_rows": int(raw_rows),
        "dropped_missing_target": int(dropped_missing_target),
        "excluded_non_anemia_diagnoses": excluded_counts,
        "dropped_exact_duplicates": int(dropped_duplicates),
        "outliers_masked_to_nan": outliers_masked,
        "final_rows": int(len(out)),
    }
    return out, audit


def _assign_stratified_folds(df: pd.DataFrame, n_splits: int = N_FOLDS) -> pd.DataFrame:
    """Assign deterministic stratified CV fold indices (0..n_splits-1)."""
    out = df.copy()
    out["fold"] = -1
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    for fold_idx, (_, val_idx) in enumerate(skf.split(out, out["label"])):
        out.loc[val_idx, "fold"] = fold_idx

    assert (out["fold"] >= 0).all(), "Unassigned fold index detected."
    assert sorted(out["fold"].unique().tolist()) == list(range(n_splits))
    return out


def _build_metadata(
    features: List[str],
    primary_df: pd.DataFrame,
    external_df: pd.DataFrame,
    dropped_primary_leakage: List[str],
    dropped_external_leakage: List[str],
    primary_audit: Dict[str, object],
    external_audit: Dict[str, object],
) -> Dict[str, object]:
    """Build feature_metadata.json payload for downstream scripts and Streamlit UI."""
    feature_info: Dict[str, Dict[str, object]] = {}
    for feat in features:
        p_series = primary_df[feat].dropna()
        e_series = external_df[feat].dropna()
        data_min = (
            float(min(p_series.min(), e_series.min()))
            if not p_series.empty and not e_series.empty
            else None
        )
        data_max = (
            float(max(p_series.max(), e_series.max()))
            if not p_series.empty and not e_series.empty
            else None
        )
        default_min, default_max = PHYSIOLOGICAL_BOUNDS.get(feat, (0.0, 100.0))

        feature_info[feat] = {
            "unit": FEATURE_UNITS.get(feat, ""),
            "primary_min": round(float(p_series.min()), 4) if not p_series.empty else None,
            "primary_max": round(float(p_series.max()), 4) if not p_series.empty else None,
            "primary_median": round(float(p_series.median()), 4) if not p_series.empty else None,
            "external_median": round(float(e_series.median()), 4) if not e_series.empty else None,
            "primary_missing_count": int(primary_df[feat].isna().sum()),
            "external_missing_count": int(external_df[feat].isna().sum()),
            "ui_min": round(
                float(min(default_min, data_min) if data_min is not None else default_min), 4
            ),
            "ui_max": round(
                float(max(default_max, data_max) if data_max is not None else default_max), 4
            ),
        }

    return {
        "feature_order": features,
        "n_features": len(features),
        "n_folds": N_FOLDS,
        "random_state": RANDOM_STATE,
        "physiological_bounds": {
            feat: list(PHYSIOLOGICAL_BOUNDS[feat])
            for feat in features
            if feat in PHYSIOLOGICAL_BOUNDS
        },
        "leakage_columns_dropped": {
            "primary": dropped_primary_leakage,
            "external": dropped_external_leakage,
        },
        "primary_summary": {
            **primary_audit,
            "class_counts": {
                str(k): int(v) for k, v in primary_df["label"].value_counts().sort_index().items()
            },
            "fold_counts": {
                str(k): int(v) for k, v in primary_df["fold"].value_counts().sort_index().items()
            },
        },
        "external_summary": {
            **external_audit,
            "class_counts": {
                str(k): int(v) for k, v in external_df["label"].value_counts().sort_index().items()
            },
        },
        "features": feature_info,
    }


def verify_handoff_schema(
    primary_df: pd.DataFrame,
    external_df: pd.DataFrame,
    features: List[str],
) -> None:
    """Strictly validate Handoff #1 CSV schemas before exporting."""
    expected_primary_cols = ["patient_id", *features, "label", "fold"]
    expected_external_cols = ["patient_id", *features, "label"]

    assert list(primary_df.columns) == expected_primary_cols, (
        f"Primary schema mismatch: {list(primary_df.columns)} != {expected_primary_cols}"
    )
    assert list(external_df.columns) == expected_external_cols, (
        f"External schema mismatch: {list(external_df.columns)} != {expected_external_cols}"
    )
    assert set(primary_df["label"].unique()).issubset({0, 1})
    assert set(external_df["label"].unique()).issubset({0, 1})
    assert sorted(primary_df["fold"].unique().tolist()) == list(range(N_FOLDS))
    assert not primary_df["patient_id"].duplicated().any()
    assert not external_df["patient_id"].duplicated().any()
    assert not primary_df.duplicated(subset=[*features, "label"]).any(), (
        "Duplicate feature/label rows detected in primary_clean.csv!"
    )
    for col in features:
        assert _normalize_key(col) not in LEAKAGE_ALIASES


def run_preprocessing(
    primary_path: Path,
    external_path: Path,
    output_dir: Path,
    requested_features: Optional[List[str]] = None,
) -> None:
    """Execute full Phase 1 preprocessing pipeline and export Handoff #1 artifacts."""
    if not primary_path.exists():
        raise FileNotFoundError(
            f"Primary raw dataset not found: {primary_path}. "
            "Place the unmodified CSV in data/raw/primary_cbc_raw.csv."
        )
    if not external_path.exists():
        raise FileNotFoundError(
            f"External raw dataset not found: {external_path}. "
            "Place the unmodified CSV in data/raw/external_cbc_raw.csv."
        )

    raw_primary = pd.read_csv(primary_path)
    raw_external = pd.read_csv(external_path)

    harm_primary, dropped_p_leak = _harmonize_columns(raw_primary)
    harm_external, dropped_e_leak = _harmonize_columns(raw_external)

    features = _select_features(harm_primary, harm_external, requested_features)

    primary_clean, primary_audit = _clean_dataframe(harm_primary, features, "primary")
    external_clean, external_audit = _clean_dataframe(harm_external, features, "external")
    primary_clean = _assign_stratified_folds(primary_clean, n_splits=N_FOLDS)

    verify_handoff_schema(primary_clean, external_clean, features)

    metadata = _build_metadata(
        features=features,
        primary_df=primary_clean,
        external_df=external_clean,
        dropped_primary_leakage=dropped_p_leak,
        dropped_external_leakage=dropped_e_leak,
        primary_audit=primary_audit,
        external_audit=external_audit,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    primary_out = output_dir / "primary_clean.csv"
    external_out = output_dir / "external_clean.csv"
    metadata_out = output_dir / "feature_metadata.json"

    primary_clean.to_csv(primary_out, index=False)
    external_clean.to_csv(external_out, index=False)
    metadata_out.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"[OK] Selected {len(features)} leakage-free features: {features}")
    print(f"[OK] Dropped leakage columns — primary: {dropped_p_leak}, external: {dropped_e_leak}")
    print(
        f"[OK] Primary: {primary_audit['raw_rows']} raw -> {len(primary_clean)} clean "
        f"(excluded non-anemia: {sum(primary_audit['excluded_non_anemia_diagnoses'].values())}, "
        f"deduped: {primary_audit['dropped_exact_duplicates']}, "
        f"outliers->NaN: {primary_audit['outliers_masked_to_nan']})"
    )
    print(
        f"[OK] External: {external_audit['raw_rows']} raw -> {len(external_clean)} clean "
        f"(deduped: {external_audit['dropped_exact_duplicates']}, "
        f"outliers->NaN: {external_audit['outliers_masked_to_nan']})"
    )
    print(f"[OK] Saved {primary_out}, {external_out}, {metadata_out}")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Clean primary & external CBC datasets with strict leakage control."
    )
    parser.add_argument(
        "--primary",
        type=Path,
        default=project_root / "data" / "raw" / "primary_cbc_raw.csv",
        help="Path to raw primary CBC CSV (default: data/raw/primary_cbc_raw.csv)",
    )
    parser.add_argument(
        "--external",
        type=Path,
        default=project_root / "data" / "raw" / "external_cbc_raw.csv",
        help="Path to raw external CBC CSV (default: data/raw/external_cbc_raw.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "data" / "processed",
        help="Output directory for Handoff #1 artifacts (default: data/processed)",
    )
    parser.add_argument(
        "--features",
        nargs="+",
        default=None,
        help="Optional explicit list of 4-6 canonical feature names to keep.",
    )
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    try:
        run_preprocessing(
            primary_path=args.primary,
            external_path=args.external,
            output_dir=args.output_dir,
            requested_features=args.features,
        )
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
