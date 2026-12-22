"""Streamlit Clinical Screening Demo (Phase 3).

Interactive, publication-grade web application for:
  "Uncertainty-Aware Quantum Kernel Learning for Robust Anemia Screening
   from Hematological Biomarkers"

Loads:
  - data/processed/feature_metadata.json
  - results/models/{rf,xgb,svm_rbf,quantum}_model.pkl
  - results/metrics/conformal_thresholds.json
  - results/metrics/{summary_metrics,external_summary_metrics}.csv
  - results/figures/fig{1..5}_*.png

Note:
  If PennyLane is not installed in the active environment, quantum kernel
  inference seamlessly uses an exact pure-NumPy statevector implementation
  of the same H-RZ-ZZ feature map (verified against saved train_encodings).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_META_PATH = PROJECT_ROOT / "data" / "processed" / "feature_metadata.json"
MODELS_DIR = PROJECT_ROOT / "results" / "models"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

MODEL_REGISTRY: Dict[str, Dict[str, str]] = {
    "quantum_svm": {
        "label": "Quantum Kernel SVM (4-Qubit)",
        "file": "quantum_model.pkl",
        "short": "QK-SVM",
        "type": "quantum",
    },
    "svm_rbf": {
        "label": "RBF-SVM (Classical Kernel)",
        "file": "svm_rbf_model.pkl",
        "short": "RBF-SVM",
        "type": "classical",
    },
    "xgb": {
        "label": "XGBoost Classifier",
        "file": "xgb_model.pkl",
        "short": "XGB",
        "type": "classical",
    },
    "rf": {
        "label": "Random Forest Classifier",
        "file": "rf_model.pkl",
        "short": "RF",
        "type": "classical",
    },
}

NORMAL_REFERENCE_RANGES: Dict[str, Tuple[float, float]] = {
    "MCV": (80.0, 100.0),
    "MCH": (27.0, 33.0),
    "MCHC": (32.0, 36.0),
    "RBC": (4.2, 5.9),
}

PATIENT_PRESETS: Dict[str, Optional[Dict[str, float]]] = {
    "Custom Input": None,
    "Healthy Reference Profile": {"MCV": 86.0, "MCH": 29.0, "MCHC": 33.5, "RBC": 4.95},
    "Microcytic Hypochromic (High Risk)": {"MCV": 71.0, "MCH": 21.5, "MCHC": 29.4, "RBC": 3.85},
    "Borderline / Ambiguous Case": {"MCV": 84.7, "MCH": 27.2, "MCHC": 32.1, "RBC": 4.85},
}

# ---------------------------------------------------------------------------
# Pure-NumPy fallback for the exact PennyLane H-RZ-ZZ feature map
# ---------------------------------------------------------------------------


def _entanglement_pairs(n_qubits: int, entanglement: str) -> List[Tuple[int, int]]:
    pairs = [(i, i + 1) for i in range(n_qubits - 1)]
    if entanglement == "ring" and n_qubits > 2:
        pairs.append((n_qubits - 1, 0))
    return pairs


def _apply_hadamard(state: np.ndarray, wire: int, n_qubits: int) -> np.ndarray:
    shape = (2,) * n_qubits
    s = state.reshape(shape)
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    idx0 = [slice(None)] * n_qubits
    idx1 = [slice(None)] * n_qubits
    idx0[wire] = 0
    idx1[wire] = 1
    a = s[tuple(idx0)].copy()
    b = s[tuple(idx1)].copy()
    s[tuple(idx0)] = (a + b) * inv_sqrt2
    s[tuple(idx1)] = (a - b) * inv_sqrt2
    return s.reshape(-1)


def _apply_rz(state: np.ndarray, wire: int, angle: float, n_qubits: int) -> np.ndarray:
    # PennyLane RZ(theta) = diag(exp(-i*theta/2), exp(+i*theta/2))
    shape = (2,) * n_qubits
    s = state.reshape(shape)
    idx0 = [slice(None)] * n_qubits
    idx1 = [slice(None)] * n_qubits
    idx0[wire] = 0
    idx1[wire] = 1
    s[tuple(idx0)] *= np.exp(-0.5j * angle)
    s[tuple(idx1)] *= np.exp(0.5j * angle)
    return s.reshape(-1)


def _apply_cnot(state: np.ndarray, control: int, target: int, n_qubits: int) -> np.ndarray:
    shape = (2,) * n_qubits
    s = state.reshape(shape)
    idx0 = [slice(None)] * n_qubits
    idx1 = [slice(None)] * n_qubits
    idx0[control], idx0[target] = 1, 0
    idx1[control], idx1[target] = 1, 1
    tmp = s[tuple(idx0)].copy()
    s[tuple(idx0)] = s[tuple(idx1)]
    s[tuple(idx1)] = tmp
    return s.reshape(-1)


def _zz_statevector_numpy(x: np.ndarray, cfg: Dict[str, Any]) -> np.ndarray:
    """Exact statevector matching src.quantum_kernel._apply_zz_feature_map."""
    n_qubits = int(cfg["n_qubits"])
    reps = int(cfg.get("reps", 2))
    feature_map = str(cfg.get("feature_map", "zz_bandwidth"))
    bandwidth = float(cfg.get("bandwidth", 0.2))
    entanglement = str(cfg.get("entanglement", "ring"))
    pairs = _entanglement_pairs(n_qubits, entanglement)

    state = np.zeros(1 << n_qubits, dtype=np.complex128)
    state[0] = 1.0

    for _ in range(reps):
        for w in range(n_qubits):
            xw = float(x[w])
            theta = 2.0 * bandwidth * xw if feature_map == "zz_bandwidth" else 2.0 * xw
            state = _apply_hadamard(state, w, n_qubits)
            state = _apply_rz(state, w, theta, n_qubits)
        for i, j in pairs:
            xi, xj = float(x[i]), float(x[j])
            if feature_map == "zz_bandwidth":
                phi_ij = 2.0 * (bandwidth * xi) * (bandwidth * xj)
            else:
                phi_ij = 2.0 * (np.pi - xi) * (np.pi - xj)
            state = _apply_cnot(state, i, j, n_qubits)
            state = _apply_rz(state, j, phi_ij, n_qubits)
            state = _apply_cnot(state, i, j, n_qubits)

    return state


def predict_quantum_bundle(bundle: Dict[str, Any], x_df: pd.DataFrame) -> Tuple[float, str]:
    """Predict P(anemic) using PennyLane if available, else exact NumPy statevector."""
    try:
        from src.quantum_kernel import predict_proba_from_bundle

        prob = float(predict_proba_from_bundle(bundle, x_df)[0])
        return prob, "PennyLane"
    except ImportError:
        feature_names: List[str] = list(bundle["feature_names"])
        X_arr = x_df[feature_names].to_numpy(dtype=np.float64)
        imputer = bundle.get("imputer")
        if imputer is not None and hasattr(imputer, "statistics_"):
            stats = np.asarray(imputer.statistics_, dtype=np.float64)
            X_imp = np.where(np.isnan(X_arr), stats, X_arr)
        else:
            X_imp = X_arr
        std_scaler = bundle["std_scaler"]
        if hasattr(std_scaler, "mean_") and hasattr(std_scaler, "scale_"):
            X_std = (X_imp - np.asarray(std_scaler.mean_, dtype=np.float64)) / np.asarray(
                std_scaler.scale_, dtype=np.float64
            )
        else:
            X_std = std_scaler.transform(X_imp)
        angle_scaler = bundle.get("angle_scaler")
        if angle_scaler is not None:
            if hasattr(angle_scaler, "scale_") and hasattr(angle_scaler, "min_"):
                X_ang = X_std * np.asarray(angle_scaler.scale_, dtype=np.float64) + np.asarray(
                    angle_scaler.min_, dtype=np.float64
                )
            else:
                X_ang = angle_scaler.transform(X_std)
        else:
            X_ang = X_std

        cfg = bundle["config"]
        e_new = _zz_statevector_numpy(X_ang[0], cfg)[None, :]
        e_train = np.asarray(bundle["train_encodings"], dtype=np.complex128)
        if float(cfg.get("noise_prob", 0.0)) > 0.0:
            k_new = np.clip(np.real(e_new @ e_train.conj().T), 0.0, 1.0)
        else:
            k_new = np.clip(np.abs(e_new @ e_train.conj().T) ** 2, 0.0, 1.0)
        prob = float(bundle["svc"].predict_proba(k_new)[0, 1])
        return prob, "Exact NumPy ZZ-Statevector"


def conformal_decision(prob_anemic: float, q_hat: float) -> Dict[str, Any]:
    """Split-Conformal LAC prediction set using nonconformity score 1 - P(y | x)."""
    p1 = float(np.clip(prob_anemic, 0.0, 1.0))
    p0 = 1.0 - p1
    pred_set: List[int] = []
    if (1.0 - p0) <= q_hat:
        pred_set.append(0)
    if (1.0 - p1) <= q_hat:
        pred_set.append(1)

    if pred_set == [0]:
        return {
            "prediction_set": "{0}",
            "score_0": 1.0 - p0,
            "score_1": 1.0 - p1,
            "tier": "low",
            "title": "Low Risk — Non-Anemic",
            "action": "Continue routine screening",
            "message": (
                "Conformal prediction set is uniquely {0} at the selected risk tolerance. "
                "Secondary CBC indices are consistent with a non-anemic profile."
            ),
        }
    if pred_set == [1]:
        return {
            "prediction_set": "{1}",
            "score_0": 1.0 - p0,
            "score_1": 1.0 - p1,
            "tier": "high",
            "title": "High Risk — Likely Anemic",
            "action": "Prioritize confirmatory Hb test",
            "message": (
                "Conformal prediction set is uniquely {1} at the selected risk tolerance. "
                "Recommend prompt clinical follow-up and confirmatory Hemoglobin measurement."
            ),
        }
    set_str = "{0, 1}" if pred_set == [0, 1] else "∅ (Empty)"
    return {
        "prediction_set": set_str,
        "score_0": 1.0 - p0,
        "score_1": 1.0 - p1,
        "tier": "abstain",
        "title": "ABSTAIN / REFER TO LAB",
        "action": "Refer for confirmatory Hb lab test",
        "message": (
            f"Conformal prediction set is {set_str}, indicating insufficient certainty "
            "or atypical/shifted CBC indices. Defer automated triage and order a confirmatory Hemoglobin test."
        ),
    }


# ---------------------------------------------------------------------------
# Cached resource loaders
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def load_json(path_str: str) -> Dict[str, Any]:
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_csv(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


@st.cache_resource(show_spinner=False)
def load_all_models() -> Dict[str, Any]:
    loaded: Dict[str, Any] = {}
    for key, info in MODEL_REGISTRY.items():
        path = MODELS_DIR / info["file"]
        if path.exists():
            loaded[key] = joblib.load(path)
    return loaded


def predict_for_model(
    model_key: str,
    model_obj: Any,
    x_df: pd.DataFrame,
) -> Tuple[float, str]:
    if model_key == "quantum_svm":
        return predict_quantum_bundle(model_obj, x_df)
    prob = float(model_obj.predict_proba(x_df)[0, 1])
    return prob, "scikit-learn Pipeline"


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------


def make_risk_gauge(prob: float, q_hat: float, title: str) -> go.Figure:
    low_cut = max(0.0, min(1.0, 1.0 - q_hat))
    high_cut = max(0.0, min(1.0, q_hat))
    bar_color = "#0F766E" if prob < 0.5 else "#B91C1C"

    steps = []
    if high_cut < low_cut:
        # Ambiguous zone [high_cut, low_cut]
        steps = [
            {"range": [0, high_cut * 100], "color": "#DCFCE7"},
            {"range": [high_cut * 100, low_cut * 100], "color": "#FEF3C7"},
            {"range": [low_cut * 100, 100], "color": "#FEE2E2"},
        ]
    else:
        steps = [
            {"range": [0, low_cut * 100], "color": "#DCFCE7"},
            {"range": [low_cut * 100, high_cut * 100], "color": "#FDE68A"},
            {"range": [high_cut * 100, 100], "color": "#FEE2E2"},
        ]

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob * 100.0,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 40, "color": "#0F172A"}},
            title={"text": f"Predicted Anemia Risk — {title}", "font": {"size": 15, "color": "#334155"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748B"},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "white",
                "borderwidth": 1,
                "bordercolor": "#E2E8F0",
                "steps": steps,
                "threshold": {
                    "line": {"color": "#0F172A", "width": 3},
                    "thickness": 0.85,
                    "value": prob * 100.0,
                },
            },
        )
    )
    fig.update_layout(
        height=290,
        margin=dict(l=32, r=36, t=54, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif"),
    )
    return fig


def make_biomarker_profile_chart(
    values: Dict[str, float],
    meta: Dict[str, Any],
) -> go.Figure:
    features = meta["feature_order"]
    pct_positions: List[float] = []
    med_positions: List[float] = []
    hover_texts: List[str] = []
    labels: List[str] = []
    annotations: List[Dict[str, Any]] = []

    for feat in features:
        info = meta["features"][feat]
        lo, hi = float(info["primary_min"]), float(info["primary_max"])
        span = max(hi - lo, 1e-6)
        val = values[feat]
        med = float(info["primary_median"])
        pct_positions.append(float(np.clip((val - lo) / span * 100.0, 0.0, 100.0)))
        med_positions.append(float(np.clip((med - lo) / span * 100.0, 0.0, 100.0)))
        unit = info.get("unit", "")
        labels.append(f"{feat} ({unit})")
        hover_texts.append(
            f"<b>{feat}</b><br>Patient: {val:.2f} {unit}<br>"
            f"Primary Median: {med:.2f} {unit}<br>Observed Range: [{lo:.1f}, {hi:.1f}] {unit}"
        )
        annotations.append(
            dict(
                x=103,
                y=f"{feat} ({unit})",
                text=f"<b>{val:.2f}</b>",
                showarrow=False,
                xanchor="left",
                yanchor="middle",
                font=dict(size=12, color="#0F172A"),
            )
        )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=labels,
            x=pct_positions,
            orientation="h",
            width=0.52,
            marker=dict(color="#0072B2", line=dict(color="#0369A1", width=0.5)),
            hovertext=hover_texts,
            hoverinfo="text",
            name="Patient Position",
        )
    )
    fig.add_trace(
        go.Scatter(
            y=labels,
            x=med_positions,
            mode="markers",
            marker=dict(color="#0F172A", size=14, symbol="line-ns-open", line=dict(width=3)),
            name="Primary Cohort Median",
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        title=dict(
            text="Biomarker Position vs. Primary Training Cohort Range",
            x=0.0,
            xanchor="left",
            y=0.95,
            font=dict(size=14, color="#0F172A"),
        ),
        xaxis=dict(
            title="Normalized Cohort Position (%)",
            range=[0, 118],
            fixedrange=True,
            dtick=25,
            tickvals=[0, 25, 50, 75, 100],
            gridcolor="#E2E8F0",
            zeroline=False,
        ),
        yaxis=dict(autorange="reversed", fixedrange=True),
        annotations=annotations,
        height=290,
        margin=dict(l=16, r=24, t=54, b=66),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.30,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#F8FAFC",
        font=dict(family="Inter, Segoe UI, sans-serif", size=12),
    )
    return fig


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.4rem; padding-bottom: 2.2rem; max-width: 1280px; }
        .hero-card {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A5F 100%);
            color: #FFFFFF;
            padding: 1.4rem 1.8rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
        }
        .hero-title { font-size: 1.55rem; font-weight: 700; margin: 0 0 0.35rem 0; line-height: 1.25; }
        .hero-sub { font-size: 0.94rem; color: #CBD5E1; margin: 0 0 0.85rem 0; }
        .pill-row { display: flex; flex-wrap: wrap; gap: 0.5rem; }
        .pill {
            display: inline-block;
            padding: 0.22rem 0.7rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            background: rgba(255, 255, 255, 0.14);
            color: #E2E8F0;
            border: 1px solid rgba(255, 255, 255, 0.22);
        }
        .decision-banner {
            padding: 1.05rem 1.35rem;
            border-radius: 12px;
            margin-bottom: 1rem;
            border-left: 6px solid;
        }
        .decision-low { background: #ECFDF5; border-color: #059669; color: #064E3B; }
        .decision-high { background: #FEF2F2; border-color: #DC2626; color: #7F1D1D; }
        .decision-abstain { background: #FFFBEB; border-color: #D97706; color: #78350F; }
        .decision-title { font-size: 1.2rem; font-weight: 700; margin: 0 0 0.25rem 0; }
        .decision-body { font-size: 0.92rem; margin: 0; }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .kpi-label { font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.04em; color: #64748B; font-weight: 600; }
        .kpi-value { font-size: 1.32rem; font-weight: 700; color: #0F172A; margin-top: 0.2rem; }
        .disclaimer-box {
            background: #F1F5F9;
            border: 1px solid #CBD5E1;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            font-size: 0.86rem;
            color: #334155;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="Uncertainty-Aware Quantum Anemia Screening",
        page_icon="🩸",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    # Validate required artifacts upfront
    thresholds_path = METRICS_DIR / "conformal_thresholds.json"
    if not DATA_META_PATH.exists() or not thresholds_path.exists():
        st.error(
            "Required Handoff artifacts are missing. Ensure `data/processed/feature_metadata.json` "
            "and `results/metrics/conformal_thresholds.json` exist."
        )
        st.stop()

    meta = load_json(str(DATA_META_PATH))
    thresholds = load_json(str(thresholds_path))
    models = load_all_models()
    features: List[str] = list(meta["feature_order"])

    # Header banner
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">Uncertainty-Aware Quantum Kernel Learning for Anemia Screening</div>
            <div class="hero-sub">
                Leakage-free clinical decision-support prototype using secondary CBC biomarkers and Split-Conformal abstention.
            </div>
            <div class="pill-row">
                <span class="pill">Hb &amp; HCT Excluded (Zero Label Leakage)</span>
                <span class="pill">4-Qubit ZZ Quantum Kernel SVM</span>
                <span class="pill">Split-Conformal Safety Layer</span>
                <span class="pill">External OOD Cohort Validated (n = 972)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar controls
    with st.sidebar:
        st.header("Screening Controls")

        model_keys = [k for k in MODEL_REGISTRY if k in models]
        if not model_keys:
            st.error("No trained model files found in `results/models/`.")
            st.stop()

        selected_key = st.selectbox(
            "Primary Inference Model",
            options=model_keys,
            format_func=lambda k: MODEL_REGISTRY[k]["label"],
            index=0,
        )

        alpha_str = st.select_slider(
            "Conformal Risk Tolerance (α)",
            options=["0.05", "0.10"],
            value="0.10",
            help="Target error rate α: lower α enforces higher coverage and more conservative referrals.",
        )
        alpha_key = f"alpha_{alpha_str}"
        st.caption(
            f"Target finite-sample coverage: **{(1.0 - float(alpha_str)) * 100:.0f}%** "
            f"(calibrated on primary cohort, `n = {meta['primary_summary']['final_rows']}`)"
        )

        st.divider()
        st.subheader("Patient CBC Biomarkers")
        preset_name = st.selectbox("Quick Preset Profile", options=list(PATIENT_PRESETS.keys()))
        preset_vals = PATIENT_PRESETS[preset_name]

        patient_inputs: Dict[str, float] = {}
        for feat in features:
            f_info = meta["features"][feat]
            lo = float(f_info["ui_min"])
            hi = float(f_info["ui_max"])
            default_val = (
                float(preset_vals[feat])
                if preset_vals is not None and feat in preset_vals
                else float(f_info["primary_median"])
            )
            default_val = max(lo, min(hi, default_val))
            unit = f_info.get("unit", "")
            norm_lo, norm_hi = NORMAL_REFERENCE_RANGES.get(feat, (lo, hi))
            patient_inputs[feat] = st.slider(
                label=f"{feat} ({unit})",
                min_value=lo,
                max_value=hi,
                value=round(default_val, 2),
                step=0.1,
                help=f"Typical healthy adult reference range: {norm_lo:g}–{norm_hi:g} {unit}",
            )
            st.caption(f"Healthy ref: `{norm_lo:g}–{norm_hi:g} {unit}`")

        st.divider()
        st.caption(
            "**Note:** Direct diagnostic indicators (`Hb`, `HGB`, `HCT`, `PCV`) are strictly excluded "
            "from model inputs."
        )

    x_df = pd.DataFrame([patient_inputs], columns=features)

    tab_screen, tab_bench, tab_audit = st.tabs(
        ["Clinical Screening", "Benchmarks & IEEE Figures", "Methodology & Leakage Audit"]
    )

    # -----------------------------------------------------------------------
    # Tab 1: Live Clinical Screening
    # -----------------------------------------------------------------------
    with tab_screen:
        prob, backend_label = predict_for_model(selected_key, models[selected_key], x_df)
        q_hat = float(thresholds[alpha_key][selected_key])
        decision = conformal_decision(prob, q_hat)

        ood_features = []
        for feat in features:
            f_info = meta["features"][feat]
            p_lo, p_hi = float(f_info["primary_min"]), float(f_info["primary_max"])
            if patient_inputs[feat] < p_lo or patient_inputs[feat] > p_hi:
                ood_features.append(f"{feat}={patient_inputs[feat]:.1f} (train: {p_lo:.1f}–{p_hi:.1f})")

        if ood_features:
            st.warning(
                "**Extreme Out-of-Distribution Input Detected:** "
                + ", ".join(ood_features)
                + ". Values far outside the training cohort can cause quantum `RZ/ZZ` phase wrapping "
                "and unreliable probabilities—always confirm with a laboratory Hemoglobin test."
            )

        banner_cls = f"decision-{decision['tier']}"
        st.markdown(
            f"""
            <div class="decision-banner {banner_cls}">
                <div class="decision-title">{decision['title']}</div>
                <p class="decision-body">
                    <strong>Recommended Action:</strong> {decision['action']} &nbsp;|&nbsp;
                    {decision['message']}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # KPI strip
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(
                f"""<div class="kpi-card">
                    <div class="kpi-label">P(Anemic | x)</div>
                    <div class="kpi-value">{prob * 100:.1f}%</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                f"""<div class="kpi-card">
                    <div class="kpi-label">Prediction Set C(x)</div>
                    <div class="kpi-value">{decision['prediction_set']}</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                f"""<div class="kpi-card">
                    <div class="kpi-label">Conformal Threshold q̂</div>
                    <div class="kpi-value">{q_hat:.3f}</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with k4:
            st.markdown(
                f"""<div class="kpi-card">
                    <div class="kpi-label">Inference Backend</div>
                    <div class="kpi-value" style="font-size:1.0rem;padding-top:0.32rem;">{backend_label}</div>
                </div>""",
                unsafe_allow_html=True,
            )

        st.write("")
        col_left, col_right = st.columns([1.0, 1.2], gap="large")
        with col_left:
            st.plotly_chart(
                make_risk_gauge(prob, q_hat, MODEL_REGISTRY[selected_key]["short"]),
                width="stretch",
                config={"displayModeBar": False},
            )
        with col_right:
            st.plotly_chart(
                make_biomarker_profile_chart(patient_inputs, meta),
                width="stretch",
                config={"displayModeBar": False},
            )

        st.subheader("Multi-Model Consensus (All 4 Models)")
        consensus_rows: List[Dict[str, str]] = []
        for mk in model_keys:
            mp, _ = predict_for_model(mk, models[mk], x_df)
            mq = float(thresholds[alpha_key][mk])
            md = conformal_decision(mp, mq)
            consensus_rows.append(
                {
                    "Model": MODEL_REGISTRY[mk]["label"],
                    "P(Anemic)": f"{mp * 100:.1f}%",
                    "q̂ (α=" + alpha_str + ")": f"{mq:.3f}",
                    "1 − P(0)": f"{md['score_0']:.3f}",
                    "1 − P(1)": f"{md['score_1']:.3f}",
                    "Set C(x)": md["prediction_set"],
                    "Clinical Decision": md["title"],
                }
            )
        st.dataframe(pd.DataFrame(consensus_rows), width="stretch", hide_index=True)

        st.markdown(
            """
            <div class="disclaimer-box">
                <strong>Research Prototype Disclaimer:</strong> This screening tool is intended solely for
                academic research and conference demonstration. It does not constitute a medical diagnosis
                and must not replace confirmatory laboratory Hemoglobin testing or clinical judgment.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # -----------------------------------------------------------------------
    # Tab 2: Benchmarks & IEEE Figures
    # -----------------------------------------------------------------------
    with tab_bench:
        st.subheader("Primary Cohort — 5-Fold Nested OOF (n = 722, α = 0.10)")
        sum_path = METRICS_DIR / "summary_metrics.csv"
        if sum_path.exists():
            sdf = load_csv(str(sum_path))
            display_cols = {
                "model": "Model",
                "roc_auc": "AUROC",
                "pr_auc": "AUPRC",
                "f1": "F1-Score",
                "sensitivity": "Sensitivity",
                "specificity": "Specificity",
                "brier": "Brier",
                "ece": "ECE",
                "empirical_coverage": "OOF Coverage",
                "referral_rate": "Referral Rate",
                "selective_accuracy": "Selective Acc.",
                "selective_specificity": "Selective Spec.",
            }
            avail = [c for c in display_cols if c in sdf.columns]
            st.dataframe(
                sdf[avail].rename(columns=display_cols).style.format(
                    {v: "{:.4f}" for k, v in display_cols.items() if k in avail and k != "model"}
                ),
                width="stretch",
                hide_index=True,
            )

        st.subheader("External OOD Validation Cohort (n = 972, MCHC Shift 31.1 → 35.7 g/dL)")
        ext_path = METRICS_DIR / "external_summary_metrics.csv"
        if ext_path.exists():
            edf = load_csv(str(ext_path))
            ext_cols = {
                "model": "Model",
                "roc_auc": "AUROC",
                "pr_auc": "AUPRC",
                "f1": "F1-Score",
                "sensitivity": "Sensitivity",
                "specificity": "Specificity",
                "brier": "Brier",
                "ece": "ECE",
                "empirical_coverage": "Ext. Coverage",
                "referral_rate": "Referral Rate",
                "selective_accuracy": "Selective Acc.",
            }
            avail_e = [c for c in ext_cols if c in edf.columns]
            st.dataframe(
                edf[avail_e].rename(columns=ext_cols).style.format(
                    {v: "{:.4f}" for k, v in ext_cols.items() if k in avail_e and k != "model"}
                ),
                width="stretch",
                hide_index=True,
            )

        st.divider()
        st.subheader("Publication-Grade IEEE Figures (300 DPI)")
        fig_specs = [
            ("fig1_roc_curves.png", "Fig. 1 — Primary 5-Fold OOF ROC Curves"),
            ("fig5_external_roc.png", "Fig. 5 — External OOD Validation ROC Curves"),
            ("fig2_reliability_ece.png", "Fig. 2 — Reliability Diagrams & Expected Calibration Error (ECE)"),
            ("fig3_coverage_referral.png", "Fig. 3 — Split-Conformal Coverage vs. Referral Rate"),
            ("fig4_nisq_robustness.png", "Fig. 4 — Quantum Kernel Finite-Shot & Depolarizing Noise Robustness"),
        ]
        for idx in range(0, 4, 2):
            c1, c2 = st.columns(2)
            for col, (fname, caption) in zip((c1, c2), fig_specs[idx : idx + 2]):
                fpath = FIGURES_DIR / fname
                with col:
                    if fpath.exists():
                        st.image(str(fpath), caption=caption, width="stretch")
                    else:
                        st.info(f"Missing figure: `{fname}`")

        last_fname, last_caption = fig_specs[4]
        last_path = FIGURES_DIR / last_fname
        if last_path.exists():
            _, mid, _ = st.columns([0.15, 0.7, 0.15])
            with mid:
                st.image(str(last_path), caption=last_caption, width="stretch")

    # -----------------------------------------------------------------------
    # Tab 3: Methodology & Leakage Audit
    # -----------------------------------------------------------------------
    with tab_audit:
        st.subheader("Strict Target-Leakage & Cohort Audit")
        p_sum = meta["primary_summary"]
        e_sum = meta["external_summary"]
        leak = meta["leakage_columns_dropped"]

        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Leakage Columns Dropped", f"{len(leak['primary']) + len(leak['external'])}")
        a2.metric("Primary Clean Rows", f"{p_sum['final_rows']} (from {p_sum['raw_rows']})")
        a3.metric("Duplicates Removed (Primary)", f"{p_sum['dropped_exact_duplicates']}")
        a4.metric("External Clean Rows", f"{e_sum['final_rows']} (from {e_sum['raw_rows']})")

        st.markdown(
            f"""
            - **Forbidden diagnostic columns dropped immediately:** Primary `{leak['primary']}`, External `{leak['external']}`.
            - **Selected 4-qubit secondary CBC features:** `{', '.join(meta['feature_order'])}`.
            - **Non-anemia disorders excluded from primary cohort:** `{p_sum['excluded_non_anemia_diagnoses']}`.
            - **Zero pre-CV imputation leakage:** Physically impossible entries were masked to `NaN` and imputed with `SimpleImputer(strategy="median")` strictly inside each training fold.
            - **Exact cross-validation alignment:** All classical and quantum models evaluated on identical `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` outer folds.
            - **Inter-lab domain shift:** Primary median `MCHC` is **{meta['features']['MCHC']['primary_median']} g/dL** vs. External **{meta['features']['MCHC']['external_median']} g/dL**.
            """
        )

        q_metrics_path = METRICS_DIR / "quantum_metrics.json"
        if q_metrics_path.exists():
            qm = load_json(str(q_metrics_path))
            st.subheader("Quantum Kernel Configuration")
            st.json(qm.get("config", qm.get("final_config", qm)), expanded=False)

        with st.expander("View Full feature_metadata.json"):
            st.json(meta)


if __name__ == "__main__":
    main()
