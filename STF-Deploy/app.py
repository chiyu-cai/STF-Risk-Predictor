import json
from pathlib import Path
from typing import Optional

import numpy as np
import streamlit as st


# ============================================================
# 1. Page configuration & model constants
# ============================================================
st.set_page_config(
    page_title="Low STF Radiomics Predictor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Training-cohort Youden optimal probability cutoff (%) from Table S6 (0.433).
# Change to 50.0 if you prefer the default 50% classification threshold.
MODEL_CUTOFF_PROB = 43.3

# Exact 8 radiomics features expected by rf_model.json (in training column order)
FEATURE_SPECS = [
    (
        "exponential_ngtdm_Busyness",
        "exp_ngtdm_Busyness",
        "Z-score standardized PyRadiomics feature: exponential_ngtdm_Busyness",
    ),
    (
        "logarithm_glcm_ClusterShade",
        "log_glcm_ClusterShade",
        "Z-score standardized PyRadiomics feature: logarithm_glcm_ClusterShade",
    ),
    (
        "logarithm_glcm_DifferenceAverage",
        "log_glcm_DifferenceAverage",
        "Z-score standardized PyRadiomics feature: logarithm_glcm_DifferenceAverage",
    ),
    (
        "square_glcm_Imc1",
        "square_glcm_Imc1",
        "Z-score standardized PyRadiomics feature: square_glcm_Imc1",
    ),
    (
        "squareroot_firstorder_Skewness",
        "sqrt_firstorder_Skewness",
        "Z-score standardized PyRadiomics feature: squareroot_firstorder_Skewness",
    ),
    (
        "squareroot_glrlm_ShortRunLowGrayLevelEmphasis",
        "sqrt_glrlm_ShortRunLowGrayLevel",
        "Z-score standardized PyRadiomics feature: squareroot_glrlm_ShortRunLowGrayLevelEmphasis",
    ),
    (
        "wavelet_LHL_firstorder_Skewness",
        "wavelet_LHL_firstorder_Skewness",
        "Z-score standardized PyRadiomics feature: wavelet_LHL_firstorder_Skewness",
    ),
    (
        "wavelet_LLL_ngtdm_Strength",
        "wavelet_LLL_ngtdm_Strength",
        "Z-score standardized PyRadiomics feature: wavelet_LLL_ngtdm_Strength",
    ),
]


# ============================================================
# 2. Visual system
# ============================================================
st.markdown(
    """
    <style>
        :root {
            --stf-canvas: #f4f7fb;
            --stf-surface: #ffffff;
            --stf-navy: #102447;
            --stf-text: #213652;
            --stf-muted: #63738d;
            --stf-border: #d8e1ed;
            --stf-blue: #2574e8;
            --stf-teal: #0a8f91;
            --stf-teal-dark: #087477;
            --stf-soft-blue: #eef5ff;
            --stf-soft-teal: #eaf8f7;
        }

        .stApp {
            background: var(--stf-canvas);
            color: var(--stf-text);
        }

        .block-container {
            max-width: 1180px;
            padding: 1.8rem 2.5rem 3rem;
        }

        header[data-testid="stHeader"] {
            height: 0;
            min-height: 0;
            background: transparent;
        }

        div[data-testid="stDecoration"],
        div[data-testid="stToolbar"],
        div[data-testid="stStatusWidget"],
        #MainMenu {
            display: none;
        }

        .stf-header {
            margin: 0 0 1rem 0;
        }

        .stf-header h1 {
            margin: 0;
            color: var(--stf-navy);
            font-size: clamp(2rem, 3.2vw, 3rem);
            font-weight: 750;
            line-height: 1.12;
            letter-spacing: -0.035em;
        }

        .stf-header p {
            max-width: 820px;
            margin: 0.65rem 0 0;
            color: var(--stf-muted);
            font-size: 1.02rem;
            line-height: 1.65;
        }

        div[data-baseweb="tab-list"] {
            gap: 2rem;
            border-bottom: 1px solid var(--stf-border);
        }

        button[data-baseweb="tab"],
        div[data-testid="stTab"] {
            min-height: 52px;
            padding-right: 0.2rem;
            padding-left: 0.2rem;
            color: var(--stf-muted);
            font-size: 0.98rem;
            font-weight: 650;
        }

        button[data-baseweb="tab"][aria-selected="true"],
        div[data-testid="stTab"][aria-selected="true"] {
            color: var(--stf-blue) !important;
            border-bottom-color: var(--stf-blue) !important;
        }

        div[data-baseweb="tab-highlight"],
        div[data-testid="stTab"] .react-aria-SelectionIndicator {
            background-color: var(--stf-blue) !important;
        }

        div[data-testid="stForm"] {
            margin-top: 1rem;
            padding: 1.35rem 1.5rem 1.2rem;
            border: 1px solid var(--stf-border);
            border-radius: 16px;
            background: var(--stf-surface);
            box-shadow: 0 10px 28px rgba(16, 36, 71, 0.055);
        }

        .stf-section-heading {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            margin: 0.1rem 0 0.8rem;
        }

        .stf-section-icon {
            display: inline-flex;
            flex: 0 0 auto;
            align-items: center;
            justify-content: center;
            width: 38px;
            height: 38px;
            border: 1px solid #cfe0f8;
            border-radius: 10px;
            background: var(--stf-soft-blue);
            color: var(--stf-blue);
        }

        .stf-section-icon.teal {
            border-color: #cce9e7;
            background: var(--stf-soft-teal);
            color: var(--stf-teal);
        }

        .stf-section-icon svg {
            width: 21px;
            height: 21px;
            stroke: currentColor;
        }

        .stf-section-copy h2 {
            margin: 0.05rem 0 0;
            color: var(--stf-navy);
            font-size: 1.08rem;
            font-weight: 720;
            line-height: 1.3;
        }

        .stf-section-copy p {
            margin: 0.25rem 0 0;
            color: var(--stf-muted);
            font-size: 0.82rem;
            line-height: 1.45;
        }

        div[data-testid="stNumberInput"] label {
            color: var(--stf-text);
            font-size: 0.84rem;
            font-weight: 620;
        }

        div[data-baseweb="input"] > div,
        div[data-testid="stNumberInputContainer"] {
            min-height: 44px;
            border-color: #cbd6e5;
            border-radius: 10px;
            background: #ffffff !important;
            box-shadow: none;
        }

        div[data-baseweb="input"] > div:focus-within,
        div[data-testid="stNumberInputContainer"]:focus-within {
            border-color: var(--stf-blue);
            box-shadow: 0 0 0 3px rgba(37, 116, 232, 0.11);
        }

        div[data-baseweb="input"] input {
            color: var(--stf-text);
            font-size: 0.94rem;
        }

        div[data-testid="stFormSubmitButton"] {
            max-width: 560px;
            margin: 1rem auto 0;
        }

        div[data-testid="stFormSubmitButton"] button {
            width: 100%;
            min-height: 50px;
            border: 1px solid var(--stf-teal);
            border-radius: 11px;
            background: var(--stf-teal) !important;
            color: #ffffff !important;
            font-size: 0.97rem;
            font-weight: 700;
            box-shadow: 0 8px 18px rgba(10, 143, 145, 0.18);
            transition: transform 150ms ease, background 150ms ease,
                        box-shadow 150ms ease;
        }

        div[data-testid="stFormSubmitButton"] button:hover {
            border-color: var(--stf-teal-dark);
            background: var(--stf-teal-dark) !important;
            transform: translateY(-1px);
            box-shadow: 0 10px 22px rgba(10, 143, 145, 0.24);
        }

        .stf-results-heading {
            margin-top: 1.25rem;
        }

        .stf-result-wrap {
            max-width: 680px;
            margin: 0 auto;
        }

        div[data-testid="stMetric"] {
            min-height: 120px;
            padding: 1.05rem 1.2rem;
            border: 1px solid var(--stf-border);
            border-radius: 14px;
            background: var(--stf-surface);
            box-shadow: 0 7px 20px rgba(16, 36, 71, 0.045);
        }

        div[data-testid="stMetricLabel"] {
            color: var(--stf-muted);
            font-size: 0.9rem;
            font-weight: 620;
        }

        div[data-testid="stMetricValue"] {
            color: var(--stf-teal);
            font-size: 2.2rem;
            font-weight: 760;
            letter-spacing: -0.025em;
        }

        div[data-testid="stProgress"] > div > div > div {
            background-color: var(--stf-teal);
        }

        div[data-testid="stAlert"] {
            border-radius: 12px;
        }

        .stf-research-note {
            display: flex;
            align-items: center;
            gap: 0.6rem;
            margin-top: 1rem;
            padding: 0.85rem 1rem;
            border: 1px solid var(--stf-border);
            border-radius: 11px;
            background: #ffffff;
            color: var(--stf-muted);
            font-size: 0.82rem;
        }

        .stf-research-note svg {
            width: 18px;
            height: 18px;
            flex: 0 0 auto;
            stroke: var(--stf-blue);
        }

        .stf-flow {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.8rem;
            margin: 1rem 0 1.25rem;
        }

        .stf-flow-step {
            padding: 1rem;
            border: 1px solid var(--stf-border);
            border-radius: 12px;
            background: #ffffff;
        }

        .stf-flow-step strong {
            display: block;
            margin-bottom: 0.25rem;
            color: var(--stf-navy);
            font-size: 0.9rem;
        }

        .stf-flow-step span {
            color: var(--stf-muted);
            font-size: 0.8rem;
        }

        div[data-testid="stImage"] img {
            border: 1px solid var(--stf-border);
            border-radius: 14px;
            background: #ffffff;
            box-shadow: 0 8px 24px rgba(16, 36, 71, 0.05);
        }

        footer {
            visibility: hidden;
        }

        @media (max-width: 760px) {
            .block-container {
                padding: 1.15rem 1rem 2.5rem;
            }

            .stf-header h1 {
                font-size: 2rem;
            }

            div[data-testid="stForm"] {
                padding: 1.1rem 1rem;
            }

            .stf-flow {
                grid-template-columns: 1fr;
            }
        }

        @media (prefers-reduced-motion: reduce) {
            * {
                scroll-behavior: auto !important;
                transition: none !important;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. Reusable SVG icons and headings
# ============================================================
ICONS = {
    "waveform": """
        <svg viewBox="0 0 24 24" fill="none" stroke-width="1.8"
             stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M3 12h3l2.1-6.5 3.6 13L14 9l1.7 3H21" />
        </svg>
    """,
    "target": """
        <svg viewBox="0 0 24 24" fill="none" stroke-width="1.8"
             stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <circle cx="11" cy="13" r="7" />
            <circle cx="11" cy="13" r="3" />
            <path d="m14 10 6-6m-4 0h4v4" />
        </svg>
    """,
    "method": """
        <svg viewBox="0 0 24 24" fill="none" stroke-width="1.8"
             stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M6 3h9l3 3v15H6z" />
            <path d="M15 3v4h4M9 11h6M9 15h3" />
            <circle cx="16.5" cy="16.5" r="2.5" />
        </svg>
    """,
    "info": """
        <svg viewBox="0 0 24 24" fill="none" stroke-width="1.8"
             stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <circle cx="12" cy="12" r="9" />
            <path d="M12 11v6M12 7.5h.01" />
        </svg>
    """,
}


def section_heading(
    title: str,
    description: str,
    icon: str,
    *,
    teal: bool = False,
    results: bool = False,
) -> None:
    color_class = " teal" if teal else ""
    results_class = " stf-results-heading" if results else ""
    icon_svg = "".join(line.strip() for line in ICONS[icon].splitlines())
    description_html = f"<p>{description}</p>" if description else ""
    st.markdown(
        f'<div class="stf-section-heading{results_class}">'
        f'<span class="stf-section-icon{color_class}">{icon_svg}</span>'
        f'<div class="stf-section-copy"><h2>{title}</h2>'
        f'{description_html}</div></div>',
        unsafe_allow_html=True,
    )


# ============================================================
# 4. Version-independent model loading & inference
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent


def find_asset_path(filename: str) -> Optional[Path]:
    """Locate a deployment asset in standard repository paths."""
    candidate_directories = (
        SCRIPT_DIR,
        SCRIPT_DIR / "STF-Deploy",
        Path.cwd() / "STF-Deploy",
        Path.cwd(),
    )
    for directory in candidate_directories:
        candidate = directory / filename
        if candidate.is_file():
            return candidate
    return None


if hasattr(st, "cache_resource"):
    cache_model = st.cache_resource(show_spinner=False)
else:
    cache_model = st.cache(allow_output_mutation=True, show_spinner=False)


@cache_model
def load_rf_json(model_path: str) -> dict:
    """Load the version-independent JSON random-forest model."""
    with open(model_path, "r", encoding="utf-8") as f:
        return json.load(f)


def predict_low_stf_proba(model_dict: dict, feature_values: dict) -> float:
    """
    Exact RandomForestClassifier.predict_proba inference using exported tree
    structures (mathematically identical to scikit-learn without version lock).
    """
    expected_cols = model_dict["feature_names"]
    # Cast to float32 to match scikit-learn's internal DecisionTree threshold comparison
    x32 = np.asarray([feature_values[col] for col in expected_cols], dtype=np.float32)

    classes = model_dict.get("classes", [0, 1])
    pos_idx = classes.index(1) if 1 in classes else 1

    trees = model_dict["trees"]
    prob_sum = 0.0
    for tree in trees:
        idx = 0
        lc = tree["left_child"]
        rc = tree["right_child"]
        ft = tree["feature"]
        th = tree["threshold"]
        while lc[idx] != -1:
            if float(x32[ft[idx]]) <= th[idx]:
                idx = lc[idx]
            else:
                idx = rc[idx]
        prob_sum += tree["prob"][idx][pos_idx]

    return float(prob_sum / len(trees))


try:
    rf_json_path = find_asset_path("rf_model.json")
    if rf_json_path is None:
        raise FileNotFoundError(
            "Could not find rf_model.json beside app.py (in STF-Deploy/)."
        )
    rf_model_dict = load_rf_json(str(rf_json_path))
    model_error = None
except Exception as exc:
    rf_model_dict = None
    model_error = str(exc)


# ============================================================
# 5. Application header and navigation
# ============================================================
st.markdown(
    """
    <header class="stf-header">
        <h1>Radiomics-based Prediction System for Low STF</h1>
        <p>
            A proof-of-concept tool for individualized estimation of low-STF
            probability using eight Z-score standardized routine CT radiomics features.
        </p>
    </header>
    """,
    unsafe_allow_html=True,
)

prediction_tab, methodology_tab = st.tabs(["Prediction", "Methodology"])


# ============================================================
# 6. Prediction interface
# ============================================================
with prediction_tab:
    if model_error:
        st.error(
            "The radiomics model could not be loaded. "
            f"Check rf_model.json and its path. Details: {model_error}"
        )

    with st.form("low_stf_prediction_form"):
        section_heading(
            "Radiomics features (Z-score standardized)",
            "Enter the eight Z-score standardized CT radiomics features used by the trained random-forest model.",
            "waveform",
        )

        radiomics_col_1, radiomics_col_2 = st.columns(2, gap="large")
        input_values = {}

        with radiomics_col_1:
            for canonical_name, display_label, help_text in FEATURE_SPECS[:4]:
                input_values[canonical_name] = st.number_input(
                    display_label,
                    value=0.0,
                    format="%.6f",
                    help=help_text,
                )

        with radiomics_col_2:
            for canonical_name, display_label, help_text in FEATURE_SPECS[4:]:
                input_values[canonical_name] = st.number_input(
                    display_label,
                    value=0.0,
                    format="%.6f",
                    help=help_text,
                )

        run_prediction = st.form_submit_button(
            "Estimate Low STF Probability", use_container_width=True
        )

    if run_prediction:
        if rf_model_dict is None:
            st.error("Prediction is unavailable until rf_model.json is loaded.")
        else:
            with st.spinner("Processing radiomics features..."):
                low_stf_prob = predict_low_stf_proba(rf_model_dict, input_values)
                st.session_state["low_stf_prediction"] = {
                    "probability": low_stf_prob * 100.0
                }

    result = st.session_state.get("low_stf_prediction")
    if result is not None:
        low_stf_probability = result["probability"]

        section_heading(
            "Prediction result",
            "",
            "target",
            teal=True,
            results=True,
        )

        st.markdown('<div class="stf-result-wrap">', unsafe_allow_html=True)
        st.metric(
            label="Estimated probability of low STF",
            value=f"{low_stf_probability:.2f}%",
        )
        st.caption(
            "Probability generated directly by the radiomics-only random-forest model "
            f"(prespecified training-cohort Youden cutoff: {MODEL_CUTOFF_PROB:.1f}%)."
        )
        st.progress(min(max(int(round(low_stf_probability)), 0), 100))

        if low_stf_probability >= MODEL_CUTOFF_PROB:
            st.warning(
                "The model classifies this case as higher probability of low STF "
                f"({low_stf_probability:.2f}% ≥ {MODEL_CUTOFF_PROB:.1f}% cutoff)."
            )
        else:
            st.success(
                "The model classifies this case as lower probability of low STF "
                f"({low_stf_probability:.2f}% < {MODEL_CUTOFF_PROB:.1f}% cutoff)."
            )

        info_icon = "".join(line.strip() for line in ICONS["info"].splitlines())
        st.markdown(
            '<div class="stf-research-note">'
            f'{info_icon}'
            '<span>For research use only. Not for clinical decision-making.</span>'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown('</div>', unsafe_allow_html=True)


# ============================================================
# 7. Methodology interface
# ============================================================
with methodology_tab:
    section_heading(
        "Methodological framework",
        "Routine NR-CT radiomics extraction and radiomics-only low-STF prediction",
        "method",
    )

    st.markdown(
        """
        <div class="stf-flow">
            <div class="stf-flow-step">
                <strong>Stage I · Radiomics</strong>
                <span>Eight Z-score standardized features extracted from predefined thymic CT slices</span>
            </div>
            <div class="stf-flow-step">
                <strong>Stage II · Prediction</strong>
                <span>Random-forest classifier (training AUC = 0.894; external validation AUC = 0.857)</span>
            </div>
            <div class="stf-flow-step">
                <strong>Output · Low STF</strong>
                <span>Individualized probability of low-STF status (Youden cutoff = 43.3%)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    figure_path = find_asset_path("Figure.png")
    if figure_path is None:
        st.info(
            "Optional: add an updated radiomics-only Figure.png beside this script "
            "to display the methodological framework."
        )
    else:
        try:
            st.image(
                str(figure_path),
                caption="Radiomics-based framework for low-STF prediction",
                use_container_width=True,
            )
        except TypeError:
            st.image(
                str(figure_path),
                caption="Radiomics-based framework for low-STF prediction",
                use_column_width=True,
            )
