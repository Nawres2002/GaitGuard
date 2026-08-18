# app.py
# Advanced Gait Analysis Dashboard
# Parkinson / Parkinson FOG / Normal
# ==============================

import os
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import joblib
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, welch
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# ==============================
# Page Config
# ==============================
st.set_page_config(
    page_title="GaitGuard | Parkinson's & FOG Classification",
    page_icon="🦶",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==============================
# Styling
# ==============================
st.markdown("""
<style>
/* ===== GaitGuard Premium UI ===== */
:root {
    --navy: #0b2341;
    --navy-2: #153d69;
    --blue: #2469a0;
    --cyan: #57b7d9;
    --ice: #edf6fb;
    --soft: #f6f9fc;
    --line: #dce7f0;
    --text: #142033;
    --muted: #637387;
    --white: #ffffff;
}

/* Main page */
.stApp {
    background:
        radial-gradient(circle at 85% 5%, rgba(87,183,217,0.10), transparent 24rem),
        linear-gradient(180deg, #fbfdff 0%, #f4f8fb 100%);
    color: var(--text);
}

.block-container {
    max-width: 1380px;
    padding-top: 1.35rem;
    padding-bottom: 3rem;
}

/* Hide default Streamlit branding clutter while keeping sidebar controls */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

/* Hero */
.gg-hero {
    position: relative;
    overflow: hidden;
    padding: 34px 38px;
    border-radius: 26px;
    background:
        radial-gradient(circle at 90% 20%, rgba(87,183,217,0.28), transparent 19rem),
        linear-gradient(125deg, #0b2341 0%, #153d69 56%, #2469a0 100%);
    box-shadow: 0 18px 55px rgba(11,35,65,0.18);
    color: #fff;
    margin-bottom: 22px;
}
.gg-hero:after {
    content: "";
    position: absolute;
    width: 280px;
    height: 280px;
    right: -80px;
    bottom: -140px;
    border: 1px solid rgba(255,255,255,0.16);
    border-radius: 50%;
}
.gg-eyebrow {
    display: inline-block;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: .13em;
    text-transform: uppercase;
    padding: 7px 12px;
    border: 1px solid rgba(255,255,255,.26);
    background: rgba(255,255,255,.10);
    border-radius: 999px;
    margin-bottom: 14px;
}
.gg-brand {
    font-size: 46px;
    line-height: 1;
    font-weight: 900;
    letter-spacing: -0.03em;
    margin: 0 0 10px 0;
}
.gg-project-title {
    max-width: 960px;
    font-size: 19px;
    line-height: 1.55;
    color: rgba(255,255,255,.91);
    font-weight: 520;
}
.gg-student-row {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 22px;
}
.gg-chip {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 8px 13px;
    border-radius: 999px;
    background: rgba(255,255,255,.12);
    border: 1px solid rgba(255,255,255,.18);
    color: #fff;
    font-size: 13px;
    font-weight: 650;
}
.gg-stats {
    display: grid;
    grid-template-columns: repeat(4, minmax(0,1fr));
    gap: 12px;
    margin: 15px 0 8px 0;
}
.gg-stat {
    background: rgba(255,255,255,.96);
    border: 1px solid #e5edf4;
    border-radius: 17px;
    padding: 15px 18px;
    box-shadow: 0 7px 24px rgba(24,63,99,.07);
}
.gg-stat-value {
    color: var(--navy);
    font-weight: 900;
    font-size: 22px;
    line-height: 1.1;
}
.gg-stat-label {
    color: var(--muted);
    font-size: 12px;
    margin-top: 5px;
}

/* Sections */
.section-title {
    font-size: 23px;
    font-weight: 850;
    color: var(--navy);
    margin-top: 30px;
    margin-bottom: 12px;
    padding: 0 0 10px 0;
    border-bottom: 1px solid var(--line);
    letter-spacing: -0.01em;
}
.section-title::before {
    content: "";
    display: inline-block;
    width: 5px;
    height: 24px;
    border-radius: 5px;
    background: linear-gradient(180deg, var(--cyan), var(--blue));
    vertical-align: -5px;
    margin-right: 10px;
}

.small-note {font-size: 13px; color: var(--muted);}

/* Result / info cards */
.report-box {
    position: relative;
    background: linear-gradient(135deg, #ffffff 0%, #f4f9fc 100%);
    padding: 24px 26px;
    border-radius: 20px;
    border: 1px solid #dbe7f0;
    box-shadow: 0 12px 36px rgba(20,61,99,.10);
}
.report-box:before {
    content: "";
    position: absolute;
    top: 0;
    left: 24px;
    right: 24px;
    height: 4px;
    border-radius: 0 0 4px 4px;
    background: linear-gradient(90deg, var(--cyan), var(--blue), var(--navy));
}
.info-box {
    background: #fff;
    padding: 18px 20px;
    border-radius: 16px;
    border: 1px solid var(--line);
    box-shadow: 0 6px 20px rgba(16,55,88,.05);
}
.study-banner {
    background: linear-gradient(135deg,#eef7fc,#f7fbfe);
    border: 1px solid #cfe5f1;
    border-left: 5px solid var(--blue);
    border-radius: 15px;
    padding: 15px 18px;
    color: #24445f;
    font-size: 14px;
    margin-bottom: 14px;
}

/* Metrics */
[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e0eaf2;
    padding: 16px 17px;
    border-radius: 16px;
    box-shadow: 0 6px 20px rgba(20,61,99,.05);
}
[data-testid="stMetricLabel"] {
    color: #64758a;
    font-weight: 650;
}
[data-testid="stMetricValue"] {
    color: var(--navy);
    font-weight: 850;
}

/* Upload */
[data-testid="stFileUploaderDropzone"] {
    background: linear-gradient(135deg, #ffffff, #f4f9fc);
    border: 1.5px dashed #9fc3d8;
    border-radius: 18px;
    padding: 16px;
}
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #4a93bd;
    background: #f3f9fc;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    border-radius: 12px !important;
    border: 1px solid #1f628f !important;
    background: linear-gradient(135deg,#153d69,#2469a0) !important;
    color: #fff !important;
    font-weight: 750 !important;
    min-height: 42px;
    box-shadow: 0 5px 14px rgba(21,61,105,.14);
}
.stButton > button:hover,
.stDownloadButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 8px 19px rgba(21,61,105,.20);
}

/* Tabs */
button[data-baseweb="tab"] {
    font-weight: 700;
    color: #53677c;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--navy);
}

/* Tables */
[data-testid="stDataFrame"] {
    border: 1px solid #dde8f0;
    border-radius: 14px;
    overflow: hidden;
    box-shadow: 0 4px 18px rgba(18,56,88,.04);
}

/* Expanders */
[data-testid="stExpander"] {
    background: rgba(255,255,255,.85);
    border: 1px solid #dfe9f0;
    border-radius: 14px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background:
        linear-gradient(180deg, #0b2341 0%, #102f50 100%);
}
section[data-testid="stSidebar"] * {
    color: #eef7fb;
}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #d8e7f1;
}
section[data-testid="stSidebar"] [role="radiogroup"] label {
    background: rgba(255,255,255,.06);
    border: 1px solid rgba(255,255,255,.09);
    padding: 7px 9px;
    border-radius: 10px;
    margin-bottom: 5px;
}
.gg-side-card {
    padding: 14px;
    border-radius: 14px;
    background: rgba(255,255,255,.08);
    border: 1px solid rgba(255,255,255,.10);
    margin-bottom: 16px;
}
.gg-side-brand {
    font-size: 23px;
    font-weight: 900;
    color: #fff;
    margin-bottom: 3px;
}
.gg-side-muted {
    color: #cbddea;
    font-size: 12px;
    line-height: 1.45;
}

/* Footer */
.gg-footer {
    margin-top: 42px;
    padding-top: 18px;
    border-top: 1px solid #dce7f0;
    text-align: center;
    color: #718196;
    font-size: 12px;
}

/* Responsive */
@media (max-width: 900px) {
    .gg-brand {font-size: 35px;}
    .gg-project-title {font-size: 16px;}
    .gg-stats {grid-template-columns: repeat(2,1fr);}
    .gg-hero {padding: 25px 22px;}
}

/* ===== Sidebar Feature Guide visibility fix ===== */
section[data-testid="stSidebar"] [data-testid="stExpander"] {
    background: rgba(255,255,255,0.96) !important;
    border: 1px solid rgba(255,255,255,0.42) !important;
    border-radius: 14px !important;
}

section[data-testid="stSidebar"] [data-testid="stExpander"] summary,
section[data-testid="stSidebar"] [data-testid="stExpander"] summary *,
section[data-testid="stSidebar"] [data-testid="stExpander"] summary p {
    color: #0b2341 !important;
    font-weight: 800 !important;
    opacity: 1 !important;
}

section[data-testid="stSidebar"] [data-testid="stExpander"] summary svg {
    color: #0b2341 !important;
    fill: #0b2341 !important;
    opacity: 1 !important;
}

/* Text inside the opened Feature Guide */
section[data-testid="stSidebar"] [data-testid="stExpander"] details > div,
section[data-testid="stSidebar"] [data-testid="stExpander"] details > div *,
section[data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stMarkdownContainer"],
section[data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stMarkdownContainer"] * {
    color: #24384d !important;
}

/* Dataframe/table inside Feature Guide */
section[data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stDataFrame"] {
    background: #ffffff !important;
    border: 1px solid #d9e5ee !important;
}


/* Full Feature Guide button in sidebar */
section[data-testid="stSidebar"] .stButton > button {
    width: 100% !important;
    background: #ffffff !important;
    color: #0b2341 !important;
    border: 1px solid rgba(255,255,255,0.55) !important;
    box-shadow: none !important;
}

section[data-testid="stSidebar"] .stButton > button:hover {
    background: #edf6fb !important;
    color: #0b2341 !important;
    border-color: #9fc3d8 !important;
}

/* Dialog table and search */
div[role="dialog"] [data-testid="stDataFrame"] {
    border: 1px solid #dce7f0;
    border-radius: 14px;
    overflow: hidden;
}

</style>
""", unsafe_allow_html=True)


# ==============================
# Load Model
# ==============================
@st.cache_resource
def load_model():
    model = joblib.load("advanced_gait_model.pkl")
    feature_cols = joblib.load("advanced_feature_columns.pkl")
    return model, feature_cols


@st.cache_data
def load_training_dataset():
    if os.path.exists("advanced_gait_dataset.csv"):
        df = pd.read_csv("advanced_gait_dataset.csv")
        return df
    return None


model, FEATURE_COLS = load_model()
TRAIN_DF = load_training_dataset()


# ==============================
# Feature Groups and Explanations
# ==============================
FEATURE_GROUPS = {
    "Temporal Features": [
        "steps", "avg_step_time", "std_step_time", "step_time_cv", "cadence"
    ],
    "Force Features": [
        "mean_total_force", "max_total_force", "min_total_force", "std_total_force",
        "rms_total_force", "force_range", "force_cv"
    ],
    "Symmetry Features": [
        "left_mean_force", "right_mean_force", "symmetry_index", "left_right_ratio"
    ],
    "Plantar Proxy Features": [
        "heel_load_proxy", "midfoot_load_proxy", "forefoot_load_proxy",
        "heel_load_ratio", "midfoot_load_ratio", "forefoot_load_ratio", "arch_index_proxy"
    ],
    "FOG / Frequency Features": [
        "freeze_index", "freezing_power", "locomotor_power", "dominant_frequency", "sample_entropy"
    ]
}

FEATURE_EXPLANATIONS = {
    "steps": ("Number of detected steps", "Indicates the amount of walking activity during the recording."),
    "avg_step_time": ("Average time between steps", "Higher values may indicate slower gait rhythm."),
    "std_step_time": ("Standard deviation of step time", "Higher values indicate irregular step timing."),
    "step_time_cv": ("Coefficient of variation of step time", "Assesses gait rhythm instability."),
    "cadence": ("Steps per minute", "Reduced cadence may be seen in Parkinsonian gait."),

    "mean_total_force": ("Average total vertical ground reaction force", "Represents average loading during walking."),
    "max_total_force": ("Maximum total force", "Represents peak loading during gait."),
    "min_total_force": ("Minimum total force", "Lowest loading value during recording."),
    "std_total_force": ("Force variability", "Higher variability may indicate unstable gait."),
    "rms_total_force": ("Root mean square force", "Represents overall signal energy."),
    "force_range": ("Difference between maximum and minimum force", "Shows force fluctuation during gait."),
    "force_cv": ("Coefficient of variation of force", "Higher values indicate unstable force control."),

    "left_mean_force": ("Average force under left foot", "Used to compare loading between feet."),
    "right_mean_force": ("Average force under right foot", "Used to compare loading between feet."),
    "symmetry_index": ("Left-right force asymmetry", "Higher values indicate reduced gait symmetry."),
    "left_right_ratio": ("Left/right force ratio", "A value close to 1 indicates balanced gait."),

    "heel_load_proxy": ("Estimated heel loading", "Proxy feature derived from available force sensors."),
    "midfoot_load_proxy": ("Estimated midfoot loading", "May reflect midfoot loading pattern."),
    "forefoot_load_proxy": ("Estimated forefoot loading", "May reflect push-off loading."),
    "heel_load_ratio": ("Heel load percentage", "Shows relative loading on heel region."),
    "midfoot_load_ratio": ("Midfoot load percentage", "Higher values may suggest increased midfoot loading."),
    "forefoot_load_ratio": ("Forefoot load percentage", "Related to push-off phase."),
    "arch_index_proxy": ("Estimated arch index", "Proxy indicator derived from midfoot loading; not a true Zebris arch index."),

    "freeze_index": ("FOG spectral index", "Ratio between freezing band power and locomotor band power."),
    "freezing_power": ("Power in freezing band 3-8 Hz", "Used to detect freezing-related high-frequency components."),
    "locomotor_power": ("Power in locomotor band 0.5-3 Hz", "Represents normal walking rhythm power."),
    "dominant_frequency": ("Dominant gait frequency", "Shows the main rhythm of the gait signal."),
    "sample_entropy": ("Signal complexity proxy", "Project-specific proxy of signal regularity/complexity; not a standard Sample Entropy implementation.")
}


# ==============================
# Dataset-Based Feature Comparison
# ==============================
# The model was trained on three classes:
# Normal, Parkinson, and Parkinson_FOG.
#
# Therefore, this interface does NOT use fixed universal clinical cut-offs
# to color individual features. Instead, each feature value can be compared
# descriptively with the observed class distributions in the project dataset.
#
# IMPORTANT:
# - This single-feature comparison is NOT the final Random Forest prediction.
# - The final model uses all 28 features simultaneously.
# - These observed distributions are project-specific and are not universal
#   diagnostic reference ranges.

CLASS_COLORS = {
    "Normal": "#d4f7dc",
    "Parkinson": "#fff3cd",
    "Parkinson_FOG": "#f8d7da",
    "Unavailable": "#e9ecef",
}


def get_feature_distribution_stats(col):
    """Return robust statistics for one feature within each project class."""
    if TRAIN_DF is None or col not in TRAIN_DF.columns or "label" not in TRAIN_DF.columns:
        return {}

    stats = {}
    for lab in ["Normal", "Parkinson", "Parkinson_FOG"]:
        vals = pd.to_numeric(
            TRAIN_DF.loc[TRAIN_DF["label"] == lab, col],
            errors="coerce"
        ).dropna()

        if len(vals) == 0:
            continue

        q1 = float(vals.quantile(0.25))
        q3 = float(vals.quantile(0.75))
        stats[lab] = {
            "median": float(vals.median()),
            "q1": q1,
            "q3": q3,
            "iqr": max(q3 - q1, 1e-9),
            "p05": float(vals.quantile(0.05)),
            "p95": float(vals.quantile(0.95)),
            "n": int(len(vals)),
        }
    return stats


def get_closest_dataset_class(col, value):
    """
    Descriptive single-feature comparison.

    The closest class is selected using robust distance from the class median,
    scaled by the interquartile range (IQR).
    """
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "Unavailable"

    stats = get_feature_distribution_stats(col)
    if not stats:
        return "Unavailable"

    distances = {}
    for lab, s in stats.items():
        scale = s["iqr"]
        if not np.isfinite(scale) or scale <= 1e-9:
            scale = max(abs(s["median"]) * 0.05, 1e-6)
        distances[lab] = abs(value - s["median"]) / scale

    return min(distances, key=distances.get)


def get_distribution_hint(col):
    """Show the observed 5th-95th percentile range for each class."""
    stats = get_feature_distribution_stats(col)
    if not stats:
        return "Project-dataset distribution unavailable."

    parts = []
    for lab in ["Normal", "Parkinson", "Parkinson_FOG"]:
        if lab in stats:
            s = stats[lab]
            parts.append(f"{lab}: {s['p05']:.3g} to {s['p95']:.3g}")

    return "Observed project-data range (5th-95th percentile): " + " | ".join(parts)


def style_dataset_comparison_table(df, value_col="Value", class_col="Closest dataset class"):
    """Color only the feature value according to the closest observed class distribution."""
    def highlight(row):
        lab = row.get(class_col, "Unavailable")
        color = CLASS_COLORS.get(lab, "#ffffff")
        return [
            f"background-color:{color}" if c == value_col else ""
            for c in row.index
        ]
    return df.style.apply(highlight, axis=1)



# ==============================
# Full Searchable Feature Guide
# ==============================
@st.dialog("Feature Guide", width="large")
def show_full_feature_guide():
    st.markdown(
        """
        <div style="font-size:15px;color:#5f7184;margin-bottom:12px;">
        Search across all gait features used in GaitGuard. You can search by feature name,
        meaning, scientific relevance, or feature group.
        </div>
        """,
        unsafe_allow_html=True,
    )

    rows = []
    for group_name, feature_names in FEATURE_GROUPS.items():
        for feature_name in feature_names:
            meaning, relevance = FEATURE_EXPLANATIONS.get(
                feature_name, (feature_name, "")
            )
            rows.append({
                "Feature": feature_name,
                "Group": group_name,
                "Meaning": meaning,
                "Scientific relevance": relevance,
            })

    full_guide_df = pd.DataFrame(rows)

    search_term = st.text_input(
        "Search features",
        placeholder="Type: cadence, symmetry, freezing, force, entropy...",
        key="full_feature_guide_search",
    )

    group_options = ["All groups"] + list(FEATURE_GROUPS.keys())
    selected_group = st.selectbox(
        "Feature group",
        group_options,
        key="full_feature_group_filter",
    )

    filtered_df = full_guide_df.copy()

    if selected_group != "All groups":
        filtered_df = filtered_df[
            filtered_df["Group"] == selected_group
        ]

    if search_term.strip():
        q = search_term.strip().lower()
        mask = (
            filtered_df["Feature"].astype(str).str.lower().str.contains(q, regex=False)
            | filtered_df["Group"].astype(str).str.lower().str.contains(q, regex=False)
            | filtered_df["Meaning"].astype(str).str.lower().str.contains(q, regex=False)
            | filtered_df["Scientific relevance"].astype(str).str.lower().str.contains(q, regex=False)
        )
        filtered_df = filtered_df[mask]

    c1, c2 = st.columns([1, 3])
    with c1:
        st.metric("Features shown", len(filtered_df))
    with c2:
        st.caption(
            "The guide is descriptive. Final classification is produced by the trained "
            "Random Forest model using the complete feature set."
        )

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True,
        height=520,
    )

# ==============================
# Helper Functions (core science - unchanged)
# ==============================
def fast_sample_entropy(signal):
    x = np.asarray(signal, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 30:
        return 0
    if len(x) > 500:
        idx = np.linspace(0, len(x) - 1, 500).astype(int)
        x = x[idx]
    std = np.std(x)
    if std == 0:
        return 0
    return float(std / (np.mean(np.abs(x)) + 1e-6))


def freeze_index(signal, fs=100):
    signal = np.asarray(signal, dtype=float)
    signal = np.nan_to_num(signal)
    if len(signal) < 20:
        return 0, 0, 0
    signal = signal - np.mean(signal)
    f, pxx = welch(signal, fs=fs, nperseg=min(256, len(signal)))
    loco_band = (f >= 0.5) & (f <= 3)
    freeze_band = (f >= 3) & (f <= 8)
    loco_power = np.sum(pxx[loco_band])
    freeze_power = np.sum(pxx[freeze_band])
    if loco_power == 0:
        return 0, freeze_power, loco_power
    return freeze_power / loco_power, freeze_power, loco_power


def read_uploaded_gait_file(uploaded_file):
    """
    Read the uploaded gait file flexibly.
    File acceptance is not restricted by the displayed 16-sensor information.
    """
    uploaded_file.seek(0)
    name = getattr(uploaded_file, "name", "").lower()

    try:
        if name.endswith(".csv"):
            try:
                df = pd.read_csv(uploaded_file, header=None)
            except Exception:
                uploaded_file.seek(0)
                df = pd.read_csv(
                    uploaded_file,
                    sep=r"\s+",
                    header=None,
                    engine="python",
                    encoding="latin1"
                )
        else:
            df = pd.read_csv(
                uploaded_file,
                sep=r"\s+",
                header=None,
                engine="python",
                encoding="latin1"
            )
    except Exception:
        uploaded_file.seek(0)
        df = pd.read_csv(
            uploaded_file,
            sep=r"\s+",
            header=None,
            engine="python",
            encoding="latin1"
        )

    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna(axis=0, how="all")
    df = df.dropna(axis=1, how="all")

    if df.shape[1] < 3:
        raise ValueError(
            "The file must contain a time/sample column and at least two data channels."
        )

    return df


def infer_time_axis(df, fs=100):
    """
    Build a practical time axis for display and temporal-feature calculation.

    If the first column already behaves like seconds, it is used.
    Otherwise, a 100-Hz relative time axis is generated from sample number.
    """
    raw_time = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy(dtype=float)

    if len(raw_time) < 2:
        return np.arange(len(df), dtype=float) / float(fs)

    raw_time = np.nan_to_num(raw_time, nan=0.0)

    diffs = np.diff(raw_time)
    positive_diffs = diffs[diffs > 0]

    if len(positive_diffs) == 0:
        return np.arange(len(df), dtype=float) / float(fs)

    median_step = float(np.median(positive_diffs))
    raw_duration = float(raw_time[-1] - raw_time[0])

    # Use the source time column only when it is already plausibly in seconds.
    # Otherwise calculate relative time from the known 100-Hz sampling rate.
    expected_duration = max((len(df) - 1) / float(fs), 0.0)

    plausible_seconds = (
        median_step > 0
        and median_step < 1.0
        and raw_duration > 0
        and raw_duration < max(expected_duration * 10.0, 600.0)
    )

    if plausible_seconds:
        return raw_time - raw_time[0]

    return np.arange(len(df), dtype=float) / float(fs)


def extract_advanced_features_from_df(df, fs=100):
    """
    Extract project features using the available channels.

    When 16 or more data channels are available, the first 8 are treated as
    left-foot channels and the next 8 as right-foot channels, consistent with
    the project source description. For files with fewer channels, the
    available channels are divided between left and right so the application
    can still read and analyze the file, as in the original implementation.

    The displayed '16 physical sensors' in Data Overview is informational and
    does not restrict file acceptance.
    """
    time = infer_time_axis(df, fs=fs)

    data = df.iloc[:, 1:].to_numpy(dtype=float)
    data = np.nan_to_num(data)

    if data.shape[1] >= 16:
        left_sensors = data[:, 0:8]
        right_sensors = data[:, 8:16]
    else:
        mid = data.shape[1] // 2
        if mid < 1:
            raise ValueError("The file does not contain enough data channels for analysis.")
        left_sensors = data[:, :mid]
        right_sensors = data[:, mid:]

    left_force = np.sum(left_sensors, axis=1)
    right_force = np.sum(right_sensors, axis=1)
    total_force = left_force + right_force

    total_force_smooth = (
        pd.Series(total_force)
        .rolling(window=10, min_periods=1)
        .mean()
        .to_numpy()
    )

    peaks, _ = find_peaks(
        total_force_smooth,
        height=np.mean(total_force_smooth),
        distance=50
    )
    steps = len(peaks)

    if len(peaks) > 1:
        step_times = np.diff(time[peaks])
        avg_step_time = np.mean(step_times)
        std_step_time = np.std(step_times)
        step_time_cv = std_step_time / avg_step_time if avg_step_time != 0 else 0

        duration = time[peaks[-1]] - time[peaks[0]]
        cadence = ((len(peaks) - 1) / duration) * 60 if duration > 0 else 0
    else:
        avg_step_time = 0
        std_step_time = 0
        step_time_cv = 0
        cadence = 0

    mean_total_force = np.mean(total_force)
    max_total_force = np.max(total_force)
    min_total_force = np.min(total_force)
    std_total_force = np.std(total_force)
    rms_total_force = np.sqrt(np.mean(total_force ** 2))
    force_range = max_total_force - min_total_force
    force_cv = std_total_force / mean_total_force if mean_total_force != 0 else 0

    left_mean_force = np.mean(left_force)
    right_mean_force = np.mean(right_force)

    symmetry_index = (
        abs(left_mean_force - right_mean_force)
        / (abs(left_mean_force) + abs(right_mean_force) + 1e-6)
        * 100
    )

    left_right_ratio = (
        left_mean_force / (right_mean_force + 1e-6)
        if abs(right_mean_force) > 1e-9 else 0
    )

    left_heel = (
        np.mean(left_sensors[:, 0:4])
        if left_sensors.shape[1] >= 4
        else np.mean(left_sensors)
    )
    left_midfoot = (
        np.mean(left_sensors[:, 4:5])
        if left_sensors.shape[1] >= 5
        else 0
    )
    left_forefoot = (
        np.mean(left_sensors[:, 5:8])
        if left_sensors.shape[1] >= 8
        else 0
    )

    right_heel = (
        np.mean(right_sensors[:, 0:4])
        if right_sensors.shape[1] >= 4
        else np.mean(right_sensors)
    )
    right_midfoot = (
        np.mean(right_sensors[:, 4:5])
        if right_sensors.shape[1] >= 5
        else 0
    )
    right_forefoot = (
        np.mean(right_sensors[:, 5:8])
        if right_sensors.shape[1] >= 8
        else 0
    )

    heel_load_proxy = left_heel + right_heel
    midfoot_load_proxy = left_midfoot + right_midfoot
    forefoot_load_proxy = left_forefoot + right_forefoot

    total_proxy = (
        abs(heel_load_proxy)
        + abs(midfoot_load_proxy)
        + abs(forefoot_load_proxy)
        + 1e-6
    )

    heel_load_ratio = abs(heel_load_proxy) / total_proxy
    midfoot_load_ratio = abs(midfoot_load_proxy) / total_proxy
    forefoot_load_ratio = abs(forefoot_load_proxy) / total_proxy
    arch_index_proxy = midfoot_load_ratio

    fi, freezing_power, locomotor_power = freeze_index(total_force_smooth, fs=fs)

    if len(total_force_smooth) > 20:
        f, pxx = welch(
            total_force_smooth,
            fs=fs,
            nperseg=min(256, len(total_force_smooth))
        )
        dominant_frequency = f[np.argmax(pxx)]
    else:
        dominant_frequency = 0

    sample_entropy = fast_sample_entropy(total_force_smooth)

    features = {
        "steps": steps,
        "avg_step_time": avg_step_time,
        "std_step_time": std_step_time,
        "step_time_cv": step_time_cv,
        "cadence": cadence,
        "mean_total_force": mean_total_force,
        "max_total_force": max_total_force,
        "min_total_force": min_total_force,
        "std_total_force": std_total_force,
        "rms_total_force": rms_total_force,
        "force_range": force_range,
        "force_cv": force_cv,
        "left_mean_force": left_mean_force,
        "right_mean_force": right_mean_force,
        "symmetry_index": symmetry_index,
        "left_right_ratio": left_right_ratio,
        "heel_load_proxy": heel_load_proxy,
        "midfoot_load_proxy": midfoot_load_proxy,
        "forefoot_load_proxy": forefoot_load_proxy,
        "heel_load_ratio": heel_load_ratio,
        "midfoot_load_ratio": midfoot_load_ratio,
        "forefoot_load_ratio": forefoot_load_ratio,
        "arch_index_proxy": arch_index_proxy,
        "freeze_index": fi,
        "freezing_power": freezing_power,
        "locomotor_power": locomotor_power,
        "dominant_frequency": dominant_frequency,
        "sample_entropy": sample_entropy,
    }

    signals = {
        "time": time,
        "left_force": left_force,
        "right_force": right_force,
        "total_force": total_force,
        "total_force_smooth": total_force_smooth,
        "peaks": peaks,
        "fs": fs,
    }

    return features, signals


def prepare_model_input(features):
    row = {col: features.get(col, 0) for col in FEATURE_COLS}
    return pd.DataFrame([row])


def build_report(features, prediction, confidence, patient_note=""):
    header_note = f"\nNote: {patient_note}\n" if patient_note else ""

    return f"""
ADVANCED GAIT ANALYSIS REPORT
=============================
{header_note}
1. Final Model Classification
-----------------------------
Predicted gait class: {prediction}
Model confidence: {confidence * 100:.2f}%

2. Key Extracted Features
-------------------------
- Freeze Index: {features.get('freeze_index', 0):.3f}
- Symmetry Index: {features.get('symmetry_index', 0):.2f}%
- Cadence: {features.get('cadence', 0):.2f} steps/min
- Force Variability: {features.get('force_cv', 0):.3f}
- Dominant Frequency: {features.get('dominant_frequency', 0):.3f} Hz
- Signal Complexity Proxy: {features.get('sample_entropy', 0):.3f}

3. Scientific Meaning
---------------------
The analysis is based on vertical ground reaction force (vGRF) gait signals.
The system extracts temporal, force, symmetry, plantar-load proxy, frequency-domain,
and signal-complexity features from the uploaded recording.

The final Random Forest classification is produced from the complete 28-feature
pattern rather than from any single feature independently.

4. Interpretation Notice
------------------------
This software is an educational and research decision-support prototype.
Its output should be interpreted together with appropriate clinical assessment.
"""


# ==============================
# Report actions: download + print
# ==============================
def render_report_actions(report_text, filename_prefix="gait_clinical_report"):
    col_dl, col_pr = st.columns(2)
    with col_dl:
        st.download_button(
            label="\u2b07\ufe0f Download Report (.txt)",
            data=report_text,
            file_name=f"{filename_prefix}.txt",
            mime="text/plain",
            use_container_width=True,
        )
    with col_pr:
        safe_text = (
            report_text.replace("\\", "\\\\")
            .replace("`", "\\`")
            .replace("</", "<\\/")
            .replace("\r", "")
        )
        print_html = f"""
        <button onclick="printReport_{filename_prefix}()" style="
            background-color:#14345c;color:white;border:none;padding:10px 18px;
            border-radius:8px;cursor:pointer;font-size:14px;width:100%;">
            \U0001f5a8\ufe0f Print Clinical Report
        </button>
        <script>
        function printReport_{filename_prefix}() {{
            var content = `{safe_text}`;
            var w = window.open('', '_blank');
            w.document.write(
                '<pre style="font-family:Arial, sans-serif; font-size:14px; ' +
                'white-space:pre-wrap; padding:24px; color:#14345c;">' + content + '</pre>'
            );
            w.document.close();
            w.focus();
            setTimeout(function() {{ w.print(); }}, 300);
        }}
        </script>
        """
        components.html(print_html, height=50)


# ==============================
# Visualization Functions
# ==============================
def plot_signal_visualization(signals):
    st.markdown('<div class="section-title">Signal & Step Detection</div>', unsafe_allow_html=True)
    st.info(
        "This section visualizes the vertical ground reaction force (vGRF) signal. "
        "The raw signal represents the original force recorded from the insole sensors, "
        "while the smoothed signal reduces noise and helps detect gait steps more clearly."
    )

    fig1, ax1 = plt.subplots(figsize=(14, 5))
    ax1.plot(signals["time"], signals["total_force"], label="Raw total vGRF signal", linewidth=1, alpha=0.7)
    ax1.plot(signals["time"], signals["total_force_smooth"], label="Smoothed vGRF signal", linewidth=2)
    if len(signals["peaks"]) > 0:
        ax1.scatter(
            signals["time"][signals["peaks"]],
            signals["total_force_smooth"][signals["peaks"]],
            marker="x", s=60, label="Detected gait steps"
        )
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Vertical Ground Reaction Force")
    ax1.set_title("Total vGRF Signal with Step Detection")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    st.pyplot(fig1)

    st.markdown("""
**Clinical meaning:** This plot shows the rhythm and regularity of walking. Regular repeated peaks usually indicate a stable gait pattern. Irregular peaks, variable peak height, or inconsistent timing may suggest gait instability or possible freezing episodes.
""")

    fig2, ax2 = plt.subplots(figsize=(14, 5))
    ax2.plot(signals["time"], signals["left_force"], label="Left foot force", linewidth=1.5)
    ax2.plot(signals["time"], signals["right_force"], label="Right foot force", linewidth=1.5)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Force")
    ax2.set_title("Left vs Right Foot Force Comparison")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    st.pyplot(fig2)

    st.markdown("""
**Clinical meaning:** This plot compares the loading behavior of the left and right foot. A balanced gait usually shows similar force patterns between both feet. Large differences may indicate asymmetry or abnormal weight transfer.
""")


def plot_pseudo_foot_heatmap(features):
    """
    Footscan-style plantar pressure visualization for BOTH feet.
    """
    heel = float(features.get("heel_load_ratio", 0))
    midfoot = float(features.get("midfoot_load_ratio", 0))
    forefoot = float(features.get("forefoot_load_ratio", 0))

    left_force = float(features.get("left_mean_force", 1))
    right_force = float(features.get("right_mean_force", 1))
    total_force = left_force + right_force + 1e-6

    left_scale = left_force / total_force * 2
    right_scale = right_force / total_force * 2

    def gaussian_2d(X, Y, x0, y0, sx, sy, amp):
        return amp * np.exp(-(((X - x0) ** 2) / (2 * sx ** 2) + ((Y - y0) ** 2) / (2 * sy ** 2)))

    def create_foot_heatmap(scale=1.0, mirror=False):
        nx, ny = 180, 320
        x = np.linspace(-1.0, 1.0, nx)
        y = np.linspace(0.0, 4.2, ny)
        X, Y = np.meshgrid(x, y)

        center_shift = 0.10 * np.sin((Y - 0.4) * 1.2)
        if mirror:
            center_shift = -center_shift

        Xc = X - center_shift

        width = (
            0.30
            + 0.23 * np.exp(-((Y - 0.65) ** 2) / 0.20)
            + 0.34 * np.exp(-((Y - 2.65) ** 2) / 0.55)
            - 0.10 * np.exp(-((Y - 1.60) ** 2) / 0.30)
        )

        mask = (np.abs(Xc) < width) & (Y > 0.22) & (Y < 3.55)

        toe_centers = [-0.42, -0.22, 0.00, 0.22, 0.42]
        toe_radii = [0.13, 0.15, 0.16, 0.14, 0.12]
        toe_mask = np.zeros_like(mask, dtype=bool)
        for tx, tr in zip(toe_centers, toe_radii):
            if mirror:
                tx = -tx
            toe_mask |= (((X - tx) / tr) ** 2 + ((Y - 3.78) / (tr * 1.30)) ** 2) < 1

        mask = mask | toe_mask

        Z = np.zeros_like(X)

        Z += gaussian_2d(X, Y, 0.00, 0.70, 0.28, 0.34, heel * scale)

        mid_x = -0.05 if mirror else 0.05
        Z += gaussian_2d(X, Y, mid_x, 1.65, 0.20, 0.55, midfoot * scale)

        Z += gaussian_2d(X, Y, -0.25 if not mirror else 0.25, 2.70, 0.23, 0.30, forefoot * scale * 0.90)
        Z += gaussian_2d(X, Y, 0.25 if not mirror else -0.25, 2.65, 0.23, 0.30, forefoot * scale * 1.05)
        Z += gaussian_2d(X, Y, 0.00, 2.95, 0.35, 0.22, forefoot * scale * 0.65)

        for tx in [-0.38, -0.18, 0.02, 0.22, 0.42]:
            if mirror:
                tx = -tx
            Z += gaussian_2d(X, Y, tx, 3.72, 0.10, 0.13, forefoot * scale * 0.40)

        Z = np.where(mask, Z, np.nan)

        return Z

    Z_left = create_foot_heatmap(scale=left_scale, mirror=False)
    Z_right = create_foot_heatmap(scale=right_scale, mirror=True)

    vmax = np.nanmax([np.nanmax(Z_left), np.nanmax(Z_right), 1e-6])
    vmin = 0

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 4.7))
    fig.patch.set_facecolor("#0d1117")

    for ax, Z, title in zip(axes, [Z_left, Z_right], ["Left Foot", "Right Foot"]):
        ax.set_facecolor("#0d1117")
        im = ax.imshow(
            Z,
            origin="lower",
            cmap="jet",
            vmin=vmin,
            vmax=vmax,
            interpolation="bilinear",
            extent=[-1, 1, 0, 4.2]
        )
        ax.set_title(title, color="white", fontsize=11, fontweight="bold")
        ax.axis("off")

    symmetry = float(features.get("symmetry_index", 0))
    fig.suptitle(
        f"Regional Load Proxy Visualization\nSymmetry Index: {symmetry:.2f}%",
        color="white",
        fontsize=12,
        fontweight="bold"
    )

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.035, pad=0.03)
    cbar.set_label("Relative Regional Load", color="white", fontsize=8)
    cbar.ax.tick_params(colors="white", labelsize=7)

    st.pyplot(fig, use_container_width=False)

    st.caption(
        "This is a project-specific regional load proxy visualization derived from grouped force-sensor features; it is not a calibrated plantar-pressure image."
    )


def plot_radar_chart(features):
    st.markdown('<div class="section-title">Normalized Feature Profile</div>', unsafe_allow_html=True)

    selected = {
        "Cadence": features.get("cadence", 0),
        "Freeze Index": features.get("freeze_index", 0),
        "Symmetry": features.get("symmetry_index", 0),
        "Force CV": features.get("force_cv", 0),
        "Entropy": features.get("sample_entropy", 0),
        "Arch Proxy": features.get("arch_index_proxy", 0)
    }

    values = np.array(list(selected.values()), dtype=float)
    if np.max(np.abs(values)) > 0:
        values_norm = values / (np.max(np.abs(values)) + 1e-6)
    else:
        values_norm = values

    labels = list(selected.keys())
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    values_closed = np.concatenate([values_norm, [values_norm[0]]])
    angles_closed = angles + [angles[0]]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    ax.plot(angles_closed, values_closed, linewidth=2)
    ax.fill(angles_closed, values_closed, alpha=0.25)
    ax.set_xticks(angles)
    ax.set_xticklabels(labels)
    ax.set_title("Within-Recording Normalized Feature Profile")
    st.pyplot(fig)


def plot_feature_importance_and_local_explanation(features):
    st.markdown('<div class="section-title">Model Feature Importance</div>', unsafe_allow_html=True)
    st.info(
        "This section shows which extracted features were most important to the trained Random Forest model overall."
    )

    if hasattr(model, "feature_importances_"):
        imp = pd.DataFrame({
            "Feature": FEATURE_COLS,
            "Importance": model.feature_importances_
        }).sort_values("Importance", ascending=False).head(12)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.barh(imp["Feature"][::-1], imp["Importance"][::-1])
        ax.set_title("Top Model Feature Importances")
        ax.set_xlabel("Importance")
        st.pyplot(fig)


def plot_dataset_advanced_relationships():
    if TRAIN_DF is None:
        return

    st.markdown('<div class="section-title">Dataset-Level Relationships</div>', unsafe_allow_html=True)

    numeric_cols = [c for c in FEATURE_COLS if c in TRAIN_DF.columns]
    key_cols = [c for c in ["cadence", "freeze_index", "symmetry_index", "force_cv", "sample_entropy", "arch_index_proxy"] if c in numeric_cols]

    if len(key_cols) >= 2:
        corr = TRAIN_DF[key_cols].corr()
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(key_cols)))
        ax.set_yticks(range(len(key_cols)))
        ax.set_xticklabels(key_cols, rotation=45, ha="right")
        ax.set_yticklabels(key_cols)
        for i in range(len(key_cols)):
            for j in range(len(key_cols)):
                ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
        ax.set_title("Correlation Heatmap of Key Features")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        st.pyplot(fig)

    if len(numeric_cols) >= 2 and "label" in TRAIN_DF.columns:
        try:
            X = TRAIN_DF[numeric_cols].fillna(0)
            X_scaled = StandardScaler().fit_transform(X)
            pca = PCA(n_components=2)
            X_pca = pca.fit_transform(X_scaled)
            pca_df = pd.DataFrame({
                "PC1": X_pca[:, 0],
                "PC2": X_pca[:, 1],
                "Label": TRAIN_DF["label"].astype(str)
            })
            fig, ax = plt.subplots(figsize=(8, 6))
            for lab in pca_df["Label"].unique():
                sub = pca_df[pca_df["Label"] == lab]
                ax.scatter(sub["PC1"], sub["PC2"], label=lab, alpha=0.7)
            ax.set_xlabel("PC1")
            ax.set_ylabel("PC2")
            ax.set_title("PCA Visualization of Extracted Gait Features")
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
        except Exception as e:
            st.warning(f"Could not generate PCA plot: {e}")


def display_feature_tables(features):
    """Color-coded clinical feature tables, grouped and checked against reference ranges."""
    st.markdown('<div class="section-title">Clinical Feature Tables</div>', unsafe_allow_html=True)
    tabs = st.tabs(list(FEATURE_GROUPS.keys()))
    for tab, (group_name, cols) in zip(tabs, FEATURE_GROUPS.items()):
        with tab:
            rows = []
            for c in cols:
                if c in FEATURE_COLS or c in features:
                    value = float(features.get(c, 0))
                    meaning, clinical_use = FEATURE_EXPLANATIONS.get(c, (c, ""))
                    rows.append({
                        "Feature": c,
                        "Value": round(value, 4),
                        "Status": get_feature_status(c, value),
                        "Reference range": get_range_hint(c) or "Not defined",
                        "Meaning": meaning,
                    })
            df = pd.DataFrame(rows)
            if not df.empty:
                st.dataframe(style_status_table(df), use_container_width=True, hide_index=True)


# ==============================
# Refined Interface Components
# ==============================
def display_data_overview(df, signals, features):
    """Show the uploaded-recording overview."""
    st.markdown('<div class="section-title">1. Data Overview</div>', unsafe_allow_html=True)

    fs = int(signals.get("fs", 100))
    n_samples = len(signals.get("time", []))
    duration = ((n_samples - 1) / fs) if n_samples > 1 else 0.0

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric("Recording Duration", f"{duration:.1f} s")

    with c2:
        # Informational project specification only.
        # This value does not restrict file reading.
        st.metric("Physical Force Sensors", "16")
        st.caption("8 sensors per foot")

    with c3:
        st.metric("Sampling Frequency", f"{fs} Hz")

    with c4:
        st.metric("Detected Steps", int(features.get("steps", 0)))

    st.caption(
        "Project sensor specification: 16 physical force sensors (8 per foot). "
        "This displayed specification does not restrict uploaded-file column count."
    )


def display_key_indicators(features):
    """Compact display of key extracted gait indicators without class labels."""
    st.markdown('<div class="section-title">2. Key Gait Indicators</div>', unsafe_allow_html=True)

    key_feats = ["freeze_index", "symmetry_index", "cadence", "force_cv"]
    cols = st.columns(len(key_feats))

    for col, feat in zip(cols, key_feats):
        value = float(features.get(feat, 0))
        label = FEATURE_EXPLANATIONS.get(feat, (feat, ""))[0]

        with col:
            st.markdown(
                f"""
                <div style="background-color:#f7f9fc; border:1px solid #e3e9f2;
                            border-radius:12px; padding:12px 10px; text-align:center;">
                    <div style="font-size:13px; color:#333; font-weight:600;">{label}</div>
                    <div style="font-size:22px; font-weight:800; color:#14345c;">{value:.2f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.caption(
        "These values are extracted directly from the uploaded recording. "
        "They are descriptive indicators; the final model prediction uses all 28 features together."
    )


def display_compact_feature_analysis(features):
    """Display extracted features descriptively without class-colored interpretation."""
    st.markdown('<div class="section-title">3. Feature Analysis</div>', unsafe_allow_html=True)

    compact_groups = {
        "Temporal": ["steps", "avg_step_time", "std_step_time", "step_time_cv", "cadence"],
        "Force": ["mean_total_force", "max_total_force", "min_total_force", "rms_total_force", "force_cv"],
        "Symmetry": ["symmetry_index", "left_right_ratio"],
        "FOG and Frequency": ["freeze_index", "freezing_power", "dominant_frequency", "sample_entropy"],
        "Plantar Load Proxy": ["heel_load_ratio", "midfoot_load_ratio", "forefoot_load_ratio", "arch_index_proxy"],
    }

    tabs = st.tabs(list(compact_groups.keys()))
    for tab, (group_name, cols) in zip(tabs, compact_groups.items()):
        with tab:
            rows = []
            for col in cols:
                value = float(features.get(col, 0))
                meaning, scientific_use = FEATURE_EXPLANATIONS.get(col, (col, ""))

                rows.append({
                    "Feature": col,
                    "Value": round(value, 4),
                    "Meaning": meaning,
                    "Scientific relevance": scientific_use,
                })

            df = pd.DataFrame(rows)
            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

    st.caption(
        "This table presents the extracted gait features descriptively. "
        "The final classification is produced by the Random Forest model using all 28 features together."
    )


def display_final_result(features, prediction, probabilities, classes, confidence, filename_prefix="gait_analysis_report"):
    """Display the trained model classification only at the end."""
    st.markdown('<div class="section-title">4. Final AI Classification Result</div>', unsafe_allow_html=True)

    label_map = {
        "Normal": "Normal Gait Pattern",
        "Parkinson": "Parkinsonian Gait Pattern",
        "Parkinson_FOG": "Parkinsonian Gait Pattern with Freezing of Gait",
    }
    pretty_prediction = label_map.get(prediction, str(prediction))

    st.markdown(
        f"""
        <div class="report-box">
            <div style="font-size:12px;color:#718196;font-weight:800;letter-spacing:.10em;text-transform:uppercase;margin-bottom:8px;">
                AI Classification Result
            </div>
            <div style="font-size:31px;font-weight:900;color:#0b2341;line-height:1.2;">
                {pretty_prediction}
            </div>
            <div style="margin-top:15px;display:inline-block;padding:7px 12px;border-radius:999px;
                        background:#edf6fb;color:#153d69;font-size:14px;font-weight:800;">
                Model confidence: {confidence * 100:.2f}%
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    prob_df = pd.DataFrame(
        {"Class": classes, "Probability": probabilities}
    ).set_index("Class")
    st.subheader("Class Probabilities")
    st.bar_chart(prob_df)

    st.subheader("Model Interpretation")
    if prediction == "Normal":
        st.success(
            "The combined 28-feature pattern is most consistent with the model's Normal class."
        )
    elif prediction == "Parkinson":
        st.warning(
            "The combined 28-feature pattern is most consistent with the model's Parkinson class."
        )
    else:
        st.error(
            "The combined 28-feature pattern is most consistent with the model's Parkinson_FOG class."
        )

    st.info(
        "Research-use notice: This software is an educational decision-support prototype. "
        "The model output should be interpreted together with appropriate clinical assessment."
    )

    report_text = build_report(features, prediction, confidence)

    st.markdown('<div class="section-title">Analysis Report</div>', unsafe_allow_html=True)
    with st.expander("View full report text", expanded=False):
        st.text_area("Report", report_text, height=380, label_visibility="collapsed")

    render_report_actions(report_text, filename_prefix=filename_prefix)


# ==============================
# UI Header
# ==============================
st.markdown(
    """
    <div class="gg-hero">
        <div class="gg-eyebrow">Biomedical Engineering Graduation Project</div>
        <div class="gg-brand">GaitGuard</div>
        <div class="gg-project-title">
            A Machine Learning-Based System for Parkinson's Disease and
            Freezing of Gait Classification
        </div>
        <div class="gg-student-row">
            <span class="gg-chip">Student: نورس علي محمد عبد السلام</span>
            <span class="gg-chip">ID: 2200209263</span>
            <span class="gg-chip">Machine Learning</span>
            <span class="gg-chip">vGRF Gait Analysis</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="gg-stats">
        <div class="gg-stat">
            <div class="gg-stat-value">3</div>
            <div class="gg-stat-label">Classification Classes</div>
        </div>
        <div class="gg-stat">
            <div class="gg-stat-value">28</div>
            <div class="gg-stat-label">Extracted Gait Features</div>
        </div>
        <div class="gg-stat">
            <div class="gg-stat-value">100 Hz</div>
            <div class="gg-stat-label">Sampling Frequency</div>
        </div>
        <div class="gg-stat">
            <div class="gg-stat-value">16</div>
            <div class="gg-stat-label">Physical Force Sensors</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================
# Sidebar
# ==============================
st.sidebar.markdown(
    """
    <div class="gg-side-card">
        <div class="gg-side-brand">GaitGuard</div>
        <div class="gg-side-muted">
            Parkinson's Disease & Freezing of Gait Classification
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.sidebar.markdown("### Analysis Mode")
mode = st.sidebar.radio("Select input method", ["Upload Gait File", "Manual Feature Testing"])
st.sidebar.caption("The final model classification is displayed at the end of the workflow.")

with st.sidebar.expander("Feature Guide"):
    guide_df = pd.DataFrame([
        {"Feature": key, "Meaning": val[0], "Clinical Interpretation": val[1]}
        for key, val in FEATURE_EXPLANATIONS.items()
    ])
    st.dataframe(guide_df, use_container_width=True, hide_index=True)


if st.sidebar.button("🔎 View Full Feature Guide", use_container_width=True):
    show_full_feature_guide()


# ==============================
# Upload Mode
# ==============================
if mode == "Upload Gait File":
    st.markdown('<div class="section-title">Start a New Gait Analysis</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload a TXT or CSV gait recording", type=["txt", "csv"])

    if uploaded_file is None:
        st.info("Upload a gait recording to begin automated signal processing, feature extraction, and classification.")
    else:
        try:
            df = read_uploaded_gait_file(uploaded_file)
            features, signals = extract_advanced_features_from_df(df)
            X_input = prepare_model_input(features)

            prediction = model.predict(X_input)[0]
            probabilities = model.predict_proba(X_input)[0]
            classes = model.classes_
            confidence = float(np.max(probabilities))

            # Logical, progressive flow: overview -> key indicators -> signals -> features -> interpretation -> result
            display_data_overview(df, signals, features)
            display_key_indicators(features)
            plot_signal_visualization(signals)

            st.markdown('<div class="section-title">Regional Load Visualization</div>', unsafe_allow_html=True)
            plot_pseudo_foot_heatmap(features)

            display_compact_feature_analysis(features)
            plot_radar_chart(features)
            plot_feature_importance_and_local_explanation(features)

            with st.expander("Additional Dataset-Level Analysis"):
                plot_dataset_advanced_relationships()

            st.divider()
            display_final_result(
                features, prediction, probabilities, classes, confidence,
                filename_prefix="gait_report_upload",
            )

        except Exception as e:
            st.error(f"Could not analyze this file: {e}")


# ==============================
# Manual Mode
# ==============================
if mode == "Manual Feature Testing":
    st.markdown('<div class="section-title">Scientific Feature Explorer</div>', unsafe_allow_html=True)

    st.markdown(
        """
        <div class="study-banner">
        <strong>Scientific Feature Explorer.</strong> Use this mode to study how changes in extracted gait
        features influence the trained model. It is designed for educational and research exploration,
        not for entering a real patient's clinical measurements.
        </div>
        """,
        unsafe_allow_html=True,
    )

    profile_choice = st.selectbox(
        "Initialize manual values from:",
        [
            "Overall project median",
            "Normal median",
            "Parkinson median",
            "Parkinson_FOG median",
        ],
        key="manual_profile_choice",
        help="Selecting a different profile reloads all 28 feature inputs using the median values of that project class."
    )

    if TRAIN_DF is not None:
        numeric_feature_cols = [c for c in FEATURE_COLS if c in TRAIN_DF.columns]

        if profile_choice == "Normal median":
            base_series = TRAIN_DF.loc[
                TRAIN_DF["label"] == "Normal", numeric_feature_cols
            ].median(numeric_only=True)
        elif profile_choice == "Parkinson median":
            base_series = TRAIN_DF.loc[
                TRAIN_DF["label"] == "Parkinson", numeric_feature_cols
            ].median(numeric_only=True)
        elif profile_choice == "Parkinson_FOG median":
            base_series = TRAIN_DF.loc[
                TRAIN_DF["label"] == "Parkinson_FOG", numeric_feature_cols
            ].median(numeric_only=True)
        else:
            base_series = TRAIN_DF[numeric_feature_cols].median(numeric_only=True)

        base_values = {
            col: float(base_series.get(col, 0.0))
            for col in FEATURE_COLS
        }
    else:
        base_values = {col: 0.0 for col in FEATURE_COLS}

    previous_profile = st.session_state.get("_last_manual_profile")

    if previous_profile != profile_choice:
        for col in FEATURE_COLS:
            st.session_state[f"manual_{col}"] = float(base_values.get(col, 0.0))

        st.session_state["_last_manual_profile"] = profile_choice
        st.session_state.pop("_manual_result", None)

    manual_features = {}

    manual_groups = {
        "Temporal": ["steps", "avg_step_time", "std_step_time", "step_time_cv", "cadence"],
        "Force": [
            "mean_total_force", "max_total_force", "min_total_force",
            "std_total_force", "rms_total_force", "force_range", "force_cv"
        ],
        "Symmetry": [
            "left_mean_force", "right_mean_force",
            "symmetry_index", "left_right_ratio"
        ],
        "Plantar Proxy": [
            "heel_load_proxy", "midfoot_load_proxy", "forefoot_load_proxy",
            "heel_load_ratio", "midfoot_load_ratio",
            "forefoot_load_ratio", "arch_index_proxy"
        ],
        "FOG and Frequency": [
            "freeze_index", "freezing_power", "locomotor_power",
            "dominant_frequency", "sample_entropy"
        ],
    }

    tabs = st.tabs(list(manual_groups.keys()))

    for tab, (group_name, cols) in zip(tabs, manual_groups.items()):
        with tab:
            for col in cols:
                if col in FEATURE_COLS:
                    meaning, clinical_use = FEATURE_EXPLANATIONS.get(col, (col, ""))
                    widget_key = f"manual_{col}"

                    manual_features[col] = st.number_input(
                        col,
                        help=f"{meaning}. {clinical_use}",
                        key=widget_key,
                    )

                    st.caption(f"{meaning}. {clinical_use}")

    st.caption(
        f"Current starting profile: {profile_choice}. "
        "You can change any individual feature after loading the profile."
    )

    if st.button("Analyze Manual Features", type="primary"):
        X_manual = prepare_model_input(manual_features)
        prediction = model.predict(X_manual)[0]
        probabilities = model.predict_proba(X_manual)[0]
        classes = model.classes_
        confidence = float(np.max(probabilities))

        st.session_state["_manual_result"] = {
            "features": manual_features.copy(),
            "prediction": prediction,
            "probabilities": probabilities,
            "classes": classes,
            "confidence": confidence,
        }

    if "_manual_result" in st.session_state:
        result = st.session_state["_manual_result"]

        display_key_indicators(result["features"])
        display_compact_feature_analysis(result["features"])

        st.markdown(
            '<div class="section-title">Regional Load Visualization</div>',
            unsafe_allow_html=True
        )
        plot_pseudo_foot_heatmap(result["features"])

        plot_radar_chart(result["features"])
        plot_feature_importance_and_local_explanation(result["features"])

        st.divider()

        display_final_result(
            result["features"],
            result["prediction"],
            result["probabilities"],
            result["classes"],
            result["confidence"],
            filename_prefix="gait_report_manual_study",
        )


st.markdown(
    """
    <div class="gg-footer">
        <strong>GaitGuard</strong> · Machine Learning-Based Parkinson's Disease and Freezing of Gait Classification<br>
        Graduation Project · نورس علي محمد عبد السلام · 2200209263
    </div>
    """,
    unsafe_allow_html=True,
)
