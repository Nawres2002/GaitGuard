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
    page_title="Advanced Gait Analysis Dashboard",
    page_icon="🦶",
    layout="wide"
)


# ==============================
# Styling
# ==============================
st.markdown("""
<style>
.main {background-color: #f7f9fc;}
.big-title {font-size: 34px; font-weight: 800; color: #14345c;}
.subtitle {font-size: 17px; color: #4d5b6a;}
.section-title {font-size: 24px; font-weight: 700; color: #14345c; margin-top: 26px; margin-bottom: 6px;
    border-bottom: 2px solid #e3e9f2; padding-bottom: 6px;}
.small-note {font-size: 14px; color: #5a6673;}
.report-box {background-color: #ffffff; padding: 20px; border-radius: 14px; border-left: 6px solid #14345c; box-shadow: 0px 2px 10px rgba(0,0,0,0.06);}
.info-box {background-color:#ffffff; padding:16px 20px; border-radius:12px; border:1px solid #e3e9f2; box-shadow:0px 2px 8px rgba(0,0,0,0.04);}
.study-banner {background-color:#eef4ff; border:1px solid #c7d7f5; border-radius:12px; padding:14px 18px; color:#1e3a63; font-size:14.5px; margin-bottom:12px;}
.badge {padding:6px 16px; border-radius:20px; font-weight:700; font-size:14px; display:inline-block;}
.badge-low {background:#d4f7dc; color:#14532d;}
.badge-moderate {background:#fff3cd; color:#7a5b00;}
.badge-high {background:#f8d7da; color:#7a1f2b;}
.legend-dot {display:inline-block; width:11px; height:11px; border-radius:50%; margin-right:6px;}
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
    "sample_entropy": ("Signal complexity measure", "Reflects regularity or complexity of gait signal.")
}


# ==============================
# Approximate Reference Ranges (educational use only)
# mode: "low"  -> values BELOW the threshold are concerning
#       "high" -> values ABOVE the threshold are concerning
#       "range"-> values OUTSIDE [low, high] are concerning
# ==============================
FEATURE_RANGES = {
    "cadence":          (90,   130, "steps/min", "low"),
    "step_time_cv":     (0,    0.05, "",          "high"),
    "symmetry_index":   (0,    10,  "%",          "high"),
    "force_cv":         (0,    0.30, "",          "high"),
    "freeze_index":      (0,   1.0, "",           "high"),   # special-cased below (1.0-1.5 caution, >1.5 high)
    "sample_entropy":   (0.05, 0.35, "",          "range"),
    "arch_index_proxy": (0.15, 0.30, "",          "range"),
    "dominant_frequency": (0.5, 3.0, "Hz",        "range"),
}

STATUS_COLOR = {
    "Normal":               "#d4f7dc",
    "Low":                  "#fff3cd",
    "Very Low \u26a0\ufe0f": "#f8d7da",
    "Elevated":              "#fff3cd",
    "High Risk \u26a0\ufe0f": "#f8d7da",
    "Out of range":          "#fff3cd",
    "Far out of range \u26a0\ufe0f": "#f8d7da",
    "N/A":                   "#e9ecef",
    "\u2014":                "#ffffff",
}


def get_feature_status(col, value):
    """Return a short status label for a feature value based on approximate reference ranges.
    These ranges are indicative and intended for educational exploration, not diagnosis."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "N/A"

    if col not in FEATURE_RANGES:
        return "\u2014"

    low, high, unit, mode = FEATURE_RANGES[col]

    if mode == "low":
        if value < low * 0.8:
            return "Very Low \u26a0\ufe0f"
        elif value < low:
            return "Low"
        return "Normal"

    if mode == "high":
        if col == "freeze_index":
            if value > 1.5:
                return "High Risk \u26a0\ufe0f"
            elif value > 1.0:
                return "Elevated"
            return "Normal"
        if value > high * 1.5:
            return "High Risk \u26a0\ufe0f"
        elif value > high:
            return "Elevated"
        return "Normal"

    if mode == "range":
        if low <= value <= high:
            return "Normal"
        elif value < low * 0.5 or value > high * 1.5:
            return "Far out of range \u26a0\ufe0f"
        return "Out of range"

    return "\u2014"


def get_range_hint(col):
    """Human-readable reference-range hint for a given feature, shown next to manual inputs."""
    if col not in FEATURE_RANGES:
        return ""
    low, high, unit, mode = FEATURE_RANGES[col]
    if mode == "low":
        return f"Typical reference: above ~{low} {unit}. A markedly lower value may reflect Parkinsonian bradykinesia (slowed gait)."
    if mode == "high":
        if col == "freeze_index":
            return "Typical reference: below 1.0. 1.0-1.5 = caution zone. Above 1.5 = high risk of Freezing of Gait (FOG)."
        return f"Typical reference: below ~{high} {unit}. Higher values are more often seen in Parkinsonian / unstable gait."
    if mode == "range":
        return f"Typical reference range: {low} - {high} {unit}."
    return ""


def style_status_table(df, value_col="Value", status_col="Status"):
    """Return a pandas Styler that colors the Value cell according to the Status column."""
    def highlight(row):
        color = STATUS_COLOR.get(row.get(status_col, ""), "#ffffff")
        return [f"background-color:{color}" if c == value_col else "" for c in row.index]
    return df.style.apply(highlight, axis=1)


def risk_badge_html(risk_level):
    cls = {"Low": "badge-low", "Moderate": "badge-moderate", "High": "badge-high"}.get(risk_level, "badge-moderate")
    return f'<span class="badge {cls}">{risk_level} risk</span>'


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
    df = pd.read_csv(uploaded_file, sep=r"\s+", header=None, engine="python", encoding="latin1")
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna(axis=0, how="all")
    df = df.dropna(axis=1, how="all")
    if df.shape[1] < 3:
        raise ValueError("The file must contain a time column and at least two sensor columns.")
    return df


def extract_advanced_features_from_df(df):
    time = df.iloc[:, 0].to_numpy(dtype=float)
    data = df.iloc[:, 1:].to_numpy(dtype=float)
    data = np.nan_to_num(data)

    if data.shape[1] >= 16:
        left_sensors = data[:, 0:8]
        right_sensors = data[:, 8:16]
    else:
        mid = data.shape[1] // 2
        left_sensors = data[:, :mid]
        right_sensors = data[:, mid:]

    left_force = np.sum(left_sensors, axis=1)
    right_force = np.sum(right_sensors, axis=1)
    total_force = left_force + right_force

    total_force_smooth = pd.Series(total_force).rolling(window=10, min_periods=1).mean().to_numpy()

    peaks, _ = find_peaks(total_force_smooth, height=np.mean(total_force_smooth), distance=50)
    steps = len(peaks)

    if len(peaks) > 1:
        step_times = np.diff(time[peaks])
        avg_step_time = np.mean(step_times)
        std_step_time = np.std(step_times)
        step_time_cv = std_step_time / avg_step_time if avg_step_time != 0 else 0
        duration = time[peaks[-1]] - time[peaks[0]]
        cadence = (steps / duration) * 60 if duration > 0 else 0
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
    symmetry_index = abs(left_mean_force - right_mean_force) / (left_mean_force + right_mean_force + 1e-6) * 100
    left_right_ratio = left_mean_force / (right_mean_force + 1e-6)

    left_heel = np.mean(left_sensors[:, 0:4]) if left_sensors.shape[1] >= 4 else np.mean(left_sensors)
    left_midfoot = np.mean(left_sensors[:, 4:5]) if left_sensors.shape[1] >= 5 else 0
    left_forefoot = np.mean(left_sensors[:, 5:8]) if left_sensors.shape[1] >= 8 else 0

    right_heel = np.mean(right_sensors[:, 0:4]) if right_sensors.shape[1] >= 4 else np.mean(right_sensors)
    right_midfoot = np.mean(right_sensors[:, 4:5]) if right_sensors.shape[1] >= 5 else 0
    right_forefoot = np.mean(right_sensors[:, 5:8]) if right_sensors.shape[1] >= 8 else 0

    heel_load_proxy = left_heel + right_heel
    midfoot_load_proxy = left_midfoot + right_midfoot
    forefoot_load_proxy = left_forefoot + right_forefoot
    total_proxy = heel_load_proxy + midfoot_load_proxy + forefoot_load_proxy + 1e-6

    heel_load_ratio = heel_load_proxy / total_proxy
    midfoot_load_ratio = midfoot_load_proxy / total_proxy
    forefoot_load_ratio = forefoot_load_proxy / total_proxy
    arch_index_proxy = midfoot_load_proxy / total_proxy

    fi, freezing_power, locomotor_power = freeze_index(total_force_smooth)

    if len(total_force_smooth) > 20:
        f, pxx = welch(total_force_smooth, fs=100, nperseg=min(256, len(total_force_smooth)))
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
        "sample_entropy": sample_entropy
    }

    signals = {
        "time": time,
        "left_force": left_force,
        "right_force": right_force,
        "total_force": total_force,
        "total_force_smooth": total_force_smooth,
        "peaks": peaks
    }

    return features, signals


def prepare_model_input(features):
    row = {col: features.get(col, 0) for col in FEATURE_COLS}
    return pd.DataFrame([row])


def get_risk_level(prediction, confidence, freeze_idx, symmetry_idx):
    if prediction == "Parkinson_FOG" or freeze_idx > 1.5:
        return "High"
    if prediction == "Parkinson" or symmetry_idx > 10 or confidence > 0.65:
        return "Moderate"
    return "Low"


def clinical_interpretation(features, prediction):
    notes = []
    if features.get("freeze_index", 0) > 1.5:
        notes.append("Freeze Index is elevated, suggesting possible freezing-related frequency components.")
    else:
        notes.append("Freeze Index is not markedly elevated in this recording.")

    if features.get("symmetry_index", 0) > 10:
        notes.append("Left-right force asymmetry is increased, indicating possible imbalance or abnormal weight transfer.")
    else:
        notes.append("Left-right force symmetry appears relatively acceptable.")

    if features.get("force_cv", 0) > 0.35:
        notes.append("Force variability is increased, which may reflect unstable gait control.")
    else:
        notes.append("Force variability appears relatively controlled.")

    if features.get("midfoot_load_ratio", 0) > 0.35:
        notes.append("Midfoot loading proxy is increased; this may indicate altered plantar load distribution.")
    else:
        notes.append("Midfoot loading proxy is not markedly increased.")

    if prediction == "Normal":
        notes.append("The overall feature pattern is most consistent with normal gait.")
    elif prediction == "Parkinson":
        notes.append("The overall feature pattern is consistent with Parkinsonian gait characteristics.")
    elif prediction == "Parkinson_FOG":
        notes.append("The overall feature pattern suggests Parkinsonian gait with possible freezing of gait behavior.")

    return notes


def build_report(features, prediction, confidence, risk_level, notes, patient_note=""):
    header_note = f"\nNote: {patient_note}\n" if patient_note else ""
    return f"""
ADVANCED CLINICAL GAIT ANALYSIS REPORT
======================================
{header_note}
1. Final Prediction
-------------------
The system classified this gait pattern as: {prediction}
Model confidence: {confidence * 100:.2f}%
Clinical risk level: {risk_level}

2. Why This Result?
-------------------
This decision was influenced by multiple vGRF-derived gait biomarkers:
- Freeze Index: {features.get('freeze_index', 0):.3f}
- Symmetry Index: {features.get('symmetry_index', 0):.2f}%
- Cadence: {features.get('cadence', 0):.2f} steps/min
- Force Variability: {features.get('force_cv', 0):.3f}
- Arch Index Proxy: {features.get('arch_index_proxy', 0):.3f}

3. Scientific Meaning
---------------------
The analysis is based on vertical ground reaction force signals recorded during walking.
Temporal features describe gait rhythm and step timing. Force features describe the
loading pattern applied by both feet. Symmetry features compare left and right foot
behavior, while frequency-domain features such as Freeze Index help identify possible
freezing-related components.

4. Clinical Observations
------------------------
{chr(10).join(['- ' + note for note in notes])}

5. Clinical Recommendation
--------------------------
This output is intended as a clinical decision-support result and not as a final medical
diagnosis. The result should be interpreted alongside physical examination, neurological
assessment, and physiotherapy evaluation. Follow-up recordings can be used to monitor
progression or response to treatment.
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
    st.markdown('<div class="section-title">Signal Visualization</div>', unsafe_allow_html=True)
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
        f"Plantar Pressure Images - Footscan-Style View\nSymmetry Index: {symmetry:.2f}%",
        color="white",
        fontsize=12,
        fontweight="bold"
    )

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.035, pad=0.03)
    cbar.set_label("Relative Pressure / Load", color="white", fontsize=8)
    cbar.ax.tick_params(colors="white", labelsize=7)

    st.pyplot(fig, use_container_width=False)

    st.caption(
        "This visualization displays both feet in a Footscan-style heatmap using the available load features."
    )


def plot_radar_chart(features):
    st.markdown('<div class="section-title">Clinical Radar Profile</div>', unsafe_allow_html=True)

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
    ax.set_title("Normalized Clinical Feature Profile")
    st.pyplot(fig)


def plot_feature_importance_and_local_explanation(features):
    st.markdown('<div class="section-title">Model Explainability</div>', unsafe_allow_html=True)
    st.info("This section shows which features are most important to the trained Random Forest model and which patient features are most influential in this case.")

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

    if TRAIN_DF is not None:
        numeric_cols = [c for c in FEATURE_COLS if c in TRAIN_DF.columns]
        means = TRAIN_DF[numeric_cols].mean(numeric_only=True)
        stds = TRAIN_DF[numeric_cols].std(numeric_only=True).replace(0, 1)
        z_scores = []
        for col in numeric_cols:
            z = abs((features.get(col, 0) - means[col]) / (stds[col] + 1e-6))
            z_scores.append((col, z, features.get(col, 0)))
        local_df = pd.DataFrame(z_scores, columns=["Feature", "Deviation score", "Patient value"]).sort_values("Deviation score", ascending=False).head(10)
        st.subheader("Most Deviated Patient Features Compared with Dataset Average")
        st.dataframe(local_df, use_container_width=True, hide_index=True)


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
    """Show recording information before any diagnostic output."""
    st.markdown('<div class="section-title">1. Data Overview</div>', unsafe_allow_html=True)

    duration = 0.0
    if len(signals.get("time", [])) > 1:
        duration = float(signals["time"][-1] - signals["time"][0])

    sensor_count = max(int(df.shape[1] - 1), 0)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Recording Duration", f"{duration:.1f} s")
    with c2:
        st.metric("Sensor Channels", sensor_count)
    with c3:
        st.metric("Sampling Frequency", "100 Hz")
    with c4:
        st.metric("Detected Steps", int(features.get("steps", 0)))

    st.caption(
        "This summary describes the uploaded recording only. "
        "The diagnostic result is intentionally presented at the end of the analysis."
    )


def display_key_indicators(features):
    """Compact, always-visible row of the most clinically relevant indicators, color-coded."""
    st.markdown('<div class="section-title">2. Key Clinical Indicators</div>', unsafe_allow_html=True)

    key_feats = ["freeze_index", "symmetry_index", "cadence", "force_cv"]
    cols = st.columns(len(key_feats))
    for col, feat in zip(cols, key_feats):
        value = features.get(feat, 0)
        status = get_feature_status(feat, value)
        color = STATUS_COLOR.get(status, "#e9ecef")
        label = FEATURE_EXPLANATIONS.get(feat, (feat, ""))[0]
        with col:
            st.markdown(
                f"""
                <div style="background-color:{color}; border-radius:12px; padding:12px 10px; text-align:center;">
                    <div style="font-size:13px; color:#333; font-weight:600;">{label}</div>
                    <div style="font-size:22px; font-weight:800; color:#14345c;">{value:.2f}</div>
                    <div style="font-size:12px; color:#333;">{status}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    st.caption(
        "Green = within typical reference range · Yellow = elevated / caution · Red = high risk / far out of range. "
        "Ranges are approximate and for educational guidance only."
    )


def display_compact_feature_analysis(features):
    """Show clinically useful feature groups with color-coded status against reference ranges."""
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
                meaning, clinical_use = FEATURE_EXPLANATIONS.get(col, (col, ""))
                rows.append({
                    "Feature": col,
                    "Value": round(value, 4),
                    "Status": get_feature_status(col, value),
                    "Meaning": meaning,
                    "Clinical relevance": clinical_use,
                })
            df = pd.DataFrame(rows)
            st.dataframe(style_status_table(df), use_container_width=True, hide_index=True)


def display_clinical_interpretation_only(features):
    """Present feature-based observations without showing the model diagnosis."""
    st.markdown('<div class="section-title">4. Clinical Interpretation of Gait Features</div>', unsafe_allow_html=True)

    observations = []
    if features.get("freeze_index", 0) > 1.5:
        observations.append("Elevated Freeze Index, indicating stronger freezing-related frequency components.")
    else:
        observations.append("Freeze Index is not markedly elevated in this recording.")

    if features.get("symmetry_index", 0) > 10:
        observations.append("Increased left-right force asymmetry, suggesting altered weight transfer.")
    else:
        observations.append("Left-right force symmetry is relatively preserved.")

    if features.get("force_cv", 0) > 0.35:
        observations.append("Increased force variability, which may reflect reduced gait stability.")
    else:
        observations.append("Force variability is relatively controlled.")

    if features.get("cadence", 0) > 0:
        observations.append(f"Detected cadence: {features.get('cadence', 0):.2f} steps/min.")

    for item in observations:
        st.markdown(f"- {item}")

    st.caption(
        "These observations describe signal-derived gait characteristics and do not represent a final medical diagnosis."
    )


def display_final_result(features, prediction, probabilities, classes, confidence, risk_level, filename_prefix="gait_clinical_report"):
    """Display all diagnosis-related content only at the end of the page."""
    st.markdown('<div class="section-title">5. Final AI Classification Result</div>', unsafe_allow_html=True)

    label_map = {
        "Normal": "Normal Gait Pattern",
        "Parkinson": "Parkinsonian Gait Pattern",
        "Parkinson_FOG": "Parkinsonian Gait Pattern with Freezing of Gait",
    }
    pretty_prediction = label_map.get(prediction, str(prediction))

    st.markdown(
        f"""
        <div class="report-box">
            <div style="font-size:15px;color:#5a6673;margin-bottom:6px;">Predicted gait class</div>
            <div style="font-size:30px;font-weight:800;color:#14345c;">{pretty_prediction}</div>
            <div style="margin-top:12px;font-size:16px; display:flex; align-items:center; gap:14px;">
                <span>Confidence: <strong>{confidence * 100:.2f}%</strong></span>
                {risk_badge_html(risk_level)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    prob_df = pd.DataFrame({"Class": classes, "Probability": probabilities}).set_index("Class")
    st.subheader("Class Probabilities")
    st.bar_chart(prob_df)

    st.subheader("Clinical Recommendation")
    if prediction == "Normal":
        st.success(
            "The analyzed recording is most consistent with the model's normal-gait class. "
            "Further evaluation may still be considered when symptoms or clinical concerns are present."
        )
    elif prediction == "Parkinson":
        st.warning(
            "The recording contains gait characteristics associated with the model's Parkinson class. "
            "A neurological examination and professional gait assessment are recommended."
        )
    else:
        st.error(
            "The recording contains gait characteristics associated with Parkinsonian gait and possible freezing behavior. "
            "Clinical evaluation by a neurologist or movement-disorders specialist is recommended."
        )

    st.info(
        "Research-use notice: This software is an educational decision-support prototype. "
        "It is not a certified medical device and must not replace diagnosis by a qualified clinician."
    )

    notes = clinical_interpretation(features, prediction)
    report_text = build_report(features, prediction, confidence, risk_level, notes)

    st.markdown('<div class="section-title">Generated Clinical Report</div>', unsafe_allow_html=True)
    with st.expander("View full report text", expanded=False):
        st.text_area("Report", report_text, height=380, label_visibility="collapsed")
    render_report_actions(report_text, filename_prefix=filename_prefix)


# ==============================
# UI Header
# ==============================
st.markdown('<div class="big-title">Advanced Gait Analysis Dashboard</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">AI-Based Analysis of vGRF Gait Signals for Parkinsonian and Freezing-of-Gait Pattern Classification</div>',
    unsafe_allow_html=True
)

st.divider()


# ==============================
# Sidebar
# ==============================
st.sidebar.title("Analysis Mode")
mode = st.sidebar.radio("Select input method", ["Upload Gait File", "Manual Feature Testing"])
st.sidebar.caption("Diagnostic and clinician-related outputs are displayed at the end of the workflow.")

with st.sidebar.expander("Color Legend"):
    st.markdown(
        """
        <div><span class="legend-dot" style="background:#d4f7dc;"></span> Normal / within reference range</div>
        <div><span class="legend-dot" style="background:#fff3cd;"></span> Elevated / caution</div>
        <div><span class="legend-dot" style="background:#f8d7da;"></span> High risk / far out of range</div>
        """,
        unsafe_allow_html=True,
    )

with st.sidebar.expander("Feature Guide"):
    guide_df = pd.DataFrame([
        {"Feature": key, "Meaning": val[0], "Clinical Interpretation": val[1]}
        for key, val in FEATURE_EXPLANATIONS.items()
    ])
    st.dataframe(guide_df, use_container_width=True, hide_index=True)


# ==============================
# Upload Mode
# ==============================
if mode == "Upload Gait File":
    st.markdown('<div class="section-title">Upload Gait Recording</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload a gait recording", type=["txt", "csv"])

    if uploaded_file is None:
        st.info("Upload a .txt or .csv vGRF recording to begin the analysis.")
    else:
        try:
            df = read_uploaded_gait_file(uploaded_file)
            features, signals = extract_advanced_features_from_df(df)
            X_input = prepare_model_input(features)

            prediction = model.predict(X_input)[0]
            probabilities = model.predict_proba(X_input)[0]
            classes = model.classes_
            confidence = float(np.max(probabilities))
            risk_level = get_risk_level(
                prediction,
                confidence,
                features.get("freeze_index", 0),
                features.get("symmetry_index", 0),
            )

            # Logical, progressive flow: overview -> key indicators -> signals -> features -> interpretation -> result
            display_data_overview(df, signals, features)
            display_key_indicators(features)
            plot_signal_visualization(signals)

            st.markdown('<div class="section-title">Plantar Load Visualization</div>', unsafe_allow_html=True)
            plot_pseudo_foot_heatmap(features)

            display_compact_feature_analysis(features)
            plot_radar_chart(features)
            plot_feature_importance_and_local_explanation(features)

            with st.expander("Additional Dataset-Level Analysis"):
                plot_dataset_advanced_relationships()

            display_clinical_interpretation_only(features)

            st.divider()
            display_final_result(
                features, prediction, probabilities, classes, confidence, risk_level,
                filename_prefix="gait_report_upload",
            )

        except Exception as e:
            st.error(f"Could not analyze this file: {e}")


# ==============================
# Manual Mode
# ==============================
if mode == "Manual Feature Testing":
    st.markdown('<div class="section-title">Manual Feature Entry</div>', unsafe_allow_html=True)

    st.markdown(
        """
        <div class="study-banner">
        \U0001f52c <strong>Scientific / educational use.</strong> This mode is intended to let you study how each
        individual gait biomarker influences the model's classification - it is <strong>not</strong> a real patient
        recording and should not be used to draw conclusions about an actual patient. To analyze a real recording,
        use <strong>"Upload Gait File"</strong> instead. Reference ranges shown below each field are approximate and
        for educational guidance only.
        </div>
        """,
        unsafe_allow_html=True,
    )

    manual_features = {col: 0.0 for col in FEATURE_COLS}

    manual_groups = {
        "Temporal": ["steps", "avg_step_time", "std_step_time", "step_time_cv", "cadence"],
        "Force": ["mean_total_force", "max_total_force", "min_total_force", "std_total_force", "rms_total_force", "force_range", "force_cv"],
        "Symmetry": ["left_mean_force", "right_mean_force", "symmetry_index", "left_right_ratio"],
        "Plantar Proxy": ["heel_load_proxy", "midfoot_load_proxy", "forefoot_load_proxy", "heel_load_ratio", "midfoot_load_ratio", "forefoot_load_ratio", "arch_index_proxy"],
        "FOG and Frequency": ["freeze_index", "freezing_power", "locomotor_power", "dominant_frequency", "sample_entropy"],
    }

    tabs = st.tabs(list(manual_groups.keys()))
    for tab, (group_name, cols) in zip(tabs, manual_groups.items()):
        with tab:
            for col in cols:
                if col in FEATURE_COLS:
                    meaning, clinical_use = FEATURE_EXPLANATIONS.get(col, (col, ""))
                    hint = get_range_hint(col)
                    help_text = f"{meaning}. {clinical_use}" + (f" {hint}" if hint else "")

                    input_col, status_col = st.columns([3, 1])
                    with input_col:
                        manual_features[col] = st.number_input(
                            col,
                            value=0.0,
                            help=help_text,
                            key=f"manual_{col}",
                        )
                    status = get_feature_status(col, manual_features[col])
                    color = STATUS_COLOR.get(status, "#e9ecef")
                    with status_col:
                        st.markdown(
                            f"""
                            <div style="margin-top:28px; background-color:{color}; border-radius:8px;
                                        padding:6px 8px; text-align:center; font-size:12px; font-weight:600;">
                                {status}
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    if hint:
                        st.caption(hint)

    if st.button("Analyze Manual Features", type="primary"):
        X_manual = prepare_model_input(manual_features)
        prediction = model.predict(X_manual)[0]
        probabilities = model.predict_proba(X_manual)[0]
        classes = model.classes_
        confidence = float(np.max(probabilities))
        risk_level = get_risk_level(
            prediction,
            confidence,
            manual_features.get("freeze_index", 0),
            manual_features.get("symmetry_index", 0),
        )

        display_key_indicators(manual_features)
        display_compact_feature_analysis(manual_features)
        plot_radar_chart(manual_features)
        plot_feature_importance_and_local_explanation(manual_features)
        display_clinical_interpretation_only(manual_features)

        st.divider()
        display_final_result(
            manual_features,
            prediction,
            probabilities,
            classes,
            confidence,
            risk_level,
            filename_prefix="gait_report_manual_study",
        )
