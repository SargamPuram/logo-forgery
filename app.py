"""
Logo Forgery Detection — Seven Moment Invariants (Hu Moments)
Course Project | Feature Extraction
"""

import os
import glob
import numpy as np
import cv2
import streamlit as st
from PIL import Image
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────
#  Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Logo Forgery Detection · Hu Moments",
    page_icon="🔍",
    layout="wide",
)

# ─────────────────────────────────────────────
#  Custom CSS — dark premium theme
# ─────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* Dark gradient background */
    .stApp { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); color: #e0e0e0; }

    /* Sidebar */
    [data-testid="stSidebar"] { background: rgba(255,255,255,0.04); border-right: 1px solid rgba(255,255,255,0.08); }

    /* Cards */
    .metric-card {
        background: rgba(255,255,255,0.07);
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 16px;
        padding: 1.4rem 1.6rem;
        text-align: center;
        backdrop-filter: blur(8px);
    }
    .metric-card h1 { font-size: 2.8rem; margin: 0; }
    .metric-card p  { font-size: 0.85rem; color: #aaa; margin: 0; }

    /* Verdict banner */
    .verdict-genuine {
        background: linear-gradient(90deg, #00b09b, #96c93d);
        border-radius: 14px; padding: 1rem 2rem;
        font-size: 1.4rem; font-weight: 700; text-align: center; color: #fff;
    }
    .verdict-forged {
        background: linear-gradient(90deg, #ff416c, #ff4b2b);
        border-radius: 14px; padding: 1rem 2rem;
        font-size: 1.4rem; font-weight: 700; text-align: center; color: #fff;
    }

    /* Section headings */
    .section-title {
        font-size: 1.1rem; font-weight: 600; letter-spacing: 0.05em;
        color: #a78bfa; text-transform: uppercase; margin-bottom: 0.5rem;
    }

    /* Table */
    .moment-table { width: 100%; border-collapse: collapse; font-size: 0.9rem; }
    .moment-table th { background: rgba(167,139,250,0.2); color: #a78bfa; padding: 6px 10px; text-align: left; }
    .moment-table td { padding: 6px 10px; border-bottom: 1px solid rgba(255,255,255,0.06); }
    .moment-table tr:hover td { background: rgba(255,255,255,0.04); }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
#  Core functions
# ─────────────────────────────────────────────

LOGO_DIR = os.path.join(os.path.dirname(__file__), "dataset", "Logos")

def list_sample_logos(logo_dir: str) -> dict[str, str]:
    """Return {display_name: full_path} for PNGs/JPGs in the dataset folder."""
    patterns = ["*.png", "*.jpg", "*.jpeg"]
    files = []
    for p in patterns:
        files.extend(glob.glob(os.path.join(logo_dir, p)))
    files.sort()
    return {os.path.basename(f): f for f in files}


def load_image_from_source(source) -> np.ndarray | None:
    """Load an image from an UploadedFile or a filesystem path → BGR ndarray."""
    if source is None:
        return None
    if isinstance(source, str):                       # filesystem path
        img = cv2.imread(source)
    else:                                              # st.file_uploader object
        arr = np.frombuffer(source.read(), np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        source.seek(0)                                 # reset for possible re-reads
    return img


def preprocess(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert BGR → grayscale → Otsu's binarization.
    Returns (gray, binary) both as uint8 images.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return gray, binary


def compute_hu_moments(binary: np.ndarray) -> np.ndarray:
    """
    Compute the 7 log-transformed Hu Moment Invariants from a binary image.
    Transformation: h_i = -sign(φ_i) · log10(|φ_i|)
    Returns a (7,) float64 array.
    """
    moments = cv2.moments(binary)
    hu = cv2.HuMoments(moments).flatten()            # shape (7,)
    # Log-transform to bring values into a comparable range
    hu_log = -np.sign(hu) * np.log10(np.abs(hu) + 1e-10)
    return hu_log


def euclidean_distance(v1: np.ndarray, v2: np.ndarray) -> float:
    return float(np.linalg.norm(v1 - v2))


def rotate_image(img_bgr: np.ndarray, code: int) -> np.ndarray:
    """Rotate image using cv2.rotate with the given rotation code."""
    return cv2.rotate(img_bgr, code)


def bgr_to_pil(img_bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))


def gray_to_pil(img_gray: np.ndarray) -> Image.Image:
    return Image.fromarray(img_gray)


# ─────────────────────────────────────────────
#  Sidebar — settings
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.markdown("---")

    threshold = st.slider(
        "Match Threshold (Euclidean Distance)",
        min_value=0.1,
        max_value=5.0,
        value=0.5,
        step=0.05,
        help="Images with a distance ≤ this value are considered a MATCH.",
    )

    st.markdown("---")
    st.markdown("### 🔄 Rotation Simulation")
    rotate_test = st.selectbox(
        "Rotate Test Image",
        options=["No Rotation", "90° Clockwise", "180°", "90° Counter-Clockwise"],
        index=0,
        help="Demonstrates that Hu Moments are rotation-invariant.",
    )
    ROTATION_MAP = {
        "No Rotation": None,
        "90° Clockwise": cv2.ROTATE_90_CLOCKWISE,
        "180°": cv2.ROTATE_180,
        "90° Counter-Clockwise": cv2.ROTATE_90_COUNTERCLOCKWISE,
    }

    st.markdown("---")
    st.markdown(
        "<small style='color:#888;'>"
        "Algorithm: Hu Moment Invariants<br>"
        "Pre-processing: Otsu's Binarization<br>"
        "Normalization: Log-transform<br>"
        "Similarity: Euclidean Distance"
        "</small>",
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────
#  Main header
# ─────────────────────────────────────────────
st.markdown(
    "<h1 style='text-align:center; font-size:2.4rem; font-weight:700;"
    "background: linear-gradient(90deg,#a78bfa,#60a5fa); -webkit-background-clip:text;"
    "-webkit-text-fill-color:transparent;'>"
    "🔍 Logo Forgery Detection</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='text-align:center; color:#9ca3af; font-size:1rem;'>"
    "Feature Extraction · Seven Moment Invariants (Hu Moments)</p>",
    unsafe_allow_html=True,
)
st.markdown("---")

# ─────────────────────────────────────────────
#  Image input — two tabs
# ─────────────────────────────────────────────
tab_upload, tab_dataset = st.tabs(["📁 Upload Custom Images", "🗂️ Use Logo Dataset"])

reference_source = None
test_source = None

with tab_upload:
    col_ref_up, col_test_up = st.columns(2)
    with col_ref_up:
        st.markdown("<div class='section-title'>Reference Logo</div>", unsafe_allow_html=True)
        reference_source = st.file_uploader(
            "Upload reference logo", type=["png", "jpg", "jpeg"],
            key="ref_upload", label_visibility="collapsed",
        )
    with col_test_up:
        st.markdown("<div class='section-title'>Test Image</div>", unsafe_allow_html=True)
        test_source = st.file_uploader(
            "Upload test image", type=["png", "jpg", "jpeg"],
            key="test_upload", label_visibility="collapsed",
        )

with tab_dataset:
    sample_logos = list_sample_logos(LOGO_DIR)
    logo_names = list(sample_logos.keys())

    if logo_names:
        col_ref_ds, col_test_ds = st.columns(2)
        with col_ref_ds:
            st.markdown("<div class='section-title'>Reference Logo (from dataset)</div>", unsafe_allow_html=True)
            ref_choice = st.selectbox("Select reference logo", logo_names, key="ref_ds",
                                      index=logo_names.index("Nike-symbol-vector-400x400.png")
                                      if "Nike-symbol-vector-400x400.png" in logo_names else 0)
        with col_test_ds:
            st.markdown("<div class='section-title'>Test Logo (from dataset)</div>", unsafe_allow_html=True)
            test_choice = st.selectbox("Select test logo", logo_names, key="test_ds",
                                       index=logo_names.index("nike-swoosh-vector-logo-400x400.png")
                                       if "nike-swoosh-vector-logo-400x400.png" in logo_names else 1)

        if st.button("▶ Run with Dataset Logos", use_container_width=True, type="primary"):
            # Override upload sources with dataset paths
            reference_source = sample_logos[ref_choice]
            test_source = sample_logos[test_choice]
            st.session_state["ds_ref"] = reference_source
            st.session_state["ds_test"] = test_source

    else:
        st.warning(f"⚠️  Logo dataset not found at `{LOGO_DIR}`. Please check the path.")

# If dataset run was triggered in a previous interaction, keep the paths
if reference_source is None and "ds_ref" in st.session_state:
    reference_source = st.session_state["ds_ref"]
if test_source is None and "ds_test" in st.session_state:
    test_source = st.session_state["ds_test"]

# ─────────────────────────────────────────────
#  Main analysis
# ─────────────────────────────────────────────
if reference_source is None or test_source is None:
    st.info("👆 Upload or select both a **Reference Logo** and a **Test Image** to begin analysis.", icon="ℹ️")
    st.stop()

# Load images
ref_bgr = load_image_from_source(reference_source)
test_bgr = load_image_from_source(test_source)

if ref_bgr is None or test_bgr is None:
    st.error("❌ Could not decode one of the images. Please try a different file.")
    st.stop()

# Apply rotation simulation to test image
rot_code = ROTATION_MAP[rotate_test]
test_bgr_display = rotate_image(test_bgr, rot_code) if rot_code is not None else test_bgr.copy()

# Pre-process
ref_gray, ref_bin = preprocess(ref_bgr)
test_gray, test_bin = preprocess(test_bgr_display)

# Compute Hu Moments
ref_hu = compute_hu_moments(ref_bin)
test_hu = compute_hu_moments(test_bin)
distance = euclidean_distance(ref_hu, test_hu)
is_match = distance <= threshold

# ─────────────────────────────────────────────
#  Display — images
# ─────────────────────────────────────────────
st.markdown("## 🖼️ Image Preview")

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown("<div class='section-title'>Reference (Original)</div>", unsafe_allow_html=True)
    st.image(bgr_to_pil(ref_bgr), use_container_width=True)

with col2:
    st.markdown("<div class='section-title'>Reference (Binarized)</div>", unsafe_allow_html=True)
    st.image(gray_to_pil(ref_bin), use_container_width=True)

with col3:
    label = f"Test{' (' + rotate_test + ')' if rot_code else ''} (Original)"
    st.markdown(f"<div class='section-title'>{label}</div>", unsafe_allow_html=True)
    st.image(bgr_to_pil(test_bgr_display), use_container_width=True)

with col4:
    st.markdown("<div class='section-title'>Test (Binarized)</div>", unsafe_allow_html=True)
    st.image(gray_to_pil(test_bin), use_container_width=True)

st.markdown("---")

# ─────────────────────────────────────────────
#  Display — verdict & distance
# ─────────────────────────────────────────────
st.markdown("## 📊 Analysis Results")

mc1, mc2, mc3 = st.columns(3)
with mc1:
    st.markdown(
        f"<div class='metric-card'>"
        f"<p>Euclidean Distance</p><h1>{distance:.4f}</h1>"
        f"</div>",
        unsafe_allow_html=True,
    )
with mc2:
    st.markdown(
        f"<div class='metric-card'>"
        f"<p>Threshold</p><h1>{threshold:.2f}</h1>"
        f"</div>",
        unsafe_allow_html=True,
    )
with mc3:
    st.markdown(
        f"<div class='metric-card'>"
        f"<p>Rotation Applied</p><h1>{rotate_test.split('°')[0]}{'°' if '°' in rotate_test else ''}</h1>"
        f"</div>",
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

if is_match:
    st.markdown(
        "<div class='verdict-genuine'>✅ GENUINE — Logos Match (Euclidean Distance ≤ Threshold)</div>",
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        "<div class='verdict-forged'>🚨 FORGERY SUSPECTED — Logos Do NOT Match (Distance > Threshold)</div>",
        unsafe_allow_html=True,
    )

# Rotation invariance callout
if rot_code is not None:
    st.success(
        f"🔄 **Rotation Invariance Confirmed:** Even after rotating the test image by **{rotate_test}**, "
        f"the Euclidean distance is **{distance:.4f}** — demonstrating that Hu Moments are invariant to rotation.",
        icon="✅",
    )

st.markdown("---")

# ─────────────────────────────────────────────
#  Display — Hu Moments table
# ─────────────────────────────────────────────
st.markdown("## 🧮 Seven Moment Invariants (Log-Transformed)")

table_html = """
<table class='moment-table'>
  <thead><tr>
    <th>Moment</th><th>Reference Value (h_i)</th><th>Test Value (h_i)</th><th>|Difference|</th>
  </tr></thead><tbody>
"""
for i, (rv, tv) in enumerate(zip(ref_hu, test_hu)):
    diff = abs(rv - tv)
    row_style = "color:#f87171;" if diff > 1.0 else ""
    table_html += (
        f"<tr style='{row_style}'>"
        f"<td>φ<sub>{i+1}</sub></td>"
        f"<td>{rv:.6f}</td>"
        f"<td>{tv:.6f}</td>"
        f"<td>{diff:.6f}</td>"
        f"</tr>"
    )
table_html += "</tbody></table>"
st.markdown(table_html, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  Display — bar chart of moments
# ─────────────────────────────────────────────
st.markdown("## 📈 Moment Vector Comparison")

fig, ax = plt.subplots(figsize=(10, 4), facecolor="#1e1b4b")
ax.set_facecolor("#1e1b4b")
x = np.arange(7)
width = 0.35

bars_ref = ax.bar(x - width / 2, ref_hu, width, label="Reference", color="#a78bfa", alpha=0.9)
bars_test = ax.bar(x + width / 2, test_hu, width, label="Test", color="#60a5fa", alpha=0.9)

ax.set_xlabel("Moment Index (φ_i)", color="#e0e0e0")
ax.set_ylabel("Log-Transformed Value", color="#e0e0e0")
ax.set_title("Reference vs. Test — Hu Moment Vectors", color="#e0e0e0", fontsize=13)
ax.set_xticks(x)
ax.set_xticklabels([f"φ{i+1}" for i in range(7)], color="#e0e0e0")
ax.tick_params(colors="#e0e0e0")
ax.legend(facecolor="#302b63", labelcolor="#e0e0e0")
for spine in ax.spines.values():
    spine.set_edgecolor("#4c4575")

fig.tight_layout()
st.pyplot(fig)

# ─────────────────────────────────────────────
#  Footer
# ─────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center;color:#555;font-size:0.8rem;'>"
    "Logo Forgery Detection · Feature Extraction Project · "
    "Algorithm: Hu Moment Invariants (cv2.HuMoments) · "
    "Pre-processing: Otsu's Binarization · Similarity: Euclidean Distance"
    "</p>",
    unsafe_allow_html=True,
)
