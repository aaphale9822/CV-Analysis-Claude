"""
Cyclic Voltammetry (CV) Graph Digitizer
-----------------------------------------
Step 1: Image acquisition (upload / camera) + manual calibration inputs.
Step 2: HSV-based curve isolation, binary masking, pixel extraction, and
        pixel-to-real-unit conversion (Voltage in V, Current in A/g).

Run with:
    streamlit run cv_digitizer_app.py
"""

import re
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image
from dataclasses import dataclass
from typing import Optional, Tuple, Dict

try:
    import pytesseract
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False

try:
    from streamlit_cropper import st_cropper
    CROPPER_AVAILABLE = True
except ImportError:
    CROPPER_AVAILABLE = False

# numpy >= 2.0 renamed trapz -> trapezoid; older numpy / scipy still expose
# trapz. This shim picks whichever is available so the app works across
# environments, satisfying "scipy.integrate.trapz or numpy.trapz".
try:
    from numpy import trapezoid as _trapz_integrate
except ImportError:  # numpy < 2.0
    try:
        from numpy import trapz as _trapz_integrate
    except ImportError:  # fall back to scipy
        from scipy.integrate import trapezoid as _trapz_integrate


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------

@dataclass
class CalibrationParams:
    """Holds all manual calibration values needed to digitize the CV plot."""
    x_min: float          # Potential window start (V)
    x_max: float          # Potential window end (V)
    y_min: float          # Y-axis min (A/g)
    y_max: float          # Y-axis max (A/g)
    active_mass_mg: float # Active mass (mg)
    scan_rate_mVs: float  # Scan rate (mV/s)


@dataclass
class HSVThreshold:
    """Lower/upper HSV bounds used to isolate the CV curve color."""
    h_min: int
    h_max: int
    s_min: int
    s_max: int
    v_min: int
    v_max: int

    @property
    def lower(self) -> np.ndarray:
        return np.array([self.h_min, self.s_min, self.v_min], dtype=np.uint8)

    @property
    def upper(self) -> np.ndarray:
        return np.array([self.h_max, self.s_max, self.v_max], dtype=np.uint8)


@dataclass
class SpecificCapacityResult:
    """Holds every quantity produced by the discharge-integration engine."""
    n_discharge_points: int
    area_Ag_V: float               # ∫ I dV, units (A/g)·V
    charge_C_per_g: float          # Area / scan rate(V/s), units C/g
    capacity_mAh_g_raw: float      # Charge / 3.6, units mAh/g (as-plotted mass basis)
    mass_correction_factor: float  # Original normalization mass / actual active mass
    capacity_mAh_g_corrected: float  # Raw capacity scaled by the mass correction


# --------------------------------------------------------------------------
# Page configuration
# --------------------------------------------------------------------------

def configure_page() -> None:
    """Set page-wide config for a clean, mobile-friendly layout."""
    st.set_page_config(
        page_title="CV Graph Digitizer",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    # Small CSS tweaks to improve mobile responsiveness
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 1.5rem;
                padding-bottom: 2rem;
                padding-left: 1rem;
                padding-right: 1rem;
            }
            @media (max-width: 640px) {
                .block-container { padding-left: 0.5rem; padding-right: 0.5rem; }
            }
            img { border-radius: 8px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# Sidebar: calibration inputs
# --------------------------------------------------------------------------

def render_calibration_sidebar() -> CalibrationParams:
    """Render numeric inputs in the sidebar and return the collected values."""
    st.sidebar.header("🔧 Calibration Parameters")

    st.sidebar.subheader("Potential Window (V)")
    col1, col2 = st.sidebar.columns(2)
    x_min = col1.number_input(
        "Start", value=0.0, step=0.05, format="%.3f", key="x_min"
    )
    x_max = col2.number_input(
        "End", value=1.8, step=0.05, format="%.3f", key="x_max"
    )

    st.sidebar.subheader("Y-axis Range (A/g)")
    col3, col4 = st.sidebar.columns(2)
    y_min = col3.number_input(
        "Min", value=-0.07, step=0.005, format="%.4f", key="y_min"
    )
    y_max = col4.number_input(
        "Max", value=0.085, step=0.005, format="%.4f", key="y_max"
    )

    st.sidebar.subheader("Experiment Settings")
    active_mass_mg = st.sidebar.number_input(
        "Active Mass (mg)", value=8.8, min_value=0.0001, step=0.1,
        format="%.3f", key="active_mass_mg",
    )
    scan_rate_mVs = st.sidebar.number_input(
        "Scan Rate (mV/s)", value=0.1, min_value=0.0001, step=0.1,
        format="%.3f", key="scan_rate_mVs",
    )

    params = CalibrationParams(
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        active_mass_mg=active_mass_mg,
        scan_rate_mVs=scan_rate_mVs,
    )

    _validate_calibration(params)
    return params


def _validate_calibration(params: CalibrationParams) -> None:
    """Warn the user about obviously invalid calibration ranges."""
    if params.x_max <= params.x_min:
        st.sidebar.error("⚠️ Potential Window end must be greater than start.")
    if params.y_max <= params.y_min:
        st.sidebar.error("⚠️ Y-axis max must be greater than Y-axis min.")
    if params.active_mass_mg <= 0:
        st.sidebar.error("⚠️ Active mass must be greater than 0.")
    if params.scan_rate_mVs <= 0:
        st.sidebar.error("⚠️ Scan rate must be greater than 0.")


def render_hsv_sidebar() -> Tuple[HSVThreshold, int]:
    """Render HSV threshold sliders (+ optional noise-reduction kernel) in
    the sidebar and return the collected values.

    OpenCV's HSV convention:
        H (Hue)        -> 0-179
        S (Saturation)  -> 0-255
        V (Value/Brightness) -> 0-255
    """
    st.sidebar.header("🎨 Curve Color Isolation (HSV)")
    st.sidebar.caption(
        "Tune these so only the CV curve (e.g. a blue trace) turns white "
        "in the mask preview, and glare / grid lines / axes turn black."
    )

    h_min, h_max = st.sidebar.slider(
        "Hue range", min_value=0, max_value=179, value=(90, 130),
        help="Color itself. ~90-130 typically isolates blue traces.",
    )
    s_min, s_max = st.sidebar.slider(
        "Saturation range", min_value=0, max_value=255, value=(60, 255),
        help="Low saturation = washed-out/glare pixels; raise the min to drop them.",
    )
    v_min, v_max = st.sidebar.slider(
        "Value (brightness) range", min_value=0, max_value=255, value=(60, 255),
        help="Very high V + low S is usually glare; very low V is usually shadow/grid.",
    )

    kernel_size = st.sidebar.slider(
        "Noise reduction (morphological opening kernel)",
        min_value=0, max_value=9, value=2, step=1,
        help="0 = off. Larger values remove more speckle noise/grid remnants "
             "but may erode thin curve segments.",
    )

    hsv_params = HSVThreshold(
        h_min=h_min, h_max=h_max,
        s_min=s_min, s_max=s_max,
        v_min=v_min, v_max=v_max,
    )
    return hsv_params, kernel_size


def render_mass_correction_sidebar() -> Tuple[float, bool]:
    """Render the optional mass-normalization correction controls.

    Some source graphs plot current density (A/g) already normalized to an
    assumed "reference" active mass (e.g. 10 mg) that may differ from the
    real active mass entered in Step 1. If so, the final capacity must be
    rescaled by (reference mass / actual mass).
    """
    st.sidebar.header("⚖️ Mass Normalization Correction")
    apply_correction = st.sidebar.checkbox(
        "Apply mass correction", value=True,
        help="Turn off if the plotted A/g values were already normalized "
             "using the actual active mass entered above.",
    )
    original_norm_mass_mg = st.sidebar.number_input(
        "Original normalization mass (mg)", value=10.0, min_value=0.0001,
        step=0.1, format="%.3f",
        help="The mass the source graph's Y-axis (A/g) was originally "
             "normalized to, before your actual active mass is applied.",
        disabled=not apply_correction,
    )
    return original_norm_mass_mg, apply_correction


# --------------------------------------------------------------------------
# Image acquisition
# --------------------------------------------------------------------------

def acquire_image() -> Optional[Image.Image]:
    """Let the user upload a file or capture a photo; return a PIL Image."""
    st.subheader("📷 Step 1: Provide the CV Graph Image")

    source = st.radio(
        "Choose image source",
        options=["Upload a file", "Use camera"],
        horizontal=True,
    )

    raw_file = None
    if source == "Upload a file":
        raw_file = st.file_uploader(
            "Upload a CV graph image",
            type=["png", "jpg", "jpeg", "bmp", "webp"],
        )
    else:
        raw_file = st.camera_input("Take a photo of the CV graph")

    if raw_file is None:
        st.info("👆 Upload an image or capture one with your camera to continue.")
        return None

    try:
        image = Image.open(raw_file).convert("RGB")
    except Exception as exc:
        st.error(f"Could not read the image: {exc}")
        return None

    return image


def display_image(image: Image.Image) -> None:
    """Show the acquired image clearly on the main screen."""
    st.subheader("🖼️ Uploaded Image Preview")
    st.image(image, use_container_width=True, caption="Original CV graph")
    st.caption(f"Image size: {image.width} × {image.height} px")


def render_crop_section(image: Image.Image) -> Image.Image:
    """Let the user optionally crop the image before any processing.

    Uses the interactive streamlit-cropper widget when installed; falls
    back to manual left/right/top/bottom percentage sliders otherwise.
    Returns the (possibly cropped) image to use for every later step.
    """
    st.markdown("---")
    st.subheader("✂️ Crop Image (optional)")
    enable_crop = st.checkbox("Crop this image before processing", value=False)

    if not enable_crop:
        return image

    if CROPPER_AVAILABLE:
        st.caption("Drag the box handles to select the plot area.")
        cropped = st_cropper(
            image, realtime_update=True, box_color="#2563eb",
            aspect_ratio=None, return_type="image",
        )
    else:
        st.caption(
            "Tip: `pip install streamlit-cropper` for a drag-to-crop box. "
            "Using manual sliders for now."
        )
        w, h = image.size
        left_pct, right_pct = st.slider("Left / Right edge (%)", 0, 100, (0, 100))
        top_pct, bottom_pct = st.slider("Top / Bottom edge (%)", 0, 100, (0, 100))
        left, right = int(w * left_pct / 100), int(w * right_pct / 100)
        top, bottom = int(h * top_pct / 100), int(h * bottom_pct / 100)
        if right <= left or bottom <= top:
            st.error("Invalid crop region — right must exceed left, bottom must exceed top.")
            return image
        cropped = image.crop((left, top, right, bottom))

    st.image(cropped, caption="Cropped result (used for all steps below)", use_container_width=True)
    return cropped


# --------------------------------------------------------------------------
# OpenCV curve extraction
# --------------------------------------------------------------------------

def build_mask(image: Image.Image, hsv: HSVThreshold, kernel_size: int) -> np.ndarray:
    """Threshold the image in HSV space to isolate the curve color.

    Returns a single-channel binary mask (0 or 255) the same size as the
    input image: 255 = pixel matched the curve color, 0 = everything else
    (background, grid lines, glare).
    """
    # PIL gives RGB; convert straight to HSV (no BGR step needed since we
    # tell OpenCV the source ordering is RGB).
    img_rgb = np.array(image)
    img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)

    # Pixels whose H/S/V all fall within the chosen bounds become 255 (white).
    mask = cv2.inRange(img_hsv, hsv.lower, hsv.upper)

    if kernel_size > 0:
        # Morphological "opening" = erosion followed by dilation.
        # This removes small isolated white speckles (noise / thin grid
        # remnants) while keeping larger, connected curve segments intact.
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    return mask


def display_mask_comparison(image: Image.Image, mask: np.ndarray) -> None:
    """Show the original image and the binary mask side by side."""
    st.subheader("🧪 Mask Preview")
    col_a, col_b = st.columns(2)
    with col_a:
        st.image(image, caption="Original", use_container_width=True)
    with col_b:
        st.image(mask, caption="Binary Mask (white = detected curve)",
                  use_container_width=True, clamp=True)

    n_white = int(np.count_nonzero(mask))
    st.caption(f"Detected {n_white:,} curve pixels out of {mask.size:,} total pixels.")


def extract_curve_pixels(mask: np.ndarray) -> pd.DataFrame:
    """Extract (x, y) pixel coordinates of curve pixels from the mask and
    collapse them into a single trace: one representative y-pixel per
    x-pixel column (the mean row of all matched pixels in that column).

    This is necessary because a hand-drawn/plotted line is several pixels
    thick, so a raw mask usually has multiple matched pixels per column.
    """
    # np.where on a 2D array returns (row_indices, col_indices).
    # Row index = y-pixel (distance down from the top of the image).
    # Col index = x-pixel (distance right from the left of the image).
    y_px, x_px = np.where(mask > 0)

    if len(x_px) == 0:
        return pd.DataFrame(columns=["x_px", "y_px"])

    raw = pd.DataFrame({"x_px": x_px, "y_px": y_px})

    # Collapse the curve's thickness: for every x-pixel column, take the
    # mean y-pixel of all matched points in that column. Sorting by x_px
    # gives points in left-to-right (i.e. increasing-potential) order.
    trace = (
        raw.groupby("x_px", as_index=False)["y_px"]
        .mean()
        .sort_values("x_px")
        .reset_index(drop=True)
    )
    return trace


def pixels_to_values(trace: pd.DataFrame, img_width: int, img_height: int,
                      calib: CalibrationParams) -> pd.DataFrame:
    """Convert extracted pixel coordinates to real Voltage (V) / Current
    (A/g) values using the calibration ranges from Step 1.

    Mapping logic
    -------------
    Assumption: the image is cropped so its left/right edges align with
    the Potential Window start/end, and its top/bottom edges align with
    the Y-axis max/min. (A future step could let the user click the four
    axis corners for a more forgiving, non-cropped mapping.)

    X (potential) axis:
        pixel column 0            -> x_min (Potential Window start)
        pixel column (width - 1)  -> x_max (Potential Window end)
        => linear interpolation:  x_value = x_min + (x_px / (width-1)) * (x_max - x_min)

    Y (current) axis:
        pixel row 0             -> y_max  (image top = highest current)
        pixel row (height - 1)  -> y_min  (image bottom = lowest current)
        Note the inversion versus X: image row numbers increase downward,
        but the plotted Y-axis value increases upward, so we flip it:
        => y_value = y_max - (y_px / (height-1)) * (y_max - y_min)
    """
    if trace.empty:
        return pd.DataFrame(columns=["x_px", "y_px", "Voltage_V", "Current_A_per_g"])

    values = trace.copy()
    values["Voltage_V"] = calib.x_min + (values["x_px"] / (img_width - 1)) * (
        calib.x_max - calib.x_min
    )
    values["Current_A_per_g"] = calib.y_max - (values["y_px"] / (img_height - 1)) * (
        calib.y_max - calib.y_min
    )
    return values


def render_curve_extraction_section(image: Image.Image, calibration: CalibrationParams) -> Optional[pd.DataFrame]:
    """Full Step 2 workflow: HSV controls -> mask -> pixel extraction ->
    real-unit conversion -> preview. Returns the digitized DataFrame
    (or None if nothing was detected yet)."""
    st.markdown("---")
    st.subheader("🧵 Step 2: Curve Extraction")

    hsv_params, kernel_size = render_hsv_sidebar()
    mask = build_mask(image, hsv_params, kernel_size)
    display_mask_comparison(image, mask)

    trace = extract_curve_pixels(mask)
    if trace.empty:
        st.warning(
            "No curve pixels detected with the current HSV range. "
            "Widen the Hue/Saturation/Value sliders in the sidebar."
        )
        return None

    img_width, img_height = image.width, image.height
    digitized = pixels_to_values(trace, img_width, img_height, calibration)

    st.success(f"Extracted {len(digitized):,} curve points and converted them to V / A·g⁻¹.")

    col1, col2 = st.columns([2, 1])
    with col1:
        st.caption("Digitized curve (Current vs. Voltage)")
        chart_df = digitized.set_index("Voltage_V")[["Current_A_per_g"]]
        st.line_chart(chart_df)
    with col2:
        st.caption("Extracted data preview")
        st.dataframe(
            digitized[["Voltage_V", "Current_A_per_g"]].round(5),
            use_container_width=True,
            height=280,
        )

    return digitized


# --------------------------------------------------------------------------
# Specific capacity math engine
# --------------------------------------------------------------------------

def filter_discharge_branch(digitized: pd.DataFrame) -> pd.DataFrame:
    """Isolate the discharge (cathodic/reduction) half of the CV curve.

    A discharge point is one where the current is negative, OR where the
    current is decreasing as voltage increases (i.e. trending down, even
    if it hasn't crossed zero yet). Both conditions are combined with OR
    per the requirement: "current is negative or decreasing".
    """
    df = digitized.sort_values("Voltage_V").reset_index(drop=True)
    current = df["Current_A_per_g"].to_numpy()

    # np.diff with `prepend` keeps the array the same length as `current`;
    # diffs[i] = current[i] - current[i-1] (first element compares to itself -> 0).
    diffs = np.diff(current, prepend=current[0])

    is_negative = current < 0
    is_decreasing = diffs < 0
    discharge_mask = is_negative | is_decreasing

    return df.loc[discharge_mask].sort_values("Voltage_V").reset_index(drop=True)


def compute_specific_capacity(
    digitized: pd.DataFrame,
    calibration: CalibrationParams,
    original_norm_mass_mg: float,
    apply_mass_correction: bool,
) -> Tuple[pd.DataFrame, Optional[SpecificCapacityResult]]:
    """Run the full Step 3 pipeline and return (discharge_df, result).

    Steps:
        1. Filter to the discharge branch only.
        2. Area = ∫ I dV over the discharge branch (A/g · V), via trapezoidal
           integration.
        3. Total Charge (C/g) = |Area| / scan rate (V/s).
           [Area(A/g·V) / rate(V/s) = A/g·s = C/g — the units cancel cleanly
           because Area / (dV/dt) = ∫ I dV / (dV/dt) = ∫ I dt = charge.]
        4. Specific Capacity (mAh/g) = Charge (C/g) / 3.6
           [1 mAh = 3.6 C, so C/g ÷ 3.6 = mAh/g.]
        5. Mass correction: capacity_corrected = capacity_raw *
           (original_norm_mass / actual_active_mass).
    """
    discharge_df = filter_discharge_branch(digitized)

    if len(discharge_df) < 2:
        return discharge_df, None  # not enough points to integrate

    voltage = discharge_df["Voltage_V"].to_numpy()
    current = discharge_df["Current_A_per_g"].to_numpy()

    # Step 2: trapezoidal integration -> Area = ∫ I dV, units (A/g)·V.
    area_Ag_V = float(_trapz_integrate(current, voltage))

    # Discharge current is negative by convention, so the raw integral is
    # typically negative too; capacity/charge are reported as magnitudes.
    area_abs = abs(area_Ag_V)

    # Step 3: Total Charge (C/g) = Area / scan rate (V/s).
    scan_rate_V_per_s = calibration.scan_rate_mVs / 1000.0  # mV/s -> V/s
    charge_C_per_g = area_abs / scan_rate_V_per_s

    # Step 4: Specific Capacity (mAh/g) = Charge (C/g) / 3.6.
    capacity_mAh_g_raw = charge_C_per_g / 3.6

    # Step 5: active-mass normalization correction.
    if apply_mass_correction and calibration.active_mass_mg > 0:
        mass_correction_factor = original_norm_mass_mg / calibration.active_mass_mg
    else:
        mass_correction_factor = 1.0
    capacity_mAh_g_corrected = capacity_mAh_g_raw * mass_correction_factor

    result = SpecificCapacityResult(
        n_discharge_points=len(discharge_df),
        area_Ag_V=area_Ag_V,
        charge_C_per_g=charge_C_per_g,
        capacity_mAh_g_raw=capacity_mAh_g_raw,
        mass_correction_factor=mass_correction_factor,
        capacity_mAh_g_corrected=capacity_mAh_g_corrected,
    )
    return discharge_df, result


def plot_discharge_overlay(digitized: pd.DataFrame, discharge_df: pd.DataFrame) -> None:
    """Plot the full digitized curve with the discharge branch highlighted,
    so the user can visually sanity-check the filter."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(digitized["Voltage_V"], digitized["Current_A_per_g"],
            color="#94a3b8", linewidth=1.5, label="Full digitized curve")
    ax.fill_between(discharge_df["Voltage_V"], discharge_df["Current_A_per_g"], 0,
                     color="#f97316", alpha=0.25, label="Integrated area")
    ax.plot(discharge_df["Voltage_V"], discharge_df["Current_A_per_g"],
            color="#ea580c", linewidth=2.0, label="Discharge branch")
    ax.axhline(0, color="#94a3b8", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Voltage (V)")
    ax.set_ylabel("Current (A/g)")
    ax.legend(loc="best", fontsize=8)
    ax.set_title("Discharge Branch Used for Integration", fontsize=11)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)


def _summary_card_html(label: str, value: str, sublabel: str,
                        color1: str, color2: str) -> str:
    """Build one gradient 'card' div for the results summary grid."""
    return f"""
    <div style="
        flex: 1 1 200px;
        min-width: 160px;
        background: linear-gradient(135deg, {color1}, {color2});
        color: white;
        border-radius: 14px;
        padding: 1rem 1.1rem;
        box-shadow: 0 4px 14px rgba(0,0,0,0.12);
    ">
        <div style="font-size:0.78rem; font-weight:600; letter-spacing:.03em;
                     text-transform:uppercase; opacity:0.85;">{label}</div>
        <div style="font-size:1.65rem; font-weight:800; margin-top:0.15rem;
                     line-height:1.2; word-break:break-word;">{value}</div>
        <div style="font-size:0.75rem; opacity:0.8; margin-top:0.2rem;">{sublabel}</div>
    </div>
    """


def render_capacity_summary_cards(result: SpecificCapacityResult) -> None:
    """Display the computed quantities in a sleek, mobile-responsive card grid."""
    cards = [
        _summary_card_html(
            "Discharge Points", f"{result.n_discharge_points:,}",
            "pixels used in integration", "#64748b", "#334155",
        ),
        _summary_card_html(
            "Integrated Area", f"{result.area_Ag_V:.5f}",
            "(A/g)·V, ∫ I dV", "#0ea5e9", "#2563eb",
        ),
        _summary_card_html(
            "Total Charge", f"{result.charge_C_per_g:.4f}",
            "C/g", "#22c55e", "#15803d",
        ),
        _summary_card_html(
            "Mass Correction", f"×{result.mass_correction_factor:.3f}",
            "original / actual mass", "#a855f7", "#7c3aed",
        ),
        _summary_card_html(
            "Specific Capacity (raw)", f"{result.capacity_mAh_g_raw:.3f}",
            "mAh/g, before mass correction", "#f59e0b", "#d97706",
        ),
    ]
    st.markdown(
        f'<div style="display:flex; flex-wrap:wrap; gap:0.75rem;">{"".join(cards)}</div>',
        unsafe_allow_html=True,
    )

    # Headline card for the final, mass-corrected capacity.
    st.markdown(
        _summary_card_html(
            "Specific Capacity (final)", f"{result.capacity_mAh_g_corrected:.3f} mAh/g",
            "mass-corrected result", "#ef4444", "#b91c1c",
        ).replace("flex: 1 1 200px;", "flex: 1 1 100%; margin-top:0.75rem;"),
        unsafe_allow_html=True,
    )


def render_specific_capacity_section(digitized: pd.DataFrame, calibration: CalibrationParams) -> None:
    """Full Step 3 workflow: discharge filtering -> integration -> capacity
    -> mass correction -> visualization -> summary cards."""
    st.markdown("---")
    st.subheader("🔋 Step 3: Specific Capacity Calculation")

    original_norm_mass_mg, apply_correction = render_mass_correction_sidebar()

    discharge_df, result = compute_specific_capacity(
        digitized, calibration, original_norm_mass_mg, apply_correction
    )

    if result is None:
        st.warning(
            "Not enough discharge-branch points were found to integrate. "
            "Check the HSV mask in Step 2 and confirm the curve includes "
            "a negative-current (discharge) region."
        )
        return

    plot_discharge_overlay(digitized, discharge_df)
    render_capacity_summary_cards(result)


# --------------------------------------------------------------------------
# Step 4: OCR auto-detection of EC-Lab display parameters
# --------------------------------------------------------------------------

def crop_parameter_panel(image: Image.Image, left_fraction: float) -> Image.Image:
    """Crop the left-side parameter panel typical of EC-Lab screenshots."""
    w, h = image.size
    return image.crop((0, 0, int(w * left_fraction), h))


def preprocess_for_ocr(crop: Image.Image) -> np.ndarray:
    """Upscale + threshold the crop to improve OCR accuracy on small UI text."""
    img = np.array(crop.convert("L"))  # grayscale
    img = cv2.resize(img, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    img = cv2.adaptiveThreshold(
        img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11
    )
    return img


def run_ocr(processed_img: np.ndarray) -> str:
    """Run Tesseract OCR and return raw extracted text."""
    if not OCR_AVAILABLE:
        return ""
    try:
        return pytesseract.image_to_string(processed_img)
    except Exception:
        return ""


def parse_ec_lab_parameters(text: str) -> Dict[str, float]:
    """Best-effort regex parsing of common EC-Lab parameter labels."""
    found: Dict[str, float] = {}

    m = re.search(r"(\d+\.?\d*)\s*m\s*V\s*/\s*s", text, re.IGNORECASE)
    if m:
        found["scan_rate_mVs"] = float(m.group(1))
    else:
        m = re.search(r"(\d+\.?\d*)\s*V\s*/\s*s", text, re.IGNORECASE)
        if m:
            found["scan_rate_mVs"] = float(m.group(1)) * 1000.0

    m = re.search(r"(?:mass|m\s*=)\D{0,6}?(\d+\.?\d*)\s*mg", text, re.IGNORECASE)
    if m:
        found["active_mass_mg"] = float(m.group(1))

    m = re.search(r"E\s*(?:i|begin|start)\D{0,6}?(-?\d+\.?\d*)\s*V", text, re.IGNORECASE)
    if m:
        found["x_min"] = float(m.group(1))

    m = re.search(r"E\s*(?:f|end|final)\D{0,6}?(-?\d+\.?\d*)\s*V", text, re.IGNORECASE)
    if m:
        found["x_max"] = float(m.group(1))

    return found


def render_ocr_section(image: Image.Image) -> None:
    """Crop the parameter panel, OCR it, parse values, and let the user
    apply detected values to the sidebar (overriding is always possible)."""
    st.markdown("---")
    st.subheader("🔍 Step 4: Auto-Detect Parameters (OCR)")

    if not OCR_AVAILABLE:
        st.warning(
            "pytesseract / Tesseract not installed. Add `pytesseract` "
            "(pip) and `tesseract-ocr` (system package) to enable this step."
        )
        return

    left_fraction = st.slider(
        "Parameter panel width (fraction of image)", 0.1, 0.6, 0.32, 0.01
    )
    crop = crop_parameter_panel(image, left_fraction)
    processed = preprocess_for_ocr(crop)
    text = run_ocr(processed)
    detected = parse_ec_lab_parameters(text)

    col1, col2 = st.columns(2)
    with col1:
        st.image(crop, caption="Cropped parameter panel", use_container_width=True)
    with col2:
        with st.expander("Raw OCR text", expanded=False):
            st.text(text if text.strip() else "(no text detected)")
        if detected:
            st.dataframe(
                pd.DataFrame(detected.items(), columns=["Parameter", "Detected Value"]),
                use_container_width=True, hide_index=True,
            )
        else:
            st.info("No known parameters detected in this crop.")

    if detected and st.button("✅ Apply detected values to sidebar"):
        for key, val in detected.items():
            st.session_state[key] = val
        st.success("Sidebar values updated from OCR.")
        st.rerun()


# --------------------------------------------------------------------------
# Main app
# --------------------------------------------------------------------------

def main() -> None:
    configure_page()

    st.title("⚡ Cyclic Voltammetry (CV) Graph Digitizer")
    st.markdown(
        "Digitize scanned or photographed CV curves into numeric data. "
        "Start by providing calibration parameters in the sidebar, then "
        "upload or capture the graph image below."
    )

    calibration = render_calibration_sidebar()

    # Persist state across reruns so later steps (axis mapping, curve
    # extraction, etc.) can reuse the acquired image and calibration.
    if "raw_image" not in st.session_state:
        st.session_state.raw_image = None

    image = acquire_image()
    if image is not None:
        st.session_state.raw_image = image

    if st.session_state.raw_image is not None:
        display_image(st.session_state.raw_image)
        cv_image = render_crop_section(st.session_state.raw_image)
        st.session_state.cv_image = cv_image

        render_ocr_section(cv_image)

        with st.expander("Current Calibration Summary", expanded=False):
            st.write(
                {
                    "Potential Window (V)": [calibration.x_min, calibration.x_max],
                    "Y-axis Range (A/g)": [calibration.y_min, calibration.y_max],
                    "Active Mass (mg)": calibration.active_mass_mg,
                    "Scan Rate (mV/s)": calibration.scan_rate_mVs,
                }
            )

        digitized = render_curve_extraction_section(cv_image, calibration)
        st.session_state.digitized_curve = digitized

        if digitized is not None and not digitized.empty:
            render_specific_capacity_section(digitized, calibration)


if __name__ == "__main__":
    main()
