"""
EstateIQ – Intelligent Property Valuation Platform
A modern, ChatGPT-inspired dark mode Streamlit frontend for house price prediction.
"""

from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
import sklearn.compose._column_transformer as _sklearn_ct
import streamlit as st
from catboost import CatBoostError, CatBoostRegressor

# ─────────────────────────────────────────────
# Page Configuration (must be first Streamlit call)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="EstateIQ – Intelligent Property Valuation",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Navigation Constants & Defaults
# ─────────────────────────────────────────────
NAV_HOME = "🏠  Home"
NAV_PREDICT = "📊  Predict Property"
NAV_ABOUT = "ℹ️  About"
NAV_OPTIONS = [NAV_HOME, NAV_PREDICT, NAV_ABOUT]

FEATURE_COLUMNS = [
    "City",
    "Society",
    "Location",
    "Area_Marla",
    "Bedrooms",
    "Bathrooms",
    "Storeys",
    "Kitchens",
    "TV_Lounges",
    "Furnishing_Status",
    "Condition",
    "Car_Parking_Spaces",
    "Corner_Plot",
    "Park_Facing",
    "Main_Road_Facing",
    "Sui_Gas_Available",
    "Solar_Installed",
]

DEFAULT_NUMERIC_INPUTS = {
    "Area_Marla": 10,
    "Bedrooms": 4,
    "Bathrooms": 3,
    "Storeys": 2,
    "Kitchens": 2,
    "TV_Lounges": 2,
    "Car_Parking_Spaces": 2,
}

NUMERIC_BOUNDS = {
    "Area_Marla": (3, 40),
    "Bedrooms": (2, 8),
    "Bathrooms": (1, 9),
    "Storeys": (1, 3),
    "Kitchens": (1, 2),
    "TV_Lounges": (1, 2),
    "Car_Parking_Spaces": (1, 5),
}

BOOLEAN_FIELDS = {
    "Corner_Plot",
    "Park_Facing",
    "Main_Road_Facing",
    "Sui_Gas_Available",
    "Solar_Installed",
}
BASE_DIR = Path(__file__).resolve().parent
MODEL_CANDIDATES = [
    BASE_DIR / "models" / "estate_iq_model.cbm",
    BASE_DIR / "models" / "model.cbm",
    BASE_DIR / "estate_iq_model.cbm",
    BASE_DIR / "model.cbm",
]
PREPROCESSOR_CANDIDATES = [
    BASE_DIR / "models" / "estate_iq_preprocessor.pkl",
    BASE_DIR / "estate_iq_preprocessor.pkl",
]
PREPROCESSOR_PATH = next(
    (path for path in PREPROCESSOR_CANDIDATES if path.exists()),
    PREPROCESSOR_CANDIDATES[0],
)
DATASET_CANDIDATES = [
    BASE_DIR / "data" / "Bwp_Lhr_Isb_dataset.csv",
    BASE_DIR / "Bwp_Lhr_Isb_dataset.csv",
]
DATASET_PATH = next(
    (path for path in DATASET_CANDIDATES if path.exists()),
    DATASET_CANDIDATES[0],
)
EXPECTED_PROCESSED_FEATURES = 47


def resolve_model_path() -> Path | None:
    """Return the first existing CatBoost model path (estate_iq_model.cbm or model.cbm)."""
    for candidate in MODEL_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


# ─────────────────────────────────────────────
# Dataset Loading & Hierarchy Extraction
# ─────────────────────────────────────────────
@st.cache_data
def load_dataset_metadata(dataset_path: str) -> dict:
    """
    Inspect the housing dataset and extract valid City -> Society -> Location
    combinations along with categorical options.
    """
    path = Path(dataset_path)
    if not path.exists():
        return {
            "ok": False,
            "error": f"Dataset file not found at `{path.name}`. Please place the dataset CSV in `{path.parent}`.",
        }

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        return {"ok": False, "error": f"Unable to read `{path.name}`: {exc}"}

    required_cols = {"City", "Society", "Location", "Furnishing_Status", "Condition"} | BOOLEAN_FIELDS
    missing_cols = sorted(required_cols - set(df.columns))
    if missing_cols:
        return {
            "ok": False,
            "error": f"Dataset `{path.name}` is missing required columns: {', '.join(missing_cols)}.",
        }

    hierarchy_df = df[["City", "Society", "Location"]].dropna().drop_duplicates()
    if hierarchy_df.empty:
        return {
            "ok": False,
            "error": f"Dataset `{path.name}` contains no valid City, Society, and Location rows.",
        }

    cities = sorted(hierarchy_df["City"].astype(str).unique().tolist())
    societies_by_city: dict[str, list[str]] = {}
    locations_by_city_society: dict[tuple[str, str], list[str]] = {}
    valid_combinations: set[tuple[str, str, str]] = set()

    for city, city_df in hierarchy_df.groupby("City"):
        city_str = str(city)
        societies_by_city[city_str] = sorted(city_df["Society"].astype(str).unique().tolist())
        for society, soc_df in city_df.groupby("Society"):
            soc_str = str(society)
            locs = sorted(soc_df["Location"].astype(str).unique().tolist())
            locations_by_city_society[(city_str, soc_str)] = locs
            for loc in locs:
                valid_combinations.add((city_str, soc_str, loc))

    furnishing_options = sorted(df["Furnishing_Status"].dropna().astype(str).unique().tolist())
    condition_options = sorted(df["Condition"].dropna().astype(str).unique().tolist())

    bool_vals: set[str] = set()
    for col in BOOLEAN_FIELDS:
        bool_vals.update(df[col].dropna().astype(str).unique().tolist())
    boolean_options = sorted(bool_vals) if bool_vals else ["No", "Yes"]

    default_city = "Lahore" if "Lahore" in cities else cities[0]
    default_society = societies_by_city[default_city][0]
    default_location = locations_by_city_society[(default_city, default_society)][0]

    return {
        "ok": True,
        "cities": cities,
        "societies_by_city": societies_by_city,
        "locations_by_city_society": locations_by_city_society,
        "valid_combinations": valid_combinations,
        "furnishing_options": furnishing_options,
        "condition_options": condition_options,
        "boolean_options": boolean_options,
        "defaults": {
            "City": default_city,
            "Society": default_society,
            "Location": default_location,
            **DEFAULT_NUMERIC_INPUTS,
            "Furnishing_Status": (
                "Unfurnished" if "Unfurnished" in furnishing_options else furnishing_options[0]
            ),
            "Condition": (
                "Well-Maintained" if "Well-Maintained" in condition_options else condition_options[0]
            ),
            "Corner_Plot": False,
            "Park_Facing": False,
            "Main_Road_Facing": False,
            "Sui_Gas_Available": True,
            "Solar_Installed": False,
        },
    }


# ─────────────────────────────────────────────
# CatBoost Model & Preprocessor Loading / Inference
# ─────────────────────────────────────────────
@st.cache_resource
def load_catboost_model(model_path: str) -> CatBoostRegressor:
    """Load and cache the trained CatBoostRegressor model once at startup."""
    model = CatBoostRegressor()
    model.load_model(model_path)
    return model


@st.cache_resource
def load_preprocessor(preprocessor_path: str):
    """Load and cache the fitted scikit-learn ColumnTransformer once at startup."""
    # Compatibility shim for unpickling sklearn 1.6.x ColumnTransformer on sklearn 1.9+
    if not hasattr(_sklearn_ct, "_RemainderColsList"):
        class _RemainderColsList(list):
            pass
        _sklearn_ct._RemainderColsList = _RemainderColsList

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(preprocessor_path)


def build_model_input_df(input_data: dict) -> pd.DataFrame:
    """Build a single-row DataFrame preserving exact feature order and training dtypes."""
    missing = [col for col in FEATURE_COLUMNS if col not in input_data]
    if missing:
        raise KeyError(f"Missing required features: {', '.join(missing)}")

    row = {}
    for col in FEATURE_COLUMNS:
        val = input_data[col]
        if col in BOOLEAN_FIELDS:
            is_yes = val if isinstance(val, bool) else str(val).strip().lower() in {"yes", "true", "1"}
            row[col] = "Yes" if is_yes else "No"
        elif col == "Area_Marla":
            row[col] = float(val)
        elif col in NUMERIC_BOUNDS:
            row[col] = int(val)
        else:
            row[col] = str(val)

    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def predict_house_price(
    input_data: dict,
    valid_combinations: set[tuple[str, str, str]] | None = None,
) -> dict:
    """
    Validate location hierarchy, preprocess the 17 features into 47 features using
    the fitted ColumnTransformer, and predict house price with `estate_iq_model.cbm`.

    Returns
    -------
    dict
        {"ok": True, "price": float, "explanation": str} on success, or
        {"ok": False, "error": str} when validation fails or artifacts are missing.
    """
    combo = (
        str(input_data.get("City", "")),
        str(input_data.get("Society", "")),
        str(input_data.get("Location", "")),
    )
    if valid_combinations is not None and combo not in valid_combinations:
        return {
            "ok": False,
            "error": (
                f"Invalid location combination: '{combo[2]}' does not belong to "
                f"'{combo[1]}' in '{combo[0]}'. Please select a valid City, Society, and Location."
            ),
        }

    model_path = resolve_model_path()
    if model_path is None:
        return {
            "ok": False,
            "error": (
                "Trained model file `estate_iq_model.cbm` was not found in the EstateIQ project folder."
            ),
        }

    if not PREPROCESSOR_PATH.exists():
        return {
            "ok": False,
            "error": (
                f"Fitted preprocessor file `{PREPROCESSOR_PATH.name}` was not found in the "
                "EstateIQ project folder. Please save it from your training notebook using "
                "`joblib.dump(preprocessor, 'estate_iq_preprocessor.pkl')`."
            ),
        }

    try:
        model = load_catboost_model(str(model_path))
    except (CatBoostError, OSError, ValueError) as exc:
        return {"ok": False, "error": f"Unable to load `{model_path.name}`: {exc}"}

    try:
        preprocessor = load_preprocessor(str(PREPROCESSOR_PATH))
    except Exception as exc:
        return {"ok": False, "error": f"Unable to load `{PREPROCESSOR_PATH.name}`: {exc}"}

    try:
        input_df = build_model_input_df(input_data)
        if input_df.shape != (1, len(FEATURE_COLUMNS)):
            return {
                "ok": False,
                "error": f"Expected {len(FEATURE_COLUMNS)} input features, got {input_df.shape[1]}.",
            }

        processed_input = preprocessor.transform(input_df)
    except Exception as exc:
        return {
            "ok": False,
            "error": f"Preprocessing failed for the provided inputs: {exc}",
        }

    processed_cols = processed_input.shape[1] if hasattr(processed_input, "shape") else 0
    if processed_cols != EXPECTED_PROCESSED_FEATURES:
        return {
            "ok": False,
            "error": (
                f"Preprocessor output feature count mismatch: expected {EXPECTED_PROCESSED_FEATURES} "
                f"processed features, got {processed_cols}."
            ),
        }

    model_features = list(getattr(model, "feature_names_", []) or [])
    if model_features and len(model_features) != processed_cols:
        return {
            "ok": False,
            "error": (
                f"Model feature mismatch: `{model_path.name}` expects {len(model_features)} "
                f"features, but `{PREPROCESSOR_PATH.name}` produced {processed_cols}."
            ),
        }

    try:
        predicted_log_price = model.predict(processed_input)
        predicted_price = float(np.expm1(predicted_log_price[0]))
    except (CatBoostError, ValueError, TypeError, KeyError, IndexError) as exc:
        return {
            "ok": False,
            "error": f"Model prediction failed: {exc}",
        }

    if not np.isfinite(predicted_price) or predicted_price <= 0:
        return {
            "ok": False,
            "error": "Model returned an invalid non-positive price prediction.",
        }

    explanation = (
        f"{input_data['Area_Marla']:g} Marla in {input_data['Location']}, "
        f"{input_data['Society']}, {input_data['City']} · "
        f"{input_data['Bedrooms']} Bed / {input_data['Bathrooms']} Bath · "
        f"{input_data['Condition']} Condition"
    )
    return {
        "ok": True,
        "price": predicted_price,
        "explanation": explanation,
    }


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def format_pkr(price: float) -> str:
    """Format a numeric PKR price in Pakistani grouping (e.g., Rs. 4,50,00,000)."""
    amount = int(round(max(0.0, float(price))))
    digits = str(amount)
    if len(digits) <= 3:
        return f"Rs. {digits}"

    last_three = digits[-3:]
    rest = digits[:-3]
    groups = []
    while len(rest) > 2:
        groups.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.append(rest)
    return f"Rs. {','.join(reversed(groups))},{last_three}"


def navigate_to(target_nav: str) -> None:
    """Callback to switch pages cleanly via the sidebar radio state."""
    st.session_state["nav_radio"] = target_nav


def init_state(defaults: dict | None = None) -> None:
    """Initialize session state for navigation and persistent form values."""
    if "nav_radio" not in st.session_state:
        st.session_state["nav_radio"] = NAV_HOME
    if "property_inputs" not in st.session_state:
        st.session_state["property_inputs"] = (defaults or DEFAULT_NUMERIC_INPUTS).copy()


def scroll_to_top(page_key: str) -> None:
    """Scroll the main Streamlit container to top when switching pages."""
    if st.session_state.get("_last_scrolled_page") != page_key:
        st.session_state["_last_scrolled_page"] = page_key
        js_body = f"""
        <!-- scroll:{page_key} -->
        <script>
            (function() {{
                const targets = [
                    document.querySelector('section.stMain'),
                    document.querySelector('section.main'),
                    document.querySelector('[data-testid="stMain"]'),
                    document.querySelector('[data-testid="stAppViewContainer"]')
                ];
                targets.forEach(el => {{
                    if (el) el.scrollTo({{ top: 0, behavior: 'instant' }});
                }});
                window.scrollTo(0, 0);
            }})();
        </script>
        """
        if hasattr(st, "html"):
            st.html(js_body, unsafe_allow_javascript=True)
        else:
            import streamlit.components.v1 as components
            components.html(js_body, height=0)


# ─────────────────────────────────────────────
# Custom CSS – ChatGPT-Inspired Dark Mode
# ─────────────────────────────────────────────
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg-main: #000000;
    --bg-sidebar: #0d0d0d;
    --bg-card: #141414;
    --bg-secondary: #1e1e1e;
    --bg-hover: #262626;
    --border: #2c2c2c;
    --border-subtle: #1f1f1f;
    --text-primary: #ececec;
    --text-secondary: #9b9b9b;
    --text-muted: #6e6e6e;
    --btn-bg: #ececec;
    --btn-text: #141414;
}

/* ── Global Canvas ── */
html, body,
[data-testid="stApp"],
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: var(--bg-main) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

/* Keep header transparent & preserve sidebar expand button; hide deploy/menu noise */
header[data-testid="stHeader"] {
    background-color: transparent !important;
}
#MainMenu,
footer,
[data-testid="stAppDeployButton"],
[data-testid="stToolbarActions"] {
    display: none !important;
}
[data-testid="stExpandSidebarButton"],
[data-testid="collapsedControl"] {
    color: var(--text-primary) !important;
}

.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 3.5rem !important;
    max-width: 900px !important;
}

/* ── Typography (preserve Streamlit Material icon fonts) ── */
h1, h2, h3, h4, h5, h6 {
    color: var(--text-primary) !important;
    font-family: 'Inter', -apple-system, sans-serif !important;
    letter-spacing: -0.02em !important;
}
.stMarkdown p,
.stMarkdown li,
label:not([data-baseweb="checkbox"]):not([data-baseweb="radio"]) {
    font-family: 'Inter', -apple-system, sans-serif !important;
}

/* ── Left Sidebar (ChatGPT-style) ── */
section[data-testid="stSidebar"] {
    background-color: var(--bg-sidebar) !important;
    border-right: 1px solid var(--border-subtle) !important;
}
section[data-testid="stSidebar"] > div:first-child {
    padding-top: 1rem !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button {
    color: var(--text-secondary) !important;
}

.sb-brand {
    padding: 0.35rem 0.45rem 1.15rem 0.45rem;
    border-bottom: 1px solid var(--border-subtle);
    margin-bottom: 0.85rem;
}
.sb-brand-row {
    display: flex;
    align-items: center;
    gap: 12px;
}
.sb-logo-box {
    width: 42px;
    height: 42px;
    border-radius: 11px;
    background: linear-gradient(180deg, #222222 0%, #151515 100%);
    border: 1px solid #333333;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: var(--text-primary);
    flex-shrink: 0;
}
.sb-brand-name {
    font-size: 1.42rem;
    font-weight: 700;
    color: #ffffff;
    letter-spacing: -0.03em;
    line-height: 1.15;
}
.sb-brand-iq {
    color: #9e9e9e;
    font-weight: 600;
}
.sb-brand-tag {
    font-size: 0.75rem;
    color: var(--text-secondary);
    margin-top: 3px;
    letter-spacing: 0.01em;
}

/* Sidebar radio navigation */
section[data-testid="stSidebar"] [data-testid="stRadio"] > label {
    display: none !important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] > div[role="radiogroup"] {
    gap: 4px !important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label {
    background-color: transparent !important;
    border-radius: 8px !important;
    padding: 10px 12px !important;
    margin: 0 !important;
    cursor: pointer !important;
    transition: background-color 0.15s ease, color 0.15s ease !important;
    width: 100% !important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:hover {
    background-color: var(--bg-secondary) !important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
    background-color: var(--bg-hover) !important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child {
    display: none !important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label p {
    color: var(--text-secondary) !important;
    font-size: 0.9rem !important;
    font-weight: 500 !important;
    margin: 0 !important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:hover p,
section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p {
    color: var(--text-primary) !important;
}

.sb-footer {
    margin-top: 1.5rem;
    padding-top: 0.9rem;
    border-top: 1px solid var(--border-subtle);
    font-size: 0.72rem;
    color: var(--text-muted);
    text-align: center;
}

/* ── Persistent Top App Bar ── */
.top-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.2rem 0 1.15rem 0;
    border-bottom: 1px solid var(--border-subtle);
    margin-bottom: 2rem;
}
.top-bar-left {
    display: flex;
    align-items: center;
    gap: 14px;
}
.top-bar-mark {
    width: 46px;
    height: 46px;
    border-radius: 12px;
    background: linear-gradient(180deg, #242424 0%, #151515 100%);
    border: 1px solid #353535;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: #ffffff;
    flex-shrink: 0;
}
.top-bar-title-group {
    display: flex;
    flex-direction: column;
}
.top-bar-name {
    font-size: 1.65rem;
    font-weight: 700;
    color: #ffffff;
    letter-spacing: -0.03em;
    line-height: 1.1;
}
.top-bar-iq {
    color: #a0a0a0;
    font-weight: 600;
}
.top-bar-sub {
    font-size: 0.78rem;
    color: var(--text-secondary);
    margin-top: 3px;
    letter-spacing: 0.02em;
}
.top-bar-badge {
    font-size: 0.78rem;
    font-weight: 500;
    color: var(--text-secondary);
    background-color: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 6px 14px;
}

/* ── Clickable Brand Header Overlays (Top Bar & Sidebar) ── */
.st-key-top_brand_btn_wrap,
.st-key-sb_brand_btn_wrap {
    position: relative !important;
}
.st-key-top_brand_btn_wrap [data-testid="stElementContainer"]:has([data-testid="stButton"]),
.st-key-sb_brand_btn_wrap [data-testid="stElementContainer"]:has([data-testid="stButton"]) {
    position: absolute !important;
    top: 0 !important;
    left: 0 !important;
    height: 62px !important;
    margin: 0 !important;
    z-index: 10 !important;
}
.st-key-top_brand_btn_wrap [data-testid="stElementContainer"]:has([data-testid="stButton"]) {
    width: 300px !important;
}
.st-key-sb_brand_btn_wrap [data-testid="stElementContainer"]:has([data-testid="stButton"]) {
    width: 100% !important;
}
.st-key-top_brand_btn_wrap [data-testid="stButton"],
.st-key-sb_brand_btn_wrap [data-testid="stButton"],
.st-key-top_brand_btn_wrap [data-testid="stButton"] button,
.st-key-sb_brand_btn_wrap [data-testid="stButton"] button {
    width: 100% !important;
    height: 100% !important;
    opacity: 0 !important;
    cursor: pointer !important;
    padding: 0 !important;
    margin: 0 !important;
    transform: none !important;
}
.st-key-top_brand_btn_wrap:has([data-testid="stButton"]:hover) .top-bar-mark,
.st-key-sb_brand_btn_wrap:has([data-testid="stButton"]:hover) .sb-logo-box {
    border-color: #555555 !important;
}
.st-key-top_brand_btn_wrap:has([data-testid="stButton"]:hover) .top-bar-name,
.st-key-sb_brand_btn_wrap:has([data-testid="stButton"]:hover) .sb-brand-name {
    opacity: 0.85;
}

/* ── Primary Buttons ── */
.stButton > button {
    background-color: var(--btn-bg) !important;
    color: var(--btn-text) !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.94rem !important;
    padding: 0.68rem 1.5rem !important;
    white-space: nowrap !important;
    transition: opacity 0.15s ease, transform 0.1s ease !important;
}
.stButton > button p,
.stButton > button span {
    color: var(--btn-text) !important;
    font-weight: 600 !important;
}
.stButton > button:hover {
    opacity: 0.9 !important;
    transform: translateY(-1px) !important;
}
.stButton > button:active {
    transform: translateY(0) !important;
}

/* ── Home Hero & Showcase ── */
.hero-wrap {
    text-align: center;
    padding: 2.2rem 1rem 1.6rem 1rem;
    max-width: 680px;
    margin: 0 auto;
}
.hero-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background-color: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 6px 14px;
    font-size: 0.76rem;
    font-weight: 500;
    color: var(--text-secondary);
    margin-bottom: 1.35rem;
}
.hero-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background-color: var(--text-primary);
    display: inline-block;
}
.hero-title {
    font-size: 2.75rem;
    font-weight: 700;
    line-height: 1.14;
    letter-spacing: -0.03em;
    color: var(--text-primary);
    margin: 0 0 1rem 0;
}
.hero-desc {
    font-size: 1.02rem;
    line-height: 1.65;
    color: var(--text-secondary);
    max-width: 540px;
    margin: 0 auto;
}

/* ChatGPT-inspired Valuation Console Card */
.console-card {
    background-color: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 22px 24px;
    margin: 2rem auto 2.2rem auto;
    max-width: 740px;
}
.console-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    padding-bottom: 14px;
    border-bottom: 1px solid var(--border-subtle);
    margin-bottom: 16px;
}
.console-heading {
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--text-primary);
}
.console-status {
    font-size: 0.74rem;
    color: var(--text-secondary);
    background-color: var(--bg-secondary);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 3px 10px;
}
.console-intro {
    font-size: 0.9rem;
    line-height: 1.65;
    color: var(--text-secondary);
    margin: 0 0 18px 0;
}
.console-steps {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
}
.console-step {
    background-color: var(--bg-secondary);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 14px;
}
.console-step-num {
    font-size: 0.7rem;
    font-weight: 600;
    color: var(--text-muted);
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 5px;
}
.console-step-title {
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--text-primary);
    margin-bottom: 4px;
}
.console-step-meta {
    font-size: 0.78rem;
    color: var(--text-secondary);
    line-height: 1.45;
}

/* Equal-height Feature Highlights Grid */
.features-section-title {
    text-align: center;
    font-size: 0.74rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--text-muted);
    margin-bottom: 1rem;
}
.features-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 16px;
    margin-top: 0.5rem;
}
.feat-card {
    background-color: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 22px 20px;
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    text-align: left;
    transition: border-color 0.2s ease, background-color 0.2s ease;
}
.feat-card:hover {
    border-color: var(--border);
    background-color: #171717;
}
.feat-icon-wrap {
    width: 38px;
    height: 38px;
    border-radius: 10px;
    background-color: var(--bg-secondary);
    border: 1px solid var(--border);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: var(--text-primary);
    margin-bottom: 14px;
}
.feat-title {
    font-size: 0.96rem;
    font-weight: 600;
    color: var(--text-primary);
    margin-bottom: 6px;
}
.feat-desc {
    font-size: 0.84rem;
    line-height: 1.58;
    color: var(--text-secondary);
    margin: 0;
}

@media (max-width: 720px) {
    .hero-title { font-size: 2rem; }
    .console-steps, .features-grid { grid-template-columns: 1fr; }
}

/* ── Predict Page Styling ── */
.page-subtitle {
    color: var(--text-secondary);
    font-size: 0.93rem;
    margin-top: -0.25rem;
    margin-bottom: 1.5rem;
    line-height: 1.6;
}
.sec-hdr {
    font-size: 0.74rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: var(--text-muted);
    margin: 1.5rem 0 0.75rem 0;
}

/* Form Widgets */
[data-testid="stSelectbox"] label p,
[data-testid="stNumberInput"] label p,
[data-testid="stTextInput"] label p,
[data-testid="stSlider"] label p,
[data-testid="stRadio"] > label p {
    color: var(--text-primary) !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
}
[data-testid="stSelectbox"] > div > div,
[data-testid="stNumberInput"] > div > div,
[data-testid="stTextInput"] > div > div {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text-primary) !important;
}
[data-testid="stSelectbox"] input,
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input {
    color: var(--text-primary) !important;
    caret-color: var(--text-primary) !important;
}
[data-testid="stTextInput"] input::placeholder {
    color: var(--text-muted) !important;
    opacity: 1 !important;
}
[data-testid="stNumberInput"] button {
    background-color: var(--bg-secondary) !important;
    color: var(--text-primary) !important;
    border-color: var(--border) !important;
}
[data-testid="stCheckbox"] label p {
    color: var(--text-primary) !important;
    font-size: 0.9rem !important;
}
[data-testid="stRadio"] div[role="radiogroup"] label p {
    color: var(--text-primary) !important;
    font-size: 0.9rem !important;
}
[data-baseweb="popover"] [role="listbox"],
[data-baseweb="menu"] {
    background-color: var(--bg-secondary) !important;
    border: 1px solid var(--border) !important;
}
[data-baseweb="menu"] li,
[data-baseweb="select"] [role="option"] {
    background-color: var(--bg-secondary) !important;
    color: var(--text-primary) !important;
}
[data-baseweb="menu"] li:hover,
[data-baseweb="select"] [role="option"]:hover {
    background-color: var(--bg-hover) !important;
}

hr {
    border-color: var(--border-subtle) !important;
    margin: 1.5rem 0 !important;
}

/* Result Cards */
.stDialog [role="dialog"],
[data-testid="stDialog"] [role="dialog"] {
    background: linear-gradient(160deg, #171717 0%, #101010 100%) !important;
    border: 1px solid #303030 !important;
    border-radius: 20px !important;
    box-shadow: 0 24px 80px rgba(0, 0, 0, 0.65) !important;
}
[data-testid="stDialog"] [role="dialog"] h2 {
    color: var(--text-primary) !important;
    font-size: 1.08rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.02em !important;
}
[data-testid="stDialog"] [role="dialog"] [data-testid="stMarkdown"] {
    color: var(--text-primary);
}
.prediction-result {
    position: relative;
    overflow: hidden;
    background:
        radial-gradient(ellipse at 50% 0%, rgba(255, 255, 255, 0.08), transparent 58%),
        linear-gradient(155deg, #1d1d1d 0%, #141414 72%);
    border: 1px solid #333333;
    border-radius: 16px;
    padding: 30px 24px 26px;
    margin-bottom: 0.9rem;
    text-align: center;
}
.prediction-result-icon {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 46px;
    height: 46px;
    margin-bottom: 18px;
    border: 1px solid #414141;
    border-radius: 14px;
    background: linear-gradient(145deg, #2a2a2a, #191919);
    color: #f0f0f0;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08);
}
.prediction-result-icon svg {
    width: 21px;
    height: 21px;
}
.prediction-result-label {
    color: #a5a5a5;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.14em;
    text-transform: uppercase;
}
.prediction-result-price {
    margin-top: 9px;
    color: #f5f5f5;
    font-size: clamp(2rem, 7vw, 2.8rem);
    font-weight: 700;
    letter-spacing: -0.055em;
    line-height: 1.15;
    overflow-wrap: anywhere;
}
.prediction-result-divider {
    width: 100%;
    height: 1px;
    margin: 22px 0 16px;
    background: linear-gradient(90deg, transparent, #373737 18%, #373737 82%, transparent);
}
.prediction-result-details {
    color: #b4b4b4;
    font-size: 0.86rem;
    line-height: 1.65;
}
.prediction-result-caption {
    margin-top: 16px;
    color: #858585;
    font-size: 0.72rem;
    letter-spacing: 0.01em;
}
.res-placeholder {
    background-color: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 36px 24px;
    text-align: center;
    margin-top: 1.4rem;
}
.res-placeholder-title {
    font-size: 0.98rem;
    font-weight: 600;
    color: var(--text-primary);
    margin: 10px 0 6px 0;
}
.res-placeholder-text {
    color: var(--text-secondary);
    font-size: 0.88rem;
    line-height: 1.6;
    max-width: 460px;
    margin: 0 auto;
}
.res-price {
    background-color: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 32px 24px;
    text-align: center;
    margin-top: 1.4rem;
}
.res-price .p-lbl {
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-secondary);
    margin-bottom: 8px;
}
.res-price .p-val {
    font-size: 2.15rem;
    font-weight: 700;
    color: var(--text-primary);
}
.res-price .p-note {
    font-size: 0.88rem;
    color: var(--text-secondary);
    margin-top: 10px;
}

/* ── About Page Cards ── */
.about-card {
    background-color: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 22px 24px;
    margin-bottom: 1rem;
}
.about-card h3 {
    font-size: 1rem !important;
    font-weight: 600 !important;
    margin: 0 0 8px 0 !important;
}
.about-card p,
.about-card li {
    color: var(--text-secondary) !important;
    font-size: 0.9rem !important;
    line-height: 1.65 !important;
}
.about-card ul {
    margin: 0;
    padding-left: 1.2rem;
}
</style>
"""

# Minimal monochrome SVG icons
def make_logo_svg(size: int = 24) -> str:
    """Return a crisp architectural EstateIQ SVG emblem scaled to `size`."""
    return f"""
    <svg width="{size}" height="{size}" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg">
      <path d="M3.5 12.5L14 4L24.5 12.5" stroke="#ECECEC" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M6.5 11.5V23H21.5V11.5" stroke="#9B9B9B" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M10.5 23V16.5" stroke="#ECECEC" stroke-width="2" stroke-linecap="round"/>
      <path d="M14 23V13" stroke="#ECECEC" stroke-width="2" stroke-linecap="round"/>
      <path d="M17.5 23V15" stroke="#ECECEC" stroke-width="2" stroke-linecap="round"/>
      <circle cx="14" cy="4" r="1.5" fill="#ECECEC"/>
    </svg>
    """


LOGO_SVG_TOP = make_logo_svg(26)
LOGO_SVG_SIDEBAR = make_logo_svg(24)

ICON_VALUATION = """
<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
  <path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83"></path>
</svg>
"""

ICON_FORM = """
<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
  <rect x="3" y="4" width="18" height="16" rx="2"></rect>
  <path d="M7 9h10M7 13h6M7 17h4"></path>
</svg>
"""

ICON_INSIGHTS = """
<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
  <path d="M3 3v18h18"></path>
  <path d="M7 14l4-4 4 3 5-6"></path>
</svg>
"""


# ─────────────────────────────────────────────
# Sidebar Navigation
# ─────────────────────────────────────────────
def render_sidebar() -> str:
    """Render the left sidebar navigation and return the selected page."""
    with st.sidebar:
        with st.container(key="sb_brand_btn_wrap"):
            st.markdown(
                f"""
                <div class="sb-brand">
                    <div class="sb-brand-row">
                        <span class="sb-logo-box">{LOGO_SVG_SIDEBAR}</span>
                        <div>
                            <div class="sb-brand-name">Estate<span class="sb-brand-iq">IQ</span></div>
                            <div class="sb-brand-tag">Intelligent Property Valuation</div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.button(
                "EstateIQ Home",
                key="sb_home_btn",
                on_click=navigate_to,
                args=(NAV_HOME,),
            )

        selected = st.radio(
            "Navigation",
            options=NAV_OPTIONS,
            key="nav_radio",
            label_visibility="collapsed",
        )

        st.markdown(
            '<div class="sb-footer">EstateIQ &middot; ML Property Valuation</div>',
            unsafe_allow_html=True,
        )

    return selected


# ─────────────────────────────────────────────
# Persistent Top App Bar
# ─────────────────────────────────────────────
def render_top_bar(current_nav: str) -> None:
    """Display the EstateIQ name at the top of every window."""
    labels = {
        NAV_HOME: "Home",
        NAV_PREDICT: "Predict Property",
        NAV_ABOUT: "About",
    }
    with st.container(key="top_brand_btn_wrap"):
        st.markdown(
            f"""
            <div class="top-bar">
                <div class="top-bar-left">
                    <span class="top-bar-mark">{LOGO_SVG_TOP}</span>
                    <div class="top-bar-title-group">
                        <span class="top-bar-name">Estate<span class="top-bar-iq">IQ</span></span>
                        <span class="top-bar-sub">Intelligent Property Valuation</span>
                    </div>
                </div>
                <span class="top-bar-badge">{labels.get(current_nav, '')}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "EstateIQ Home",
            key="top_home_btn",
            on_click=navigate_to,
            args=(NAV_HOME,),
        )


# ─────────────────────────────────────────────
# Home Page
# ─────────────────────────────────────────────
def page_home() -> None:
    scroll_to_top("home")

    st.markdown(
        """
        <div class="hero-wrap">
            <div class="hero-pill">
                <span class="hero-dot"></span>
                Intelligent Property Valuation
            </div>
            <h1 class="hero-title">Discover Your Property's Worth.</h1>
            <p class="hero-desc">
                Estimate property values with a smarter approach. Enter your property
                details and explore intelligent real estate valuation.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Centered CTA button using callback so sidebar & page switch cleanly
    _, col_btn, _ = st.columns([1.2, 1.1, 1.2])
    with col_btn:
        st.button(
            "Estimate Property Value →",
            on_click=navigate_to,
            args=(NAV_PREDICT,),
            use_container_width=True,
            key="home_cta_btn",
        )

    # Modern AI Workspace Overview Card
    st.markdown(
        """
        <div class="console-card">
            <div class="console-top">
                <span class="console-heading">EstateIQ Valuation Workflow</span>
                <span class="console-status">17 Structured Inputs &middot; Ready for ML</span>
            </div>
            <p class="console-intro">
                Make smarter property decisions with intelligent, data-driven house price
                estimation. Complete a streamlined three-section property profile designed
                for seamless integration with a trained valuation model.
            </p>
            <div class="console-steps">
                <div class="console-step">
                    <div class="console-step-num">Step 01</div>
                    <div class="console-step-title">Location &amp; Area</div>
                    <div class="console-step-meta">City, society, sub-location, and total area in Marla.</div>
                </div>
                <div class="console-step">
                    <div class="console-step-num">Step 02</div>
                    <div class="console-step-title">Rooms &amp; Condition</div>
                    <div class="console-step-meta">Bedrooms, bathrooms, storeys, kitchens, lounges, parking, and furnishing.</div>
                </div>
                <div class="console-step">
                    <div class="console-step-num">Step 03</div>
                    <div class="console-step-title">Plot &amp; Utilities</div>
                    <div class="console-step-meta">Corner plot, park/main road facing, Sui gas, and solar availability.</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Three Feature Highlights in an equal-height CSS Grid
    st.markdown('<div class="features-section-title">Platform Highlights</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="features-grid">
            <div class="feat-card">
                <div class="feat-icon-wrap">{ICON_VALUATION}</div>
                <div class="feat-title">Smart Valuation</div>
                <p class="feat-desc">Machine Learning-based property estimation built around real residential pricing factors.</p>
            </div>
            <div class="feat-card">
                <div class="feat-icon-wrap">{ICON_FORM}</div>
                <div class="feat-title">Simple Experience</div>
                <p class="feat-desc">Easy-to-use property information form organized into clear, balanced sections.</p>
            </div>
            <div class="feat-card">
                <div class="feat-icon-wrap">{ICON_INSIGHTS}</div>
                <div class="feat-title">Data-Driven Insights</div>
                <p class="feat-desc">Property valuation based on relevant features including location, size, and amenities.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────
# Dependent Dropdown Callbacks (City -> Society -> Location)
# ─────────────────────────────────────────────
def on_city_change(
    societies_by_city: dict[str, list[str]],
    locations_by_city_society: dict[tuple[str, str], list[str]],
) -> None:
    """Reset Society and Location when City changes so stale options never persist."""
    new_city = st.session_state["inp_City"]
    valid_societies = societies_by_city.get(new_city, [])
    new_society = valid_societies[0] if valid_societies else ""
    valid_locations = locations_by_city_society.get((new_city, new_society), [])
    new_location = valid_locations[0] if valid_locations else ""

    st.session_state["inp_Society"] = new_society
    st.session_state["inp_Location"] = new_location
    if "property_inputs" in st.session_state:
        st.session_state["property_inputs"]["City"] = new_city
        st.session_state["property_inputs"]["Society"] = new_society
        st.session_state["property_inputs"]["Location"] = new_location


def on_society_change(
    locations_by_city_society: dict[tuple[str, str], list[str]],
) -> None:
    """Reset Location when Society changes so stale options never persist."""
    cur_city = st.session_state["inp_City"]
    new_society = st.session_state["inp_Society"]
    valid_locations = locations_by_city_society.get((cur_city, new_society), [])
    new_location = valid_locations[0] if valid_locations else ""

    st.session_state["inp_Location"] = new_location
    if "property_inputs" in st.session_state:
        st.session_state["property_inputs"]["Society"] = new_society
        st.session_state["property_inputs"]["Location"] = new_location


@st.dialog("Prediction Results")
def show_prediction_result(result: dict) -> None:
    if result.get("ok"):
        formatted_price = format_pkr(result["price"])
        st.markdown(
            f"""
            <div class="prediction-result">
                <div class="prediction-result-icon">{ICON_INSIGHTS}</div>
                <div class="prediction-result-label">Estimated Property Value</div>
                <div class="prediction-result-price">{formatted_price}</div>
                <div class="prediction-result-divider"></div>
                <div class="prediction-result-details">{result.get("explanation", "")}</div>
                <div class="prediction-result-caption">AI-powered estimate based on your property details</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="res-placeholder">
                <div style="color:#9b9b9b;display:inline-flex;">{ICON_VALUATION}</div>
                <div class="res-placeholder-title">Prediction Unavailable</div>
                <p class="res-placeholder-text">{result["error"]}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────
# Predict Property Page (17 Proposed Features)
# ─────────────────────────────────────────────
def page_predict() -> None:
    scroll_to_top("predict")

    meta = load_dataset_metadata(str(DATASET_PATH))
    if not meta.get("ok"):
        st.markdown("## Property Valuation")
        st.markdown(
            f"""
            <div class="res-placeholder">
                <div style="color:#9b9b9b;display:inline-flex;">{ICON_VALUATION}</div>
                <div class="res-placeholder-title">Dataset Unavailable</div>
                <p class="res-placeholder-text">{meta["error"]}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    cities: list[str] = meta["cities"]
    societies_by_city: dict[str, list[str]] = meta["societies_by_city"]
    locations_by_city_society: dict[tuple[str, str], list[str]] = meta["locations_by_city_society"]
    valid_combinations: set[tuple[str, str, str]] = meta["valid_combinations"]
    furnishing_options: list[str] = meta["furnishing_options"]
    condition_options: list[str] = meta["condition_options"]
    defaults: dict = meta["defaults"]

    saved = st.session_state["property_inputs"]
    for field, default_val in defaults.items():
        if field not in saved:
            saved[field] = default_val

    # Validate saved hierarchy against dataset before restoring widget state
    if saved.get("City") not in cities:
        saved["City"] = defaults["City"]
    valid_saved_societies = societies_by_city[saved["City"]]
    if saved.get("Society") not in valid_saved_societies:
        saved["Society"] = valid_saved_societies[0]
    valid_saved_locations = locations_by_city_society[(saved["City"], saved["Society"])]
    if saved.get("Location") not in valid_saved_locations:
        saved["Location"] = valid_saved_locations[0]

    if saved.get("Furnishing_Status") not in furnishing_options:
        saved["Furnishing_Status"] = defaults["Furnishing_Status"]
    if saved.get("Condition") not in condition_options:
        saved["Condition"] = defaults["Condition"]
    for b_field in BOOLEAN_FIELDS:
        val = saved.get(b_field, defaults[b_field])
        saved[b_field] = val if isinstance(val, bool) else str(val).strip().lower() in {"yes", "true", "1"}

    for field, val in saved.items():
        widget_key = f"inp_{field}"
        if widget_key not in st.session_state:
            st.session_state[widget_key] = int(round(float(val))) if field == "Area_Marla" else val

    # Ensure active session_state hierarchy keys are always valid
    if st.session_state.get("inp_City") not in cities:
        st.session_state["inp_City"] = defaults["City"]
    cur_city = st.session_state["inp_City"]
    society_options = societies_by_city[cur_city]

    if st.session_state.get("inp_Society") not in society_options:
        st.session_state["inp_Society"] = society_options[0]
    cur_society = st.session_state["inp_Society"]
    location_options = locations_by_city_society[(cur_city, cur_society)]

    if st.session_state.get("inp_Location") not in location_options:
        st.session_state["inp_Location"] = location_options[0]

    if st.session_state.get("inp_Furnishing_Status") not in furnishing_options:
        st.session_state["inp_Furnishing_Status"] = defaults["Furnishing_Status"]
    if st.session_state.get("inp_Condition") not in condition_options:
        st.session_state["inp_Condition"] = defaults["Condition"]
    for b_field in BOOLEAN_FIELDS:
        b_key = f"inp_{b_field}"
        val = st.session_state.get(b_key, defaults[b_field])
        st.session_state[b_key] = val if isinstance(val, bool) else str(val).strip().lower() in {"yes", "true", "1"}
    for n_field, (n_min, n_max) in NUMERIC_BOUNDS.items():
        n_key = f"inp_{n_field}"
        raw_val = st.session_state.get(n_key, defaults[n_field])
        st.session_state[n_key] = min(n_max, max(n_min, int(round(float(raw_val)))))

    st.markdown("## Property Valuation")
    st.markdown(
        '<p class="page-subtitle">Enter your property details across the three sections below '
        "to prepare a valuation estimate.</p>",
        unsafe_allow_html=True,
    )

    # ── Section A: Location & Area (City -> Society -> Location) ──
    st.markdown(
        '<div class="sec-hdr">Section A — Location &amp; Area</div>',
        unsafe_allow_html=True,
    )
    col1, col2 = st.columns(2)
    with col1:
        city = st.selectbox(
            "City",
            options=cities,
            key="inp_City",
            on_change=on_city_change,
            args=(societies_by_city, locations_by_city_society),
            help="Select the city first to load its housing societies.",
        )
    with col2:
        society = st.selectbox(
            "Society",
            options=society_options,
            key="inp_Society",
            on_change=on_society_change,
            args=(locations_by_city_society,),
            help="Societies available in the selected city.",
        )

    location = st.selectbox(
        "Location",
        options=location_options,
        key="inp_Location",
        help="Locations belonging to the selected city and society.",
    )

    area_marla = st.slider(
        "Area (Marla)",
        min_value=3,
        max_value=40,
        step=1,
        key="inp_Area_Marla",
        help="Total plot or covered area in Marla.",
    )

    st.divider()

    # ── Section B: Interior, Structure & Condition ──
    st.markdown(
        '<div class="sec-hdr">Section B — Interior, Structure &amp; Condition</div>',
        unsafe_allow_html=True,
    )
    col3, col4 = st.columns(2)
    with col3:
        bedrooms = st.number_input(
            "Bedrooms",
            min_value=NUMERIC_BOUNDS["Bedrooms"][0],
            max_value=NUMERIC_BOUNDS["Bedrooms"][1],
            step=1,
            key="inp_Bedrooms",
            help="Total number of bedrooms (2 to 8).",
        )
    with col4:
        bathrooms = st.number_input(
            "Bathrooms",
            min_value=NUMERIC_BOUNDS["Bathrooms"][0],
            max_value=NUMERIC_BOUNDS["Bathrooms"][1],
            step=1,
            key="inp_Bathrooms",
            help="Total number of bathrooms (1 to 9).",
        )

    col5, col6 = st.columns(2)
    with col5:
        storeys = st.number_input(
            "Storeys",
            min_value=NUMERIC_BOUNDS["Storeys"][0],
            max_value=NUMERIC_BOUNDS["Storeys"][1],
            step=1,
            key="inp_Storeys",
            help="Number of storeys in the property (1 to 3).",
        )
    with col6:
        kitchens = st.number_input(
            "Kitchens",
            min_value=NUMERIC_BOUNDS["Kitchens"][0],
            max_value=NUMERIC_BOUNDS["Kitchens"][1],
            step=1,
            key="inp_Kitchens",
            help="Total number of kitchens (1 to 2).",
        )

    col7, col8 = st.columns(2)
    with col7:
        tv_lounges = st.number_input(
            "TV Lounges",
            min_value=NUMERIC_BOUNDS["TV_Lounges"][0],
            max_value=NUMERIC_BOUNDS["TV_Lounges"][1],
            step=1,
            key="inp_TV_Lounges",
            help="Number of TV lounges / living areas (1 to 2).",
        )
    with col8:
        car_parking_spaces = st.number_input(
            "Car Parking Spaces",
            min_value=NUMERIC_BOUNDS["Car_Parking_Spaces"][0],
            max_value=NUMERIC_BOUNDS["Car_Parking_Spaces"][1],
            step=1,
            key="inp_Car_Parking_Spaces",
            help="Number of dedicated car parking spaces (1 to 5).",
        )

    col9, col10 = st.columns(2)
    with col9:
        condition = st.selectbox(
            "Condition",
            options=condition_options,
            key="inp_Condition",
            help="Overall maintenance and structural condition.",
        )
    with col10:
        furnishing_status = st.selectbox(
            "Furnishing Status",
            options=furnishing_options,
            key="inp_Furnishing_Status",
            help="Current furnishing state of the property.",
        )

    st.divider()

    # ── Section C: Plot Features & Utilities ──
    st.markdown(
        '<div class="sec-hdr">Section C — Plot Features &amp; Utilities</div>',
        unsafe_allow_html=True,
    )
    col11, col12, col13 = st.columns(3)
    with col11:
        corner_plot = st.checkbox("Corner Plot", key="inp_Corner_Plot")
        park_facing = st.checkbox("Park Facing", key="inp_Park_Facing")
    with col12:
        main_road_facing = st.checkbox("Main Road Facing", key="inp_Main_Road_Facing")
        sui_gas_available = st.checkbox("Sui Gas Available", key="inp_Sui_Gas_Available")
    with col13:
        solar_installed = st.checkbox("Solar Installed", key="inp_Solar_Installed")

    # Persist current values across navigation using exact feature names
    input_data = {
        "City": city,
        "Society": society,
        "Location": location,
        "Area_Marla": area_marla,
        "Bedrooms": bedrooms,
        "Bathrooms": bathrooms,
        "Storeys": storeys,
        "Kitchens": kitchens,
        "TV_Lounges": tv_lounges,
        "Furnishing_Status": furnishing_status,
        "Condition": condition,
        "Car_Parking_Spaces": car_parking_spaces,
        "Corner_Plot": corner_plot,
        "Park_Facing": park_facing,
        "Main_Road_Facing": main_road_facing,
        "Sui_Gas_Available": sui_gas_available,
        "Solar_Installed": solar_installed,
    }
    st.session_state["property_inputs"] = input_data

    st.divider()

    predict_clicked = st.button(
        "Predict Price",
        key="predict_submit_btn",
        use_container_width=True,
    )

    # ── Prediction Result Section ──
    if predict_clicked:
        result = predict_house_price(input_data, valid_combinations=valid_combinations)
        show_prediction_result(result)


# ─────────────────────────────────────────────
# About Page
# ─────────────────────────────────────────────
def page_about() -> None:
    scroll_to_top("about")

    st.markdown("## About EstateIQ")
    st.markdown(
        '<p class="page-subtitle">'
        "EstateIQ is an intelligent property valuation application developed as a "
        "university Machine Learning project. Its objective is to estimate house prices "
        "using property characteristics and data-driven machine learning techniques."
        "</p>",
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="about-card">
            <h3>Project Objective</h3>
            <p>
                EstateIQ aims to provide a clear, accessible interface for residential
                property price estimation. By capturing structured property attributes
                such as location, area, rooms, and facilities, the platform prepares
                inputs cleanly for predictive machine learning inference.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="about-card">
            <h3>Technology Stack</h3>
            <ul>
                <li><strong>Python</strong> — Core application logic and data handling</li>
                <li><strong>Streamlit</strong> — Interactive web frontend framework</li>
                <li><strong>Machine Learning</strong> — Predictive valuation model (planned integration)</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="about-card">
            <h3>Future Capabilities</h3>
            <ul>
                <li>Direct integration of the trained house price prediction model</li>
                <li>Formatted PKR valuation output with contextual explanations</li>
                <li>Support for broader property coverage and comparative insights</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────
def main() -> None:
    meta = load_dataset_metadata(str(DATASET_PATH))
    init_state(meta.get("defaults") if meta.get("ok") else None)
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Warm-load and cache CatBoost model & fitted preprocessor once at startup
    model_path = resolve_model_path()
    if model_path is not None:
        try:
            load_catboost_model(str(model_path))
        except (CatBoostError, OSError, ValueError):
            pass
    if PREPROCESSOR_PATH.exists():
        try:
            load_preprocessor(str(PREPROCESSOR_PATH))
        except Exception:
            pass

    current_nav = render_sidebar()
    render_top_bar(current_nav)

    if current_nav == NAV_HOME:
        page_home()
    elif current_nav == NAV_PREDICT:
        page_predict()
    elif current_nav == NAV_ABOUT:
        page_about()


if __name__ == "__main__":
    main()
