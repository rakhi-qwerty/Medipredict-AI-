"""
MediPredict AI - Web Application
---------------------------------
Streamlit-based Clinical Symptom Classification & Disease Prediction System.
Accurate visual recreation matching the reference healthcare dashboard interface.
"""

import os
import json
import pandas as pd
import numpy as np
import streamlit as st

# Import backend inference engine
from src.prediction import DiseasePredictor, MEDICAL_DISCLAIMER

# Page configuration
st.set_page_config(
    page_title="MediPredict - Symptom Predictor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom Healthcare Dashboard Styling - Exact Color Palette & Typography
st.markdown("""
<style>
    /* Google Fonts Import for Clean Inter Typography */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    /* Global App Background & Font */
    html, body, .stApp {
        background-color: #F5F9F7 !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
        color: #0F172A !important;
    }
    
    /* Hide Default Streamlit Chrome & Completely Remove Sidebar */
    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
    footer {visibility: hidden;}
    [data-testid="stSidebar"], [data-testid="stSidebarCollapseButton"] {
        display: none !important;
    }
    
    /* Main Content Container Centering & Padding - Responsive 1100px Max-Width */
    .block-container {
        padding-top: 1.2rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1100px !important;
        width: 100% !important;
        margin: 0 auto !important;
        overflow-x: hidden !important;
    }
    @media (max-width: 1140px) {
        .block-container {
            max-width: 95% !important;
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }
    }

    /* Streamlit Bordered Container Styling (White Cards with Subtle Grey Borders) */
    [data-testid="stVerticalBlockBorderWrapper"] > div {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 14px !important;
        padding: 22px 28px !important;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.02) !important;
    }

    /* Universal Anti-Black Theme Overrides for All Buttons & Pills */
    button,
    [data-testid="stBaseButton-secondary"],
    [data-testid="stBaseButton-primary"],
    [data-testid="stBaseButton-pills"] {
        color: #334155 !important;
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
    }

    /* Prevent Pill Container Clipping & Ensure Horizontal Room */
    [data-testid="stPills"] {
        display: flex !important;
        flex-wrap: wrap !important;
        gap: 8px !important;
        align-items: center !important;
        overflow: visible !important;
    }

    /* Unselected Pill Buttons (Light grey background with subtle border, no text clipping) */
    [data-testid="stBaseButton-pills"] {
        background-color: #F8FAFC !important;
        background: #F8FAFC !important;
        border: 1px solid #CBD5E1 !important;
        color: #334155 !important;
        border-radius: 9999px !important;
        padding: 5px 16px !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
        box-shadow: none !important;
        white-space: nowrap !important;
        overflow: visible !important;
        text-overflow: clip !important;
        flex-shrink: 0 !important;
        transition: all 0.12s ease !important;
    }
    [data-testid="stBaseButton-pills"] p {
        white-space: nowrap !important;
        overflow: visible !important;
        font-size: 0.85rem !important;
    }
    [data-testid="stBaseButton-pills"]:hover {
        background-color: #EEF2F6 !important;
        background: #EEF2F6 !important;
        border-color: #94A3B8 !important;
        color: #0F172A !important;
    }

    /* Selected Pill Buttons (Dark teal #006B63 background with white text) */
    [data-testid="stBaseButton-pills"][aria-selected="true"],
    [data-testid="stBaseButton-pills"][aria-checked="true"],
    [data-testid="stBaseButton-pills"][aria-pressed="true"],
    [data-testid="stBaseButton-pills"][data-selected="true"] {
        background-color: #006B63 !important;
        background: #006B63 !important;
        border: 1px solid #006B63 !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }
    [data-testid="stBaseButton-pills"][aria-selected="true"] p,
    [data-testid="stBaseButton-pills"][aria-checked="true"] p,
    [data-testid="stBaseButton-pills"][aria-pressed="true"] p,
    [data-testid="stBaseButton-pills"][data-selected="true"] p {
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }
    [data-testid="stBaseButton-pills"][aria-selected="true"]:hover,
    [data-testid="stBaseButton-pills"][aria-checked="true"]:hover,
    [data-testid="stBaseButton-pills"][aria-pressed="true"]:hover,
    [data-testid="stBaseButton-pills"][data-selected="true"]:hover {
        background-color: #00534C !important;
        background: #00534C !important;
        color: #FFFFFF !important;
    }

    /* Primary Run Prediction Button (Dark Teal #006B63) */
    button[data-testid="stBaseButton-primary"],
    div[data-testid="stButton"].run-btn button {
        background-color: #006B63 !important;
        background: #006B63 !important;
        border: 1px solid #006B63 !important;
        color: #FFFFFF !important;
        border-radius: 8px !important;
        padding: 9px 24px !important;
        font-size: 0.92rem !important;
        font-weight: 600 !important;
        box-shadow: 0 1px 3px rgba(0, 107, 99, 0.25) !important;
        white-space: nowrap !important;
        overflow: visible !important;
        transition: all 0.15s ease !important;
    }
    button[data-testid="stBaseButton-primary"] p,
    div[data-testid="stButton"].run-btn button p {
        color: #FFFFFF !important;
        font-weight: 600 !important;
        white-space: nowrap !important;
    }
    button[data-testid="stBaseButton-primary"]:hover,
    div[data-testid="stButton"].run-btn button:hover {
        background-color: #00534C !important;
        background: #00534C !important;
        border-color: #00534C !important;
        color: #FFFFFF !important;
        box-shadow: 0 2px 5px rgba(0, 107, 99, 0.35) !important;
    }

    /* Soft Secondary Buttons (Reset, Clear, Try Cases - No Text Truncation) */
    div[data-testid="stButton"].soft-btn button,
    div[data-testid="stButton"].try-pill button {
        background-color: #FFFFFF !important;
        background: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        color: #334155 !important;
        border-radius: 9999px !important;
        padding: 4px 14px !important;
        font-size: 0.83rem !important;
        font-weight: 500 !important;
        height: auto !important;
        min-height: 30px !important;
        white-space: nowrap !important;
        overflow: visible !important;
        text-overflow: clip !important;
        width: 100% !important;
        display: flex !important;
        justify-content: center !important;
        align-items: center !important;
    }
    div[data-testid="stButton"].soft-btn button p,
    div[data-testid="stButton"].try-pill button p {
        white-space: nowrap !important;
        overflow: visible !important;
        font-size: 0.83rem !important;
    }
    div[data-testid="stButton"].soft-btn button:hover,
    div[data-testid="stButton"].try-pill button:hover {
        background-color: #F1F5F4 !important;
        background: #F1F5F4 !important;
        border-color: #94A3B8 !important;
        color: #0F172A !important;
    }

    /* Query Flex Row Container & Chips - Packed closely with 8px gap */
    [data-testid="stColumn"] [data-testid="stHorizontalBlock"]:has(.query-chip-btn) {
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: wrap !important;
        justify-content: flex-start !important;
        align-items: center !important;
        gap: 8px !important;
        width: 100% !important;
    }

    [data-testid="stColumn"] [data-testid="stHorizontalBlock"]:has(.query-chip-btn) > [data-testid="stColumn"] {
        flex: 0 0 auto !important;
        width: auto !important;
        min-width: 0 !important;
        padding: 0 !important;
        margin: 0 !important;
    }

    /* Query Symptom Chip with Remove (×) Button */
    div[data-testid="stButton"].query-chip-btn {
        width: auto !important;
        display: inline-flex !important;
    }
    div[data-testid="stButton"].query-chip-btn button {
        background-color: #F1F5F4 !important;
        background: #F1F5F4 !important;
        border: 1px solid #CBD5E1 !important;
        color: #0F172A !important;
        border-radius: 9999px !important;
        padding: 2px 10px !important;
        font-size: 0.82rem !important;
        font-weight: 500 !important;
        height: 28px !important;
        min-height: 28px !important;
        white-space: nowrap !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        gap: 5px !important;
        width: auto !important;
        box-shadow: none !important;
        transition: all 0.15s ease !important;
    }
    div[data-testid="stButton"].query-chip-btn button p {
        font-size: 0.82rem !important;
        margin: 0 !important;
        color: #0F172A !important;
        white-space: nowrap !important;
        display: inline-flex !important;
        align-items: center !important;
        gap: 4px !important;
    }
    div[data-testid="stButton"].query-chip-btn button:hover {
        background-color: #FEE2E2 !important;
        background: #FEE2E2 !important;
        border-color: #FCA5A5 !important;
        color: #DC2626 !important;
    }
    div[data-testid="stButton"].query-chip-btn button:hover p {
        color: #DC2626 !important;
    }

    /* Additional Notes Text Input */
    div[data-testid="stTextInput"] input {
        border-radius: 8px !important;
        border: 1px solid #D1D5DB !important;
        background-color: #F8FAFA !important;
        font-size: 0.88rem !important;
        padding: 9px 12px !important;
        color: #0F172A !important;
    }
    div[data-testid="stTextInput"] input:focus {
        border-color: #006B63 !important;
        box-shadow: 0 0 0 1px #006B63 !important;
        background-color: #FFFFFF !important;
    }

    /* Streamlit Tabs */
    div[data-testid="stTabs"] button[role="tab"] {
        background-color: transparent !important;
        color: #475569 !important;
        border: none !important;
        font-weight: 500 !important;
        font-size: 0.86rem !important;
    }
    div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: #006B63 !important;
        border-bottom: 2px solid #006B63 !important;
        font-weight: 600 !important;
    }
</style>
""", unsafe_allow_html=True)

# Cache inference engine & artifacts
@st.cache_resource
def load_predictor():
    return DiseasePredictor()

@st.cache_data
def load_cleaned_data():
    if os.path.exists("data/cleaned_medical_data.csv"):
        return pd.read_csv("data/cleaned_medical_data.csv")
    return None

@st.cache_data
def load_metadata():
    if os.path.exists("models/model_metadata.json"):
        with open("models/model_metadata.json", "r") as f:
            return json.load(f)
    return None

predictor = load_predictor()
df_clean = load_cleaned_data()
model_meta = load_metadata()

# Categorized clinical symptom lists
SYMPTOM_CATEGORIES = {
    "All": [
        "Fever", "Cough", "Shortness of breath", "Sore throat", "Fatigue", "Chills",
        "Headache", "Joint Pain", "Chest pain", "Dizziness", "Nausea", "Vomiting",
        "Muscle Pain", "Back Pain", "Abdominal Pain", "Sneezing", "Skin Rash",
        "Itching", "Blurred Vision", "Weakness", "Bloating", "Cramps", "Difficulty breathing"
    ],
    "Respiratory": [
        "Fever", "Cough", "Shortness of breath", "Sore throat", "Chills", "Sneezing", "Difficulty breathing"
    ],
    "General": [
        "Fatigue", "Weakness", "Dizziness", "Chills", "Fever", "Nausea", "Vomiting", "Sadness"
    ],
    "Pain": [
        "Joint Pain", "Chest pain", "Back Pain", "Headache", "Stomach Pain", "Muscle Pain", "Abdominal Pain", "Cramps"
    ]
}

# Session State Initialization
if "nav_page" not in st.session_state:
    st.session_state.nav_page = "Predictor"

if "selected_symptoms" not in st.session_state:
    st.session_state.selected_symptoms = ["Fever", "Cough"]

if "symptoms_version" not in st.session_state:
    st.session_state.symptoms_version = 0

if "active_category" not in st.session_state:
    st.session_state.active_category = "All"

if "additional_notes" not in st.session_state:
    st.session_state.additional_notes = ""

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = predictor.predict("Fever, Cough")


# =====================================================================
# 1. TOP NAVBAR (Slim horizontal bar matching reference)
# =====================================================================
with st.container(border=True):
    col_brand, col_nav, col_badge = st.columns([1.5, 4.8, 1.8], vertical_alignment="center")

    with col_brand:
        st.markdown("""
        <div style="display: flex; align-items: center; gap: 8px;">
            <div style="width: 28px; height: 28px; background-color: #006B63; border-radius: 7px; display: flex; align-items: center; justify-content: center;">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                    <rect x="2" y="7" width="20" height="14" rx="2" ry="2"></rect>
                    <path d="M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"></path>
                    <line x1="12" y1="11" x2="12" y2="17"></line>
                    <line x1="9" y1="14" x2="15" y2="14"></line>
                </svg>
            </div>
            <span style="font-size: 1.18rem; font-weight: 800; color: #0F172A; letter-spacing: -0.3px;">MediPredict</span>
        </div>
        """, unsafe_allow_html=True)

    with col_nav:
        nav_choice = st.pills(
            "Navigation Bar",
            options=["Overview", "Predictor", "Analytics", "Models", "About"],
            default=st.session_state.nav_page,
            key="main_top_nav",
            label_visibility="collapsed"
        )
        if nav_choice != st.session_state.nav_page:
            st.session_state.nav_page = nav_choice
            st.rerun()

    with col_badge:
        acc_str = f"{model_meta.get('metrics', {}).get('Accuracy', 0.931) * 100:.1f}%" if model_meta else "93.1%"
        model_name = model_meta.get('best_model', 'Linear SVM') if model_meta else 'Linear SVM'
        st.markdown(f"""
        <div style="display: flex; justify-content: flex-end;">
            <div style="display: inline-flex; align-items: center; gap: 6px; padding: 5px 14px; background: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 9999px; font-size: 0.82rem; font-weight: 500; color: #334155; white-space: nowrap;">
                <span style="width: 7px; height: 7px; border-radius: 50%; background-color: #10B981; display: inline-block;"></span>
                <span>{model_name} · {acc_str}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)


# =====================================================================
# 2. PREDICTOR PAGE (Matches the Target Screenshot Exactly)
# =====================================================================
if st.session_state.nav_page == "Predictor":

    # --- Hero Header: Title & Try-Case Action Bar ---
    col_hero_left, col_hero_right = st.columns([3.0, 2.8], vertical_alignment="center")

    with col_hero_left:
        st.markdown("""
        <div>
            <div style="font-size: 2rem; font-weight: 800; color: #0F172A; margin: 0; letter-spacing: -0.5px; line-height: 1.2;">Symptom Predictor</div>
            <div style="font-size: 0.92rem; color: #64748B; margin-top: 5px; margin-bottom: 16px;">Select symptoms below and run prediction to view differential results.</div>
        </div>
        """, unsafe_allow_html=True)

    with col_hero_right:
        c_try_txt, c_t1, c_t2, c_t3 = st.columns([0.9, 1.8, 1.1, 1.1], vertical_alignment="center")
        with c_try_txt:
            st.markdown("<div style='text-align: right; color: #64748B; font-size: 0.85rem; font-weight: 500; padding-right: 4px;'>Try case:</div>", unsafe_allow_html=True)
        with c_t1:
            st.markdown('<div class="try-pill">', unsafe_allow_html=True)
            if st.button("Respiratory", key="try_case_resp"):
                st.session_state.selected_symptoms = ["Fever", "Cough"]
                st.session_state.symptoms_version = st.session_state.get('symptoms_version', 0) + 1
                st.session_state.additional_notes = ""
                st.session_state.prediction_result = predictor.predict("Fever, Cough")
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)
        with c_t2:
            st.markdown('<div class="try-pill">', unsafe_allow_html=True)
            if st.button("Joint", key="try_case_joint"):
                st.session_state.selected_symptoms = ["Joint Pain", "Fatigue"]
                st.session_state.symptoms_version = st.session_state.get('symptoms_version', 0) + 1
                st.session_state.additional_notes = ""
                st.session_state.prediction_result = predictor.predict("Joint Pain, Fatigue")
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)
        with c_t3:
            st.markdown('<div class="try-pill">', unsafe_allow_html=True)
            if st.button("Neuro", key="try_case_neuro"):
                st.session_state.selected_symptoms = ["Headache", "Blurred Vision"]
                st.session_state.symptoms_version = st.session_state.get('symptoms_version', 0) + 1
                st.session_state.additional_notes = ""
                st.session_state.prediction_result = predictor.predict("Headache, Blurred Vision")
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

    # --- Clinical Symptoms Input Card (Inside proper white bordered card) ---
    with st.container(border=True):
        # Card Header: Title + Reset Button
        c_head_title, c_head_reset = st.columns([5, 1], vertical_alignment="center")
        with c_head_title:
            st.markdown('<div style="font-size: 1.18rem; font-weight: 700; color: #0F172A;">Clinical Symptoms</div>', unsafe_allow_html=True)
        with c_head_reset:
            st.markdown('<div class="soft-btn" style="text-align: right;">', unsafe_allow_html=True)
            if st.button("Reset", key="reset_clinical_symptoms"):
                st.session_state.selected_symptoms = []
                st.session_state.symptoms_version = st.session_state.get('symptoms_version', 0) + 1
                st.session_state.additional_notes = ""
                st.session_state.prediction_result = None
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

        # Category Filter Pills (All, Respiratory, General, Pain)
        cat_selection = st.pills(
            "Category Filter",
            options=["All", "Respiratory", "General", "Pain"],
            default=st.session_state.active_category,
            key="category_tabs_pills",
            label_visibility="collapsed"
        )
        if cat_selection != st.session_state.active_category:
            st.session_state.active_category = cat_selection
            st.rerun()

        # Symptom Chips (Multi-Select Pills)
        available_symptoms = SYMPTOM_CATEGORIES.get(st.session_state.active_category, SYMPTOM_CATEGORIES["All"])
        defaults_in_category = [s for s in st.session_state.selected_symptoms if s in available_symptoms]

        symptoms_ver = st.session_state.get("symptoms_version", 0)
        pills_key = f"symptom_chips_multi_{st.session_state.active_category}_{symptoms_ver}"

        chosen_chips = st.pills(
            "Symptom Selection Chips",
            options=available_symptoms,
            default=defaults_in_category,
            selection_mode="multi",
            key=pills_key,
            label_visibility="collapsed"
        )

        # Synchronize multi-select state
        if set(chosen_chips) != set(defaults_in_category):
            preserved_other_symptoms = [s for s in st.session_state.selected_symptoms if s not in available_symptoms]
            st.session_state.selected_symptoms = list(chosen_chips) + preserved_other_symptoms
            st.session_state.symptoms_version = symptoms_ver + 1
            st.rerun()

        # Additional Notes Text Input
        st.markdown('<div style="font-size: 0.85rem; font-weight: 500; color: #475569; margin-top: 14px; margin-bottom: 4px;">Additional Notes</div>', unsafe_allow_html=True)
        typed_notes = st.text_input(
            "Additional Notes Input",
            value=st.session_state.additional_notes,
            placeholder="e.g., dizziness, nausea, dry cough",
            key="additional_notes_input",
            label_visibility="collapsed"
        )
        if typed_notes != st.session_state.additional_notes:
            st.session_state.additional_notes = typed_notes

        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

        # Bottom Row: Query with Individual Removable (×) Chips & Run Prediction Button
        c_q_box, c_btn_box = st.columns([4.4, 1.6], vertical_alignment="center")

        with c_q_box:
            if not st.session_state.selected_symptoms:
                st.markdown("""
                <div style="display: flex; align-items: center; gap: 8px;">
                    <span style="font-size: 0.88rem; color: #64748B; font-weight: 500;">Query:</span>
                    <span style="color: #94A3B8; font-style: italic; font-size: 0.86rem;">No symptoms selected.</span>
                </div>
                """, unsafe_allow_html=True)
            else:
                col_widths = [1] * (len(st.session_state.selected_symptoms) + 1)
                q_cols = st.columns(col_widths, vertical_alignment="center")
                with q_cols[0]:
                    st.markdown('<span style="font-size: 0.88rem; color: #64748B; font-weight: 600; white-space: nowrap; margin-right: 4px;">Query:</span>', unsafe_allow_html=True)
                for idx, sym in enumerate(st.session_state.selected_symptoms):
                    with q_cols[idx + 1]:
                        st.markdown('<div class="query-chip-btn">', unsafe_allow_html=True)
                        if st.button(f"{sym} ×", key=f"del_sym_chip_{sym}_{idx}_{st.session_state.get('symptoms_version', 0)}"):
                            st.session_state.selected_symptoms.remove(sym)
                            st.session_state.symptoms_version = st.session_state.get('symptoms_version', 0) + 1
                            st.rerun()
                        st.markdown('</div>', unsafe_allow_html=True)

        with c_btn_box:
            st.markdown('<div class="run-btn" style="text-align: right;">', unsafe_allow_html=True)
            if st.button("🩺 Run Prediction", key="run_prediction_main", type="primary"):
                active_query_items = list(st.session_state.selected_symptoms)
                if st.session_state.additional_notes.strip():
                    active_query_items.append(st.session_state.additional_notes.strip())
                if not active_query_items:
                    st.warning("Please select or type at least one symptom.")
                else:
                    st.session_state.prediction_result = predictor.predict(", ".join(active_query_items))
                    st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

    # --- Prediction Results Section ---
    if st.session_state.prediction_result:
        res = st.session_state.prediction_result

        # Results Title + Clear Results Button
        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)
        c_res_head, c_res_clr = st.columns([4, 1], vertical_alignment="center")
        with c_res_head:
            st.markdown('<div style="font-size: 1.15rem; font-weight: 700; color: #0F172A;">Prediction Results</div>', unsafe_allow_html=True)
        with c_res_clr:
            st.markdown('<div class="soft-btn" style="text-align: right;">', unsafe_allow_html=True)
            if st.button("Clear Results", key="clear_pred_results"):
                st.session_state.prediction_result = None
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

        if res['status'] == 'INVALID_INPUT':
            st.warning(f"⚠️ {res['uncertainty_warning']}")

        elif res['status'] == 'UNKNOWN_SYMPTOMS':
            st.error(f"❌ {res['uncertainty_warning']}")

        elif res['status'] == 'SUCCESS':
            disease_pred = res['predicted_disease']
            confidence_pct = res.get('confidence', 14.3)
            diag_explanation = res.get('diagnostic_note', "Low separation across respiratory classes — add more symptoms for higher precision.")

            # Calculate SVG circular gauge
            radius = 38
            circumference = 2 * 3.14159265 * radius
            dash_offset = circumference * (1.0 - (confidence_pct / 100.0))

            svg_donut = (
                f'<svg width="78" height="78" viewBox="0 0 100 100">'
                f'<circle cx="50" cy="50" r="{radius}" stroke="#E2E8F0" stroke-width="7" fill="none" />'
                f'<circle cx="50" cy="50" r="{radius}" stroke="#006B63" stroke-width="7" fill="none" '
                f'stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{dash_offset:.2f}" stroke-linecap="round" '
                f'transform="rotate(-90 50 50)" />'
                f'<text x="50" y="55" text-anchor="middle" font-family="\'Inter\', sans-serif" font-size="15" font-weight="700" fill="#006B63">{confidence_pct:.1f}%</text>'
                f'</svg>'
            )

            # Primary Predicted Category Box - STRICTLY WHITE BACKGROUND (#FFFFFF)
            primary_card_html = (
                f'<div style="background-color: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px; padding: 22px 28px; display: flex; align-items: center; justify-content: space-between; margin-top: 10px; margin-bottom: 16px; box-shadow: 0 1px 3px rgba(0, 0, 0, 0.02);">'
                f'<div>'
                f'<div style="font-size: 0.72rem; font-weight: 700; color: #006B63; letter-spacing: 0.8px; text-transform: uppercase; margin-bottom: 4px;">PRIMARY PREDICTED CATEGORY</div>'
                f'<div style="font-size: 2rem; font-weight: 800; color: #0F172A; margin: 0 0 4px 0; line-height: 1.15;">{disease_pred}</div>'
                f'<div style="font-size: 0.86rem; color: #64748B; margin: 0;">{diag_explanation}</div>'
                f'</div>'
                f'<div style="flex-shrink: 0; margin-left: 20px;">'
                f'{svg_donut}'
                f'</div>'
                f'</div>'
            )
            st.markdown(primary_card_html, unsafe_allow_html=True)

            # Two-Column Results Layout: Differential Candidates (Left) & Matched Tokens (Right)
            col_diffs, col_toks = st.columns([1, 1], gap="large")

            with col_diffs:
                differentials = res.get('top_differentials', [])
                diff_rows_parts = []
                for diff in differentials:
                    c_name = diff['disease']
                    c_prob = diff['probability']
                    bar_w = min(c_prob * 3.5, 100)
                    diff_rows_parts.append(
                        f'<div style="display: flex; align-items: center; justify-content: space-between; font-size: 0.9rem; font-weight: 500; color: #1E293B; margin-bottom: 4px;">'
                        f'<span>{c_name}</span>'
                        f'<span style="color: #006B63; font-weight: 600;">{c_prob}%</span>'
                        f'</div>'
                        f'<div style="width: 100%; height: 6px; background-color: #E2E8F0; border-radius: 9999px; overflow: hidden; margin-bottom: 12px;">'
                        f'<div style="height: 100%; width: {bar_w}%; background-color: #006B63; border-radius: 9999px;"></div>'
                        f'</div>'
                    )
                diff_rows_html = "".join(diff_rows_parts)

                diff_card_html = (
                    f'<div style="background-color: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px; padding: 22px 26px; height: 100%; box-shadow: 0 1px 3px rgba(0, 0, 0, 0.02);">'
                    f'<div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 14px;">'
                    f'<span style="font-size: 0.96rem; font-weight: 700; color: #0F172A;">Differential Candidates</span>'
                    f'<span style="font-size: 0.82rem; color: #64748B; font-weight: 500;">Top 3 of 36</span>'
                    f'</div>'
                    f'{diff_rows_html}'
                    f'</div>'
                )
                st.markdown(diff_card_html, unsafe_allow_html=True)

            with col_toks:
                tokens = res.get('matched_vocabulary', ['cough', 'fever'])
                if tokens:
                    tokens_chips_html = "".join([
                        f'<span style="display: inline-flex; align-items: center; gap: 6px; padding: 5px 14px; background: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 9999px; font-size: 0.84rem; font-weight: 500; color: #334155;">'
                        f'<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#64748B" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg> '
                        f'{t.lower()}</span>'
                        for t in tokens
                    ])
                else:
                    tokens_chips_html = '<span style="color: #94A3B8; font-size: 0.84rem;">No matched vocabulary tokens</span>'

                toks_card_html = (
                    f'<div style="background-color: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px; padding: 22px 26px; height: 100%; box-shadow: 0 1px 3px rgba(0, 0, 0, 0.02);">'
                    f'<div style="font-size: 0.78rem; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 14px;">'
                    f'TF-IDF MATCHED TOKENS'
                    f'</div>'
                    f'<div style="display: flex; flex-wrap: wrap; gap: 10px;">'
                    f'{tokens_chips_html}'
                    f'</div>'
                    f'</div>'
                )
                st.markdown(toks_card_html, unsafe_allow_html=True)

            # Safety Banner (Soft Peach / Amber)
            safety_banner_html = (
                f'<div style="background-color: #FFF7ED; border: 1px solid #FED7AA; border-radius: 10px; padding: 11px 16px; display: flex; align-items: center; gap: 10px; margin-top: 18px; font-size: 0.82rem; color: #9A3412; line-height: 1.4;">'
                f'<span style="font-size: 1.15rem; line-height: 1; flex-shrink: 0;">🛡️</span>'
                f'<span><b>Educational Demonstration Only:</b> MediPredict AI is not a certified medical diagnosis system. Always consult a licensed physician.</span>'
                f'</div>'
            )
            st.markdown(safety_banner_html, unsafe_allow_html=True)


# =====================================================================
# 3. OVERVIEW PAGE
# =====================================================================
elif st.session_state.nav_page == "Overview":
    st.markdown('<div style="font-size: 1.85rem; font-weight: 800; color: #0F172A;">MediPredict AI — Clinical Overview</div>', unsafe_allow_html=True)
    st.markdown('<div style="font-size: 0.9rem; color: #64748B; margin-bottom: 18px;">Machine Learning-Based Symptom Classification & Diagnostic Support System</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        with st.container(border=True):
            st.markdown('<div style="text-align: center;"><div style="color: #64748B; font-size: 0.75rem; font-weight: 700;">CLEANED DATA</div><div style="font-size: 1.8rem; font-weight: 800; color: #006B63;">238</div></div>', unsafe_allow_html=True)
    with c2:
        with st.container(border=True):
            st.markdown('<div style="text-align: center;"><div style="color: #64748B; font-size: 0.75rem; font-weight: 700;">DISEASE CLASSES</div><div style="font-size: 1.8rem; font-weight: 800; color: #006B63;">36</div></div>', unsafe_allow_html=True)
    with c3:
        with st.container(border=True):
            st.markdown('<div style="text-align: center;"><div style="color: #64748B; font-size: 0.75rem; font-weight: 700;">TEST ACCURACY</div><div style="font-size: 1.8rem; font-weight: 800; color: #006B63;">93.1%</div></div>', unsafe_allow_html=True)
    with c4:
        with st.container(border=True):
            st.markdown('<div style="text-align: center;"><div style="color: #64748B; font-size: 0.75rem; font-weight: 700;">BEST MODEL</div><div style="font-size: 1.25rem; font-weight: 800; color: #006B63; padding-top: 6px;">Linear SVM</div></div>', unsafe_allow_html=True)

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("### 🎯 System Architecture & Pipeline Workflow")
        st.write("""
        **MediPredict AI** implements an authentic text-classification machine learning pipeline:
        1. **Data Cleaning & Line Repair:** Automatically resolves wrapped rows, malformed quotes, and spelling typos across 287 records.
        2. **TF-IDF N-Gram Vectorization:** Extracts both single symptoms (unigrams) and symptom pairs (bigrams) to preserve clinical context.
        3. **Supervised Model Inference:** Benchmarks Linear SVM, Multinomial Naive Bayes, and Logistic Regression.
        4. **Differential Reasoning:** Calculates calibrated Softmax probabilities and ranks top-3 candidate diseases.
        """)

        st.markdown('<div class="run-btn">', unsafe_allow_html=True)
        if st.button("🚀 Open Symptom Predictor Dashboard", key="btn_goto_predictor", type="primary"):
            st.session_state.nav_page = "Predictor"
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)


# =====================================================================
# 4. ANALYTICS PAGE
# =====================================================================
elif st.session_state.nav_page == "Analytics":
    st.markdown('<div style="font-size: 1.85rem; font-weight: 800; color: #0F172A;">Clinical Data Analytics & Dataset Audit</div>', unsafe_allow_html=True)
    st.markdown('<div style="font-size: 0.9rem; color: #64748B; margin-bottom: 18px;">Exploratory visualizations and quality audit of the medical training data.</div>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Disease Distribution",
        "🩺 Frequent Symptoms",
        "🧹 Quality Audit",
        "🔍 Cleaned Dataset"
    ])

    with tab1:
        with st.container(border=True):
            st.markdown("#### Disease Category Distribution (Cleaned Data)")
            if os.path.exists("outputs/visualizations/disease_distribution.png"):
                st.image("outputs/visualizations/disease_distribution.png", use_container_width=True)

    with tab2:
        with st.container(border=True):
            st.markdown("#### Top 15 Clinical Symptoms Frequency")
            if os.path.exists("outputs/visualizations/most_frequent_symptoms.png"):
                st.image("outputs/visualizations/most_frequent_symptoms.png", use_container_width=True)

    with tab3:
        with st.container(border=True):
            col_q1, col_q2 = st.columns(2)
            with col_q1:
                if os.path.exists("outputs/visualizations/missing_values_audit.png"):
                    st.image("outputs/visualizations/missing_values_audit.png", caption="Missing Values in Raw CSV", use_container_width=True)
            with col_q2:
                if os.path.exists("outputs/visualizations/class_imbalance.png"):
                    st.image("outputs/visualizations/class_imbalance.png", caption="Disease Class Imbalance Tiers", use_container_width=True)

            if os.path.exists("outputs/data_quality_report.txt"):
                st.markdown("#### 📄 Data Quality Audit Text Report")
                with open("outputs/data_quality_report.txt", "r") as f:
                    st.code(f.read(), language="text")

    with tab4:
        with st.container(border=True):
            if df_clean is not None:
                st.markdown(f"#### Cleaned Clinical Dataset ({len(df_clean)} Records)")
                filter_cat = st.selectbox("Filter by Disease Category:", ["All"] + sorted(list(df_clean['Disease'].unique())))
                if filter_cat != "All":
                    display_df = df_clean[df_clean['Disease'] == filter_cat]
                else:
                    display_df = df_clean
                st.dataframe(display_df, use_container_width=True)


# =====================================================================
# 5. MODELS PAGE
# =====================================================================
elif st.session_state.nav_page == "Models":
    st.markdown('<div style="font-size: 1.85rem; font-weight: 800; color: #0F172A;">Machine Learning Model Performance</div>', unsafe_allow_html=True)
    st.markdown('<div style="font-size: 0.9rem; color: #64748B; margin-bottom: 18px;">Rigorous benchmark of Linear SVM, Multinomial Naive Bayes, and Logistic Regression.</div>', unsafe_allow_html=True)

    with st.container(border=True):
        if model_meta and 'all_model_results' in model_meta:
            res_df = pd.DataFrame(model_meta['all_model_results']).T
            st.dataframe(res_df.style.highlight_max(axis=0, color='#bbf7d0'), use_container_width=True)

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    c_m1, c_m2 = st.columns(2)
    with c_m1:
        with st.container(border=True):
            if os.path.exists("outputs/model_comparison.png"):
                st.image("outputs/model_comparison.png", caption="Algorithm Performance Comparison", use_container_width=True)
    with c_m2:
        with st.container(border=True):
            if os.path.exists("outputs/confusion_matrix.png"):
                st.image("outputs/confusion_matrix.png", caption="Confusion Matrix (Selected Model)", use_container_width=True)

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("""
        <h4 style="color: #006B63; margin-top: 0;">Why Linear Support Vector Machine Was Selected:</h4>
        <ul style="color: #334155; line-height: 1.6;">
            <li><b>High-Dimensional Sparsity Handling:</b> TF-IDF symptom spaces are high-dimensional and sparse. Linear SVM finds the optimal maximum-margin hyperplane.</li>
            <li><b>Superior Macro F1-Score (0.8411 vs 0.6630):</b> Naive Bayes assumes independent symptom probabilities, which fails when symptoms co-occur naturally (e.g. fever with chills).</li>
            <li><b>Effective Regularization:</b> L2 penalty prevents over-fitting on small sample sizes.</li>
        </ul>
        """, unsafe_allow_html=True)


# =====================================================================
# 6. ABOUT PAGE
# =====================================================================
elif st.session_state.nav_page == "About":
    st.markdown('<div style="font-size: 1.85rem; font-weight: 800; color: #0F172A;">About MediPredict AI</div>', unsafe_allow_html=True)
    st.markdown('<div style="font-size: 0.9rem; color: #64748B; margin-bottom: 18px;">Project documentation and internship mentor defense guide.</div>', unsafe_allow_html=True)

    col_a1, col_a2 = st.columns(2)
    with col_a1:
        with st.container(border=True):
            st.markdown("#### 🎯 Project Objectives")
            st.write("""
            - Develop a supervised text-classification pipeline mapping symptoms to disease categories.
            - Implement robust automated data cleaning and PII removal.
            - Provide differential diagnosis reasoning and uncertainty detection.
            - Prevent hazardous clinical predictions on unrecognized vocabulary.
            """)
            st.markdown("#### 🛠️ Technologies Used")
            st.write("- **Python 3.14:** Core language")
            st.write("- **Scikit-learn:** TF-IDF Vectorizer & ML Classifiers")
            st.write("- **Streamlit:** Modern responsive frontend")
            st.write("- **Pandas & NumPy:** Data preprocessing")
            st.write("- **Matplotlib & Seaborn:** High-resolution visualizations")

    with col_a2:
        with st.container(border=True):
            st.markdown("#### 🎓 Mentor Defense Q&A")
            st.markdown("**Q: Why not use Deep Learning?**")
            st.caption("A: On small datasets under 500 records, deep learning severely overfits. Linear SVM with TF-IDF provides convex global convergence and high interpretability.")
            st.markdown("**Q: Why Macro F1 instead of Accuracy?**")
            st.caption("A: Due to class imbalance (Gastroenteritis has 20 records; 6 classes have 1 record), Macro F1 treats all classes with equal weighting.")
            st.markdown("**Q: What are the clinical limitations?**")
            st.caption("A: Clinical symptoms alone cannot provide a definitive diagnosis. Real medical practice requires blood panels, vital signs, and physical exams.")


# =====================================================================
# 7. GLOBAL FOOTER (Matches Reference Design)
# =====================================================================
st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)
st.markdown("""
<div style="border-top: 1px solid #E2E8F0; padding-top: 14px; padding-bottom: 20px; display: flex; align-items: center; justify-content: space-between; font-size: 0.82rem; color: #64748B;">
    <div>MediPredict AI · Educational ML Project</div>
    <div>238 Cleaned Records · 36 Disease Categories</div>
</div>
""", unsafe_allow_html=True)
