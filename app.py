"""
MediPredict AI - Web Application
---------------------------------
Clinical Symptom Classification & Disease Prediction System.
Responsive five-page dashboard using the existing Streamlit inference engine.
"""

import os
import json
from html import escape
import pandas as pd
import numpy as np
import streamlit as st

# Import backend inference engine
from src.prediction import DiseasePredictor

# Page configuration - Permanent expanded sidebar
st.set_page_config(
    page_title="MediPredict - Symptom Predictor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Shared responsive healthcare dashboard styling
st.markdown("""
<style>
    /* Google Fonts Import for Clean Inter Typography */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    /* Global App Background & Font */
    html, body, .stApp {
        background-color: #0B1220 !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
        color: #F1F5F9 !important;
    }
    
    /* Hide Default Streamlit Chrome Header/Footer */
    #MainMenu {visibility: hidden;}
    header[data-testid="stHeader"] {display: none !important;}
    footer[data-testid="stFooter"] {display: none !important;}
    
    /* Fixed desktop sidebar */
    section[data-testid="stSidebar"] {
        width: 184px !important;
        min-width: 184px !important;
        max-width: 184px !important;
        background-color: #111D31 !important;
        border-right: 1px solid #263B59 !important;
        position: fixed !important;
        top: 0 !important;
        left: 0 !important;
        bottom: 0 !important;
        height: 100vh !important;
        z-index: 100 !important;
        overflow: hidden !important;
        box-sizing: border-box !important;
    }
    
    section[data-testid="stSidebar"] > div:first-child {
        background-color: #111D31 !important;
        height: 100vh !important;
        max-height: 100vh !important;
        padding: 0 !important;
        margin: 0 !important;
        overflow-y: hidden !important;
    }

    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
        display: block !important;
        position: fixed !important;
        top: 0 !important;
        left: 0 !important;
        height: 100vh !important;
        min-height: 100vh !important;
        padding-top: 14px !important;
        padding-left: 14px !important;
        padding-right: 14px !important;
        padding-bottom: 20px !important;
        width: 184px !important;
        min-width: 184px !important;
        max-width: 184px !important;
        box-sizing: border-box !important;
        overflow: hidden !important;
    }

    section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: 0 !important;
    }

    section[data-testid="stSidebar"] [data-testid="element-container"] {
        margin: 0 !important;
        padding: 0 !important;
    }
    
    /* Permanently Fix Sidebar (Hide Collapse Control Button) */
    [data-testid="stSidebarCollapseButton"],
    [data-testid="collapsedControl"] {
        display: none !important;
    }

    /* Keep model status anchored to the viewport bottom. */
    .sidebar-active-model-card {
        position: fixed !important;
        top: auto !important;
        bottom: 18px !important;
        left: 14px !important;
        width: 156px !important;
        min-width: 156px !important;
        max-width: 156px !important;
        height: 76px !important;
        min-height: 76px !important;
        max-height: 76px !important;
        background-color: #17243A !important;
        border: 1px solid #263B59 !important;
        border-radius: 9px !important;
        padding: 8px 9px !important;
        box-sizing: border-box !important;
        z-index: 105 !important;
    }

    /* Main content starts immediately after the sidebar. */
    .stMain,
    [data-testid="stSidebar"] ~ .stMain {
        margin-left: 184px !important;
        width: calc(100% - 184px) !important;
        min-height: 100vh !important;
        position: relative !important;
        display: block !important;
        background-color: #0B1220 !important;
        overflow-x: hidden !important;
    }

    /* Center the content within the space remaining beside the sidebar. */
    .block-container {
        width: min(902px, calc(100% - 32px)) !important;
        max-width: 902px !important;
        min-width: 0 !important;
        margin: 0 auto !important;
        padding-top: 14px !important;
        padding-bottom: 2rem !important;
        padding-left: 0 !important;
        padding-right: 0 !important;
        display: block !important;
        box-sizing: border-box !important;
    }

    .block-container > [data-testid="stVerticalBlock"] {
        gap: 10px !important;
    }

    .block-container > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:first-child {
        display: none !important;
    }

    /* Bordered cards respect their parent column width. */
    .block-container [data-testid="stVerticalBlock"][class*="st-key-card-"] {
        width: 100% !important;
        max-width: 100% !important;
        min-width: 0 !important;
        box-sizing: border-box !important;
        background-color: #111D31 !important;
        border: 1px solid #263B59 !important;
        border-radius: 12px !important;
        padding: 14px 18px !important;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.25) !important;
        gap: 10px !important;
        box-sizing: border-box !important;
    }

    .st-key-card-clinical-symptoms {
        gap: 8px !important;
    }

    .st-key-card-clinical-symptoms input {
        height: 34px !important;
        min-height: 34px !important;
        padding: 3px 10px !important;
    }

    /* Sidebar navigation buttons */
    section[data-testid="stSidebar"] div[data-testid="stButton"] {
        margin-bottom: 6px !important;
        width: 156px !important;
        min-width: 156px !important;
        max-width: 156px !important;
        box-sizing: border-box !important;
    }

    /* Common sidebar button style */
    section[data-testid="stSidebar"] button {
        height: 36px !important;
        min-height: 36px !important;
        max-height: 36px !important;
        padding: 0 6px !important;
        width: 156px !important;
        min-width: 156px !important;
        max-width: 156px !important;
        border-radius: 7px !important;
        border: none !important;
        box-shadow: none !important;
        text-align: left !important;
        justify-content: flex-start !important;
        display: flex !important;
        align-items: center !important;
        gap: 5px !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        font-size: 0.69rem !important;
        font-weight: 500 !important;
        letter-spacing: -0.2px !important;
        box-sizing: border-box !important;
        transition: all 0.12s ease !important;
    }

    /* Inactive Sidebar Nav Button */
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {
        background-color: transparent !important;
        background: transparent !important;
        color: #94A3B8 !important;
    }
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] p {
        color: #94A3B8 !important;
        font-weight: 500 !important;
        font-size: 0.69rem !important;
        letter-spacing: -0.2px !important;
        margin: 0 !important;
        white-space: nowrap !important;
        overflow: hidden !important;
    }
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] [data-testid="stIconMaterial"] {
        color: #94A3B8 !important;
        font-size: 0.88rem !important;
    }
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {
        background-color: #17243A !important;
        background: #17243A !important;
        color: #F1F5F9 !important;
        border: none !important;
    }
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover p,
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover [data-testid="stIconMaterial"] {
        color: #F1F5F9 !important;
    }

    /* Active sidebar navigation button */
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
        background-color: #91C9FF !important;
        background: #91C9FF !important;
        border: none !important;
        color: #0B1220 !important;
        text-align: left !important;
        justify-content: flex-start !important;
        display: flex !important;
        align-items: center !important;
        gap: 5px !important;
        border-radius: 7px !important;
        padding: 0 6px !important;
        font-size: 0.69rem !important;
        font-weight: 700 !important;
        letter-spacing: -0.2px !important;
        box-shadow: none !important;
        height: 36px !important;
        min-height: 36px !important;
        max-height: 36px !important;
        width: 156px !important;
        min-width: 156px !important;
        max-width: 156px !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        box-sizing: border-box !important;
    }
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] p {
        color: #0B1220 !important;
        font-weight: 700 !important;
        font-size: 0.69rem !important;
        letter-spacing: -0.2px !important;
        margin: 0 !important;
        white-space: nowrap !important;
        overflow: hidden !important;
    }
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] [data-testid="stIconMaterial"] {
        color: #0B1220 !important;
        font-size: 0.88rem !important;
    }
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]:hover {
        background-color: #A8D5FF !important;
        background: #A8D5FF !important;
        border: none !important;
        color: #0B1220 !important;
    }
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]:hover p,
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]:hover [data-testid="stIconMaterial"] {
        color: #0B1220 !important;
    }
    /* Universal Button & Pill Styles */
    button,
    .block-container [data-testid="stBaseButton-secondary"],
    .block-container [data-testid="stBaseButton-primary"],
    [data-testid="stBaseButton-pills"] {
        color: #CBD5E1 !important;
        background-color: #17243A !important;
        border: 1px solid #263B59 !important;
    }

    /* Pill Container Settings & Unselected Pills */
    [data-testid="stPills"],
    .st-emotion-cache-1sr8au8 {
        display: flex !important;
        flex-wrap: wrap !important;
        gap: 7px !important;
        align-items: center !important;
        overflow: visible !important;
    }

    [data-testid="stPills"] button,
    button[kind="pills"] {
        background-color: #17243A !important;
        background: #17243A !important;
        border: 1px solid #263B59 !important;
        color: #CBD5E1 !important;
        border-radius: 9999px !important;
        padding: 4px 13px !important;
        font-size: 0.82rem !important;
        font-weight: 500 !important;
        box-shadow: none !important;
        white-space: nowrap !important;
        overflow: visible !important;
        text-overflow: clip !important;
        flex-shrink: 0 !important;
        transition: all 0.12s ease !important;
    }
    .st-key-category_tabs_pills button {
        min-height: 26px !important;
        height: 26px !important;
        padding: 2px 9px !important;
        border-radius: 6px !important;
        font-size: 0.74rem !important;
    }
    [class*="st-key-symptom_chips_multi"] button {
        min-height: 26px !important;
        height: 26px !important;
        padding: 2px 10px !important;
        font-size: 0.76rem !important;
    }
    [data-testid="stPills"] button p,
    button[kind="pills"] p {
        white-space: nowrap !important;
        overflow: visible !important;
        font-size: 0.82rem !important;
        color: #CBD5E1 !important;
    }
    [data-testid="stPills"] button:hover,
    button[kind="pills"]:hover {
        background-color: #1E2D4A !important;
        background: #1E2D4A !important;
        border-color: #3B82F6 !important;
        color: #F1F5F9 !important;
    }

    /* Selected Pill Buttons (Light blue #91C9FF background with dark text #0B1220) */
    button[aria-pressed="true"],
    button[aria-selected="true"],
    button[aria-checked="true"],
    [data-testid="stPills"] button[aria-pressed="true"],
    [data-testid="stPills"] button[aria-selected="true"],
    [data-testid="stPills"] button[aria-checked="true"] {
        background-color: #91C9FF !important;
        background: #91C9FF !important;
        border-color: #91C9FF !important;
        color: #0B1220 !important;
        font-weight: 600 !important;
    }
    button[aria-pressed="true"] p,
    button[aria-selected="true"] p,
    button[aria-checked="true"] p,
    [data-testid="stPills"] button[aria-pressed="true"] p,
    [data-testid="stPills"] button[aria-selected="true"] p,
    [data-testid="stPills"] button[aria-checked="true"] p {
        color: #0B1220 !important;
        font-weight: 700 !important;
    }
    button[aria-pressed="true"] svg,
    button[aria-pressed="true"] svg path,
    [data-testid="stPills"] button[aria-pressed="true"] svg,
    [data-testid="stPills"] button[aria-pressed="true"] svg path {
        fill: #0B1220 !important;
        stroke: #0B1220 !important;
    }
    button[aria-pressed="true"]:hover,
    button[aria-selected="true"]:hover,
    button[aria-checked="true"]:hover {
        background-color: #A8D5FF !important;
        background: #A8D5FF !important;
        color: #0B1220 !important;
    }

    /* Primary action button */
    .block-container button[data-testid="stBaseButton-primary"] {
        background-color: #91C9FF !important;
        background: #91C9FF !important;
        border: 1px solid #91C9FF !important;
        color: #0B1220 !important;
        border-radius: 8px !important;
        padding: 6px 16px !important;
        font-size: 0.88rem !important;
        font-weight: 700 !important;
        box-shadow: 0 1px 4px rgba(145, 201, 255, 0.25) !important;
        white-space: nowrap !important;
        overflow: visible !important;
        transition: all 0.15s ease !important;
    }
    .block-container button[data-testid="stBaseButton-primary"] p {
        color: #0B1220 !important;
        font-weight: 700 !important;
        white-space: nowrap !important;
    }
    [class*="st-key-run_prediction_main"] {
        display: flex !important;
        width: 100% !important;
        justify-content: flex-end !important;
    }
    .block-container button[data-testid="stBaseButton-primary"] [data-testid="stIconMaterial"] {
        color: #0B1220 !important;
    }
    .block-container button[data-testid="stBaseButton-primary"]:hover {
        background-color: #A8D5FF !important;
        background: #A8D5FF !important;
        border-color: #A8D5FF !important;
        color: #0B1220 !important;
        box-shadow: 0 2px 8px rgba(145, 201, 255, 0.35) !important;
    }

    /* Secondary actions and quick-case buttons */
    [class*="st-key-reset_clinical_symptoms"] button,
    [class*="st-key-clear_pred_results"] button,
    [class*="st-key-try_case_"] button {
        background-color: #17243A !important;
        background: #17243A !important;
        border: 1px solid #263B59 !important;
        color: #CBD5E1 !important;
        border-radius: 9999px !important;
        padding: 3px 13px !important;
        font-size: 0.80rem !important;
        font-weight: 500 !important;
        height: 28px !important;
        min-height: 28px !important;
        white-space: nowrap !important;
        overflow: visible !important;
        text-overflow: clip !important;
    }
    [class*="st-key-reset_clinical_symptoms"] button p,
    [class*="st-key-clear_pred_results"] button p,
    [class*="st-key-try_case_"] button p {
        white-space: nowrap !important;
        overflow: visible !important;
        font-size: 0.80rem !important;
        color: #CBD5E1 !important;
    }
    [class*="st-key-reset_clinical_symptoms"] button:hover,
    [class*="st-key-clear_pred_results"] button:hover,
    [class*="st-key-try_case_"] button:hover {
        background-color: #1E2D4A !important;
        background: #1E2D4A !important;
        border-color: #3B82F6 !important;
        color: #F1F5F9 !important;
    }

    /* Query Flex Row Container & Chips */
    [data-testid="stHorizontalBlock"]:has([class*="st-key-del_sym_chip_"]):not(:has([class*="st-key-run_prediction_main"])) {
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: wrap !important;
        justify-content: flex-start !important;
        align-items: center !important;
        gap: 8px !important;
        width: 100% !important;
    }

    [data-testid="stHorizontalBlock"]:has([class*="st-key-del_sym_chip_"]):not(:has([class*="st-key-run_prediction_main"])) > [data-testid="stColumn"] {
        flex: 0 0 auto !important;
        width: auto !important;
        min-width: 0 !important;
        padding: 0 !important;
        margin: 0 !important;
    }

    /* Query Symptom Chip with Remove (×) Button */
    [class*="st-key-del_sym_chip_"] {
        width: auto !important;
        display: inline-flex !important;
    }
    [class*="st-key-del_sym_chip_"] button {
        background-color: #17243A !important;
        background: #17243A !important;
        border: 1px solid #263B59 !important;
        color: #CBD5E1 !important;
        border-radius: 9999px !important;
        padding: 2px 10px !important;
        font-size: 0.80rem !important;
        font-weight: 500 !important;
        height: 27px !important;
        min-height: 27px !important;
        white-space: nowrap !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        gap: 5px !important;
        width: auto !important;
        box-shadow: none !important;
        transition: all 0.15s ease !important;
    }
    [class*="st-key-del_sym_chip_"] button p {
        font-size: 0.80rem !important;
        margin: 0 !important;
        color: #CBD5E1 !important;
        white-space: nowrap !important;
        display: inline-flex !important;
        align-items: center !important;
        gap: 4px !important;
    }
    [class*="st-key-del_sym_chip_"] button:hover {
        background-color: #2D1B22 !important;
        background: #2D1B22 !important;
        border-color: #EF4444 !important;
        color: #F87171 !important;
    }
    [class*="st-key-del_sym_chip_"] button:hover p {
        color: #F87171 !important;
    }

    /* Additional Notes Text Input */
    div[data-testid="stTextInput"] input {
        border-radius: 8px !important;
        border: 1px solid #263B59 !important;
        background-color: #17243A !important;
        font-size: 0.85rem !important;
        padding: 5px 10px !important;
        color: #F1F5F9 !important;
    }
    div[data-testid="stTextInput"] input:focus {
        border-color: #91C9FF !important;
        box-shadow: 0 0 0 1px #91C9FF !important;
        background-color: #17243A !important;
    }
    div[data-testid="stTextInput"] input::placeholder {
        color: #64748B !important;
    }

    /* Streamlit Tabs */
    div[data-testid="stTabs"] button[role="tab"] {
        background-color: transparent !important;
        color: #94A3B8 !important;
        border: none !important;
        font-weight: 500 !important;
        font-size: 0.84rem !important;
    }
    div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: #91C9FF !important;
        border-bottom: 2px solid #91C9FF !important;
        font-weight: 600 !important;
    }

    /* Dataframe styling */
    div[data-testid="stDataFrame"] {
        background-color: #111D31 !important;
    }

    @media (max-width: 680px) {
        [data-testid="stAppViewContainer"] {
            display: block !important;
            height: auto !important;
            min-height: 100vh !important;
        }

        section[data-testid="stSidebar"] {
            position: relative !important;
            transform: none !important;
            translate: 0 !important;
            align-self: stretch !important;
            width: 100% !important;
            min-width: 0 !important;
            max-width: none !important;
            height: auto !important;
            min-height: 0 !important;
            border-right: 0 !important;
            border-bottom: 1px solid #263B59 !important;
            overflow: visible !important;
        }

        section[data-testid="stSidebar"] > div:first-child {
            height: auto !important;
            max-height: none !important;
            overflow: visible !important;
        }

        section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
            position: relative !important;
            top: auto !important;
            left: auto !important;
            width: 100% !important;
            min-width: 0 !important;
            max-width: none !important;
            height: auto !important;
            min-height: 0 !important;
            padding: 14px !important;
            overflow: visible !important;
        }

        section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
            display: flex !important;
            flex-direction: row !important;
            flex-wrap: wrap !important;
            align-items: center !important;
            gap: 6px !important;
        }

        section[data-testid="stSidebar"] [data-testid="element-container"] {
            flex: 0 0 auto !important;
        }

        section[data-testid="stSidebar"] div[data-testid="stButton"],
        section[data-testid="stSidebar"] button {
            width: auto !important;
            min-width: 0 !important;
            max-width: 100% !important;
        }

        .sidebar-active-model-card {
            position: static !important;
            width: auto !important;
            min-width: 156px !important;
            max-width: 100% !important;
            margin-top: 6px !important;
        }

        .stMain,
        [data-testid="stSidebar"] ~ .stMain {
            margin-left: 0 !important;
            width: 100% !important;
        }

        .block-container {
            width: calc(100% - 32px) !important;
            max-width: 902px !important;
            padding-top: 14px !important;
        }

        [data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important;
        }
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

# Categorized clinical symptom lists matching reference design
SYMPTOM_CATEGORIES = {
    "All": [
        "Fever", "Cough", "Shortness of breath", "Sore throat", "Fatigue", "Chills",
        "Headache", "Joint Pain", "Chest pain"
    ],
    "Respiratory": [
        "Fever", "Cough", "Shortness of breath", "Sore throat", "Chills", "Chest pain"
    ],
    "General": [
        "Fatigue", "Chills", "Headache", "Fever", "Weakness", "Dizziness", "Blurred Vision"
    ],
    "Pain": [
        "Joint Pain", "Chest pain", "Headache", "Muscle Pain", "Abdominal Pain"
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

if "additional_notes_input" not in st.session_state:
    st.session_state.additional_notes_input = st.session_state.additional_notes

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = predictor.predict("Fever, Cough")


# =====================================================================
# 1. FIXED LEFT SIDEBAR
# =====================================================================
with st.sidebar:
    # MediPredict Branding at top of sidebar
    # MediPredict Branding at top of sidebar (x=23px, y=88px)
    st.markdown("""
    <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 20px; padding-left: 2px;">
        <div style="width: 26px; height: 26px; background-color: #91C9FF; border-radius: 6px; display: flex; align-items: center; justify-content: center; flex-shrink: 0;">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#0B1220" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                <rect x="2" y="7" width="20" height="14" rx="2" ry="2"></rect>
                <path d="M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"></path>
                <line x1="12" y1="11" x2="12" y2="17"></line>
                <line x1="9" y1="14" x2="15" y2="14"></line>
            </svg>
        </div>
        <div>
            <div style="font-size: 0.88rem; font-weight: 800; color: #F1F5F9; line-height: 1.1; letter-spacing: -0.3px;">MediPredict</div>
            <div style="font-size: 0.64rem; color: #94A3B8; font-weight: 500; margin-top: 1px;">Clinical ML</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar navigation items with compact Material icons.
    NAV_ITEMS = [
        ("Overview", "Overview", ":material/home:"),
        ("Symptom Predictor", "Predictor", ":material/biotech:"),
        ("Data Analytics", "Analytics", ":material/table_chart:"),
        ("Model Performance", "Models", ":material/trending_up:"),
        ("About Project", "About", ":material/info:")
    ]

    for label, page_key, icon_name in NAV_ITEMS:
        is_active = (st.session_state.nav_page == page_key)
        btn_type = "primary" if is_active else "secondary"
        if st.button(label, key=f"sidebar_nav_{page_key}", type=btn_type, icon=icon_name, use_container_width=True):
            st.session_state.nav_page = page_key
            st.rerun()

    # Active model card is positioned at the bottom of the desktop sidebar.
    acc_val = f"{model_meta.get('metrics', {}).get('Accuracy', 0.931) * 100:.1f}%" if model_meta else "93.1%"
    model_title = model_meta.get('best_model', 'Linear SVM') if model_meta else 'Linear SVM'
    num_classes = len(predictor.classes_)

    st.markdown(f"""
    <div class="sidebar-active-model-card">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 2px;">
            <span style="font-size: 0.68rem; color: #94A3B8; font-weight: 500;">Active Model</span>
            <span style="width: 6px; height: 6px; border-radius: 50%; background-color: #91C9FF; display: inline-block;"></span>
        </div>
        <div style="font-size: 0.86rem; font-weight: 700; color: #F1F5F9; line-height: 1.15; white-space: nowrap;">{model_title}</div>
        <div style="font-size: 0.66rem; color: #91C9FF; font-weight: 500; margin-top: 3px; white-space: nowrap; letter-spacing: -0.2px; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;">{acc_val} · {num_classes} Classes</div>
    </div>
    """, unsafe_allow_html=True)


# =====================================================================
# 2. TOP HEADER (Breadcrumbs & Status Indicator)
# =====================================================================
PAGE_BREADCRUMBS = {
    "Overview": "Clinical Overview",
    "Predictor": "Symptom Predictor",
    "Analytics": "Data Analytics",
    "Models": "Model Performance",
    "About": "About Project"
}
current_subpage = PAGE_BREADCRUMBS.get(st.session_state.nav_page, "Symptom Predictor")

st.markdown(f"""
<div style="width: 100%; max-width: 902px; display: flex; align-items: center; justify-content: space-between; padding-bottom: 12px; margin-bottom: 18px; border-bottom: 1px solid #1E2D4A; box-sizing: border-box;">
    <div style="font-size: 0.84rem; font-weight: 500; color: #94A3B8; display: flex; align-items: center; gap: 7px;">
        <span style="color: #64748B;">MediPredict</span>
        <span style="color: #475569;">/</span>
        <span style="color: #CBD5E1; font-weight: 600;">{current_subpage}</span>
    </div>
    <div style="display: inline-flex; align-items: center; gap: 6px; padding: 4px 12px; background: #17243A; border: 1px solid #263B59; border-radius: 9999px; font-size: 0.78rem; font-weight: 500; color: #CBD5E1;">
        <span style="width: 6px; height: 6px; border-radius: 50%; background-color: #91C9FF; display: inline-block;"></span>
        <span>TF-IDF + Linear SVM</span>
    </div>
</div>
""", unsafe_allow_html=True)


# =====================================================================
# 3. PAGE CONTENT: PREDICTOR
# =====================================================================
if st.session_state.nav_page == "Predictor":

    # --- Hero Header: Title & Try-Case Action Bar ---
    col_hero_left, col_hero_right = st.columns([3.3, 2.5], vertical_alignment="center")

    with col_hero_left:
        st.markdown("""
        <div>
            <div style="font-size: 1.80rem; font-weight: 800; color: #F1F5F9; margin: 0; letter-spacing: -0.4px; line-height: 1.2;">Symptom Predictor</div>
            <div style="font-size: 0.86rem; color: #94A3B8; margin-top: 3px; margin-bottom: 14px;">Select symptoms below and run prediction to view differential results.</div>
        </div>
        """, unsafe_allow_html=True)

    with col_hero_right:
        c_try_txt, c_t1, c_t2, c_t3 = st.columns([0.8, 1.6, 1.1, 1.1], vertical_alignment="center")
        with c_try_txt:
            st.markdown("<div style='text-align: right; color: #94A3B8; font-size: 0.80rem; font-weight: 500; padding-right: 2px;'>Try case:</div>", unsafe_allow_html=True)
        with c_t1:
            if st.button("Respiratory", key="try_case_resp"):
                st.session_state.selected_symptoms = ["Fever", "Cough"]
                st.session_state.symptoms_version = st.session_state.get('symptoms_version', 0) + 1
                st.session_state.active_category = "All"
                st.session_state.category_tabs_pills = "All"
                st.session_state.additional_notes = ""
                st.session_state.additional_notes_input = ""
                st.session_state.prediction_result = predictor.predict("Fever, Cough")
                st.rerun()
        with c_t2:
            if st.button("Joint", key="try_case_joint"):
                st.session_state.selected_symptoms = ["Joint Pain", "Fatigue"]
                st.session_state.symptoms_version = st.session_state.get('symptoms_version', 0) + 1
                st.session_state.active_category = "All"
                st.session_state.category_tabs_pills = "All"
                st.session_state.additional_notes = ""
                st.session_state.additional_notes_input = ""
                st.session_state.prediction_result = predictor.predict("Joint Pain, Fatigue")
                st.rerun()
        with c_t3:
            if st.button("Neuro", key="try_case_neuro"):
                st.session_state.selected_symptoms = ["Headache", "Blurred Vision"]
                st.session_state.symptoms_version = st.session_state.get('symptoms_version', 0) + 1
                st.session_state.active_category = "General"
                st.session_state.category_tabs_pills = "General"
                st.session_state.additional_notes = ""
                st.session_state.additional_notes_input = ""
                st.session_state.prediction_result = predictor.predict("Headache, Blurred Vision")
                st.rerun()

    # --- Clinical Symptoms Input Card ---
    with st.container(border=True, key="card-clinical-symptoms"):
        # Card Header: Title + Reset Button
        c_head_title, c_head_reset = st.columns([5, 1], vertical_alignment="center")
        with c_head_title:
            st.markdown('<div style="font-size: 1.10rem; font-weight: 700; color: #F1F5F9;">Clinical Symptoms</div>', unsafe_allow_html=True)
        with c_head_reset:
            if st.button("Reset", key="reset_clinical_symptoms"):
                st.session_state.selected_symptoms = []
                st.session_state.symptoms_version = st.session_state.get('symptoms_version', 0) + 1
                st.session_state.additional_notes = ""
                st.session_state.additional_notes_input = ""
                st.session_state.prediction_result = None
                st.rerun()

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
        st.markdown('<div style="font-size: 0.82rem; font-weight: 500; color: #A8B8CC; margin-top: 10px; margin-bottom: 4px;">Additional Notes</div>', unsafe_allow_html=True)
        typed_notes = st.text_input(
            "Additional Notes Input",
            value=st.session_state.additional_notes,
            placeholder="e.g., dizziness, nausea, dry cough",
            key="additional_notes_input",
            label_visibility="collapsed"
        )
        if typed_notes != st.session_state.additional_notes:
            st.session_state.additional_notes = typed_notes

        # Bottom Row: Query with Individual Removable (×) Chips & Run Prediction Button
        c_q_box, c_btn_box = st.columns([4.4, 1.6], vertical_alignment="center")

        with c_q_box:
            if not st.session_state.selected_symptoms:
                st.markdown("""
                <div style="display: flex; align-items: center; gap: 8px;">
                    <span style="font-size: 0.85rem; color: #94A3B8; font-weight: 500;">Query:</span>
                    <span style="color: #64748B; font-style: italic; font-size: 0.83rem;">No symptoms selected.</span>
                </div>
                """, unsafe_allow_html=True)
            else:
                col_widths = [1] * (len(st.session_state.selected_symptoms) + 1)
                q_cols = st.columns(col_widths, vertical_alignment="center")
                with q_cols[0]:
                    st.markdown('<span style="font-size: 0.85rem; color: #94A3B8; font-weight: 600; white-space: nowrap; margin-right: 4px;">Query:</span>', unsafe_allow_html=True)
                for idx, sym in enumerate(st.session_state.selected_symptoms):
                    with q_cols[idx + 1]:
                        if st.button(f"{sym} ×", key=f"del_sym_chip_{sym}_{idx}_{st.session_state.get('symptoms_version', 0)}"):
                            st.session_state.selected_symptoms.remove(sym)
                            st.session_state.symptoms_version = st.session_state.get('symptoms_version', 0) + 1
                            st.rerun()

        with c_btn_box:
            if st.button("Run Prediction", key="run_prediction_main", type="primary", icon=":material/biotech:"):
                active_query_items = list(st.session_state.selected_symptoms)
                if st.session_state.additional_notes.strip():
                    active_query_items.append(st.session_state.additional_notes.strip())
                if not active_query_items:
                    st.warning("Please select or type at least one symptom.")
                else:
                    st.session_state.prediction_result = predictor.predict(", ".join(active_query_items))
                    st.rerun()

    # --- Prediction Results Section ---
    if st.session_state.prediction_result:
        res = st.session_state.prediction_result

        # Results Title + Clear Results Button
        c_res_head, c_res_clr = st.columns([4, 1], vertical_alignment="center")
        with c_res_head:
            st.markdown('<div style="font-size: 1.10rem; font-weight: 700; color: #F1F5F9;">Prediction Results</div>', unsafe_allow_html=True)
        with c_res_clr:
            if st.button("Clear Results", key="clear_pred_results"):
                st.session_state.prediction_result = None
                st.rerun()

        if res['status'] == 'INVALID_INPUT':
            st.warning(f"⚠️ {res['uncertainty_warning']}")

        elif res['status'] == 'UNKNOWN_SYMPTOMS':
            st.error(f"❌ {res['uncertainty_warning']}")

        elif res['status'] == 'SUCCESS':
            if res.get('uncertainty_warning'):
                st.warning(res['uncertainty_warning'])

            disease_pred = escape(str(res['predicted_disease']))
            diag_explanation = escape(str(res.get('diagnostic_note') or ""))
            confidence_pct = res.get('confidence')

            # Calculate SVG circular gauge
            radius = 35
            circumference = 2 * 3.14159265 * radius
            if confidence_pct is not None:
                confidence_pct = float(confidence_pct)
                confidence_label = f"{confidence_pct:.1f}%"
                dash_offset = circumference * (1.0 - (confidence_pct / 100.0))
                confidence_indicator = (
                    f'<svg width="72" height="72" viewBox="0 0 100 100">'
                    f'<circle cx="50" cy="50" r="{radius}" stroke="#17243A" stroke-width="7" fill="none" />'
                    f'<circle cx="50" cy="50" r="{radius}" stroke="#91C9FF" stroke-width="7" fill="none" '
                    f'stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{dash_offset:.2f}" stroke-linecap="round" '
                    f'transform="rotate(-90 50 50)" />'
                    f'<text x="50" y="55" text-anchor="middle" font-family="\'Inter\', sans-serif" font-size="15" font-weight="700" fill="#91C9FF">{confidence_label}</text>'
                    f'</svg>'
                )
            else:
                confidence_label = "N/A"
                confidence_indicator = (
                    '<div style="width: 72px; height: 72px; display: grid; place-items: center; '
                    'border: 7px solid #17243A; border-radius: 50%; color: #94A3B8; font-size: 0.8rem;">N/A</div>'
                )

            # Primary Predicted Category Box - DARK NAVY (#111D31) WITH BLUE BORDER (#263B59)
            primary_card_html = (
                f'<div style="background-color: #111D31; border: 1px solid #263B59; border-radius: 12px; padding: 14px 18px; display: flex; align-items: center; justify-content: space-between; margin-top: 4px; margin-bottom: 8px; box-shadow: 0 1px 3px rgba(0, 0, 0, 0.25);">'
                f'<div>'
                f'<div style="font-size: 0.70rem; font-weight: 700; color: #91C9FF; letter-spacing: 0.8px; text-transform: uppercase; margin-bottom: 4px;">PRIMARY PREDICTED CATEGORY</div>'
                f'<div style="font-size: 1.80rem; font-weight: 800; color: #F1F5F9; margin: 0 0 4px 0; line-height: 1.15;">{disease_pred}</div>'
                f'<div style="font-size: 0.84rem; color: #94A3B8; margin: 0;">{diag_explanation}</div>'
                f'</div>'
                f'<div style="flex-shrink: 0; margin-left: 18px;">'
                f'{confidence_indicator}'
                f'</div>'
                f'</div>'
            )
            st.markdown(primary_card_html, unsafe_allow_html=True)

            # Two-Column Results Layout: Differential Candidates (Left) & Matched Tokens (Right)
            col_diffs, col_toks = st.columns([1, 1], gap="medium")

            with col_diffs:
                differentials = res.get('top_differentials', [])
                diff_rows_parts = []
                for diff in differentials:
                    c_name = escape(str(diff['disease']))
                    c_prob = float(diff['probability'])
                    bar_w = min(max(c_prob, 0.0), 100.0)
                    diff_rows_parts.append(
                        f'<div style="display: flex; align-items: center; justify-content: space-between; font-size: 0.86rem; font-weight: 500; color: #CBD5E1; margin-bottom: 3px;">'
                        f'<span>{c_name}</span>'
                        f'<span style="color: #91C9FF; font-weight: 600;">{c_prob:.1f}%</span>'
                        f'</div>'
                        f'<div style="width: 100%; height: 5px; background-color: #17243A; border-radius: 9999px; overflow: hidden; margin-bottom: 8px;">'
                        f'<div style="height: 100%; width: {bar_w}%; background-color: #91C9FF; border-radius: 9999px;"></div>'
                        f'</div>'
                    )
                diff_rows_html = "".join(diff_rows_parts)
                total_classes = len(predictor.classes_)

                diff_card_html = (
                    f'<div style="background-color: #111D31; border: 1px solid #263B59; border-radius: 12px; padding: 14px 16px; height: 100%; box-shadow: 0 1px 3px rgba(0, 0, 0, 0.25);">'
                    f'<div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 12px;">'
                    f'<span style="font-size: 0.92rem; font-weight: 700; color: #F1F5F9;">Differential Candidates</span>'
                    f'<span style="font-size: 0.78rem; color: #94A3B8; font-weight: 500;">Top {len(differentials)} of {total_classes}</span>'
                    f'</div>'
                    f'{diff_rows_html}'
                    f'</div>'
                )
                st.markdown(diff_card_html, unsafe_allow_html=True)

            with col_toks:
                tokens = sorted(res.get('matched_vocabulary', []))
                if tokens:
                    tokens_chips_html = "".join([
                        f'<span style="display: inline-flex; align-items: center; gap: 5px; padding: 4px 12px; background: #17243A; border: 1px solid #263B59; border-radius: 9999px; font-size: 0.80rem; font-weight: 500; color: #CBD5E1;">'
                        f'<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#91C9FF" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg> '
                        f'{escape(str(t).lower())}</span>'
                        for t in tokens
                    ])
                else:
                    tokens_chips_html = '<span style="color: #64748B; font-size: 0.80rem;">No matched vocabulary tokens</span>'

                toks_card_html = (
                    f'<div style="background-color: #111D31; border: 1px solid #263B59; border-radius: 12px; padding: 14px 16px; height: 100%; box-shadow: 0 1px 3px rgba(0, 0, 0, 0.25);">'
                    f'<div style="font-size: 0.72rem; font-weight: 700; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 12px;">'
                    f'TF-IDF MATCHED TOKENS'
                    f'</div>'
                    f'<div style="display: flex; flex-wrap: wrap; gap: 8px;">'
                    f'{tokens_chips_html}'
                    f'</div>'
                    f'</div>'
                )
                st.markdown(toks_card_html, unsafe_allow_html=True)

            # Safety Banner (Dark Brown Card with Subtle Orange Border)
            safety_banner_html = (
                f'<div style="background-color: #251711; border: 1px solid #673215; border-radius: 9px; padding: 10px 14px; display: flex; align-items: center; gap: 9px; margin-top: 14px; font-size: 0.80rem; color: #FED7AA; line-height: 1.4;">'
                f'<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#FB923C" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink: 0;"><path d="M12 3 20 6v5c0 5-3.4 8.5-8 10-4.6-1.5-8-5-8-10V6l8-3Z"/><path d="m9 12 2 2 4-4"/></svg>'
                f'<span><b>Educational Demonstration Only:</b> MediPredict AI is not a certified medical diagnosis system. Always consult a licensed physician.</span>'
                f'</div>'
            )
            st.markdown(safety_banner_html, unsafe_allow_html=True)


# =====================================================================
# 4. PAGE CONTENT: OVERVIEW
# =====================================================================
elif st.session_state.nav_page == "Overview":
    st.markdown('<div style="font-size: 1.80rem; font-weight: 800; color: #F1F5F9;">MediPredict AI — Clinical Overview</div>', unsafe_allow_html=True)
    st.markdown('<div style="font-size: 0.86rem; color: #94A3B8; margin-bottom: 16px;">Machine Learning-Based Symptom Classification & Diagnostic Support System</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        with st.container(border=True, key="card-overview-records"):
            st.markdown('<div style="text-align: center;"><div style="color: #94A3B8; font-size: 0.72rem; font-weight: 700;">CLEANED DATA</div><div style="font-size: 1.70rem; font-weight: 800; color: #91C9FF;">238</div></div>', unsafe_allow_html=True)
    with c2:
        with st.container(border=True, key="card-overview-classes"):
            st.markdown('<div style="text-align: center;"><div style="color: #94A3B8; font-size: 0.72rem; font-weight: 700;">DISEASE CLASSES</div><div style="font-size: 1.70rem; font-weight: 800; color: #91C9FF;">36</div></div>', unsafe_allow_html=True)
    with c3:
        with st.container(border=True, key="card-overview-accuracy"):
            st.markdown('<div style="text-align: center;"><div style="color: #94A3B8; font-size: 0.72rem; font-weight: 700;">TEST ACCURACY</div><div style="font-size: 1.70rem; font-weight: 800; color: #91C9FF;">93.1%</div></div>', unsafe_allow_html=True)
    with c4:
        with st.container(border=True, key="card-overview-model"):
            st.markdown('<div style="text-align: center;"><div style="color: #94A3B8; font-size: 0.72rem; font-weight: 700;">BEST MODEL</div><div style="font-size: 1.15rem; font-weight: 800; color: #91C9FF; padding-top: 5px;">Linear SVM</div></div>', unsafe_allow_html=True)

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    with st.container(border=True, key="card-overview-pipeline"):
        st.markdown('<h3 style="color: #F1F5F9; font-size: 1.10rem; margin-top: 0;">🎯 System Architecture & Pipeline Workflow</h3>', unsafe_allow_html=True)
        st.markdown("""
        <div style="color: #CBD5E1; line-height: 1.6; font-size: 0.86rem;">
            <b>MediPredict AI</b> implements an authentic text-classification machine learning pipeline:
            <ol style="margin-top: 8px;">
                <li><b>Data Cleaning & Line Repair:</b> Automatically resolves wrapped rows, malformed quotes, and spelling typos across 287 records.</li>
                <li><b>TF-IDF N-Gram Vectorization:</b> Extracts both single symptoms (unigrams) and symptom pairs (bigrams) to preserve clinical context.</li>
                <li><b>Supervised Model Inference:</b> Benchmarks Linear SVM, Multinomial Naive Bayes, and Logistic Regression.</li>
                <li><b>Differential Reasoning:</b> Calculates calibrated Softmax probabilities and ranks top-3 candidate diseases.</li>
            </ol>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
        if st.button("Open Symptom Predictor Dashboard", key="btn_goto_predictor", type="primary", icon=":material/medical_services:"):
            st.session_state.nav_page = "Predictor"
            st.rerun()


# =====================================================================
# 5. PAGE CONTENT: DATA ANALYTICS
# =====================================================================
elif st.session_state.nav_page == "Analytics":
    st.markdown('<div style="font-size: 1.80rem; font-weight: 800; color: #F1F5F9;">Clinical Data Analytics & Dataset Audit</div>', unsafe_allow_html=True)
    st.markdown('<div style="font-size: 0.86rem; color: #94A3B8; margin-bottom: 16px;">Exploratory visualizations and quality audit of the medical training data.</div>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Disease Distribution",
        "🩺 Frequent Symptoms",
        "🧹 Quality Audit",
        "🔍 Cleaned Dataset"
    ])

    with tab1:
        with st.container(border=True, key="card-analytics-disease"):
            st.markdown('<h4 style="color: #F1F5F9; font-size: 1.05rem;">Disease Category Distribution (Cleaned Data)</h4>', unsafe_allow_html=True)
            if os.path.exists("outputs/visualizations/disease_distribution.png"):
                st.image("outputs/visualizations/disease_distribution.png", use_container_width=True)

    with tab2:
        with st.container(border=True, key="card-analytics-symptoms"):
            st.markdown('<h4 style="color: #F1F5F9; font-size: 1.05rem;">Top 15 Clinical Symptoms Frequency</h4>', unsafe_allow_html=True)
            if os.path.exists("outputs/visualizations/most_frequent_symptoms.png"):
                st.image("outputs/visualizations/most_frequent_symptoms.png", use_container_width=True)

    with tab3:
        with st.container(border=True, key="card-analytics-quality"):
            col_q1, col_q2 = st.columns(2)
            with col_q1:
                if os.path.exists("outputs/visualizations/missing_values_audit.png"):
                    st.image("outputs/visualizations/missing_values_audit.png", caption="Missing Values in Raw CSV", use_container_width=True)
            with col_q2:
                if os.path.exists("outputs/visualizations/class_imbalance.png"):
                    st.image("outputs/visualizations/class_imbalance.png", caption="Disease Class Imbalance Tiers", use_container_width=True)

            if os.path.exists("outputs/data_quality_report.txt"):
                st.markdown('<h4 style="color: #F1F5F9; font-size: 1.05rem;">📄 Data Quality Audit Text Report</h4>', unsafe_allow_html=True)
                with open("outputs/data_quality_report.txt", "r") as f:
                    st.code(f.read(), language="text")

    with tab4:
        with st.container(border=True, key="card-analytics-dataset"):
            if df_clean is not None:
                st.markdown(f'<h4 style="color: #F1F5F9; font-size: 1.05rem;">Cleaned Clinical Dataset ({len(df_clean)} Records)</h4>', unsafe_allow_html=True)
                filter_cat = st.selectbox("Filter by Disease Category:", ["All"] + sorted(list(df_clean['Disease'].unique())))
                if filter_cat != "All":
                    display_df = df_clean[df_clean['Disease'] == filter_cat]
                else:
                    display_df = df_clean
                st.dataframe(display_df, use_container_width=True)


# =====================================================================
# 6. PAGE CONTENT: MODEL PERFORMANCE
# =====================================================================
elif st.session_state.nav_page == "Models":
    st.markdown('<div style="font-size: 1.80rem; font-weight: 800; color: #F1F5F9;">Machine Learning Model Performance</div>', unsafe_allow_html=True)
    st.markdown('<div style="font-size: 0.86rem; color: #94A3B8; margin-bottom: 16px;">Rigorous benchmark of Linear SVM, Multinomial Naive Bayes, and Logistic Regression.</div>', unsafe_allow_html=True)

    with st.container(border=True, key="card-model-metrics"):
        if model_meta and 'all_model_results' in model_meta:
            res_df = pd.DataFrame(model_meta['all_model_results']).T
            st.dataframe(res_df.style.highlight_max(axis=0, color='#1E3A5F'), use_container_width=True)

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    c_m1, c_m2 = st.columns(2)
    with c_m1:
        with st.container(border=True, key="card-model-comparison"):
            if os.path.exists("outputs/model_comparison.png"):
                st.image("outputs/model_comparison.png", caption="Algorithm Performance Comparison", use_container_width=True)
    with c_m2:
        with st.container(border=True, key="card-model-confusion"):
            if os.path.exists("outputs/confusion_matrix.png"):
                st.image("outputs/confusion_matrix.png", caption="Confusion Matrix (Selected Model)", use_container_width=True)

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    with st.container(border=True, key="card-model-selection"):
        st.markdown("""
        <h4 style="color: #91C9FF; margin-top: 0; font-size: 1.05rem;">Why Linear Support Vector Machine Was Selected:</h4>
        <ul style="color: #CBD5E1; line-height: 1.6; font-size: 0.86rem;">
            <li><b>High-Dimensional Sparsity Handling:</b> TF-IDF symptom spaces are high-dimensional and sparse. Linear SVM finds the optimal maximum-margin hyperplane.</li>
            <li><b>Superior Macro F1-Score (0.8411 vs 0.6630):</b> Naive Bayes assumes independent symptom probabilities, which fails when symptoms co-occur naturally (e.g. fever with chills).</li>
            <li><b>Effective Regularization:</b> L2 penalty prevents over-fitting on small sample sizes.</li>
        </ul>
        """, unsafe_allow_html=True)


# =====================================================================
# 7. PAGE CONTENT: ABOUT PROJECT
# =====================================================================
elif st.session_state.nav_page == "About":
    st.markdown('<div style="font-size: 1.80rem; font-weight: 800; color: #F1F5F9;">About MediPredict AI</div>', unsafe_allow_html=True)
    st.markdown('<div style="font-size: 0.86rem; color: #94A3B8; margin-bottom: 16px;">Project documentation and internship mentor defense guide.</div>', unsafe_allow_html=True)

    col_a1, col_a2 = st.columns(2)
    with col_a1:
        with st.container(border=True, key="card-about-objectives"):
            st.markdown('<h4 style="color: #F1F5F9; font-size: 1.05rem;">🎯 Project Objectives</h4>', unsafe_allow_html=True)
            st.markdown("""
            <div style="color: #CBD5E1; line-height: 1.6; font-size: 0.86rem;">
                <ul>
                    <li>Develop a supervised text-classification pipeline mapping symptoms to disease categories.</li>
                    <li>Implement robust automated data cleaning and PII removal.</li>
                    <li>Provide differential diagnosis reasoning and uncertainty detection.</li>
                    <li>Prevent hazardous clinical predictions on unrecognized vocabulary.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
            st.markdown('<h4 style="color: #F1F5F9; margin-top: 12px; font-size: 1.05rem;">🛠️ Technologies Used</h4>', unsafe_allow_html=True)
            st.markdown("""
            <div style="color: #CBD5E1; line-height: 1.6; font-size: 0.86rem;">
                <ul>
                    <li><b>Python 3.14:</b> Core language</li>
                    <li><b>Scikit-learn:</b> TF-IDF Vectorizer & ML Classifiers</li>
                    <li><b>Streamlit:</b> Modern responsive frontend</li>
                    <li><b>Pandas & NumPy:</b> Data preprocessing</li>
                    <li><b>Matplotlib & Seaborn:</b> High-resolution visualizations</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

    with col_a2:
        with st.container(border=True, key="card-about-defense"):
            st.markdown('<h4 style="color: #F1F5F9; font-size: 1.05rem;">🎓 Mentor Defense Q&A</h4>', unsafe_allow_html=True)
            st.markdown('<b style="color: #F1F5F9; font-size: 0.86rem;">Q: Why not use Deep Learning?</b>', unsafe_allow_html=True)
            st.markdown('<div style="color: #94A3B8; font-size: 0.82rem; margin-bottom: 10px;">A: On small datasets under 500 records, deep learning severely overfits. Linear SVM with TF-IDF provides convex global convergence and high interpretability.</div>', unsafe_allow_html=True)
            st.markdown('<b style="color: #F1F5F9; font-size: 0.86rem;">Q: Why Macro F1 instead of Accuracy?</b>', unsafe_allow_html=True)
            st.markdown('<div style="color: #94A3B8; font-size: 0.82rem; margin-bottom: 10px;">A: Due to class imbalance (Gastroenteritis has 20 records; 6 classes have 1 record), Macro F1 treats all classes with equal weighting.</div>', unsafe_allow_html=True)
            st.markdown('<b style="color: #F1F5F9; font-size: 0.86rem;">Q: What are the clinical limitations?</b>', unsafe_allow_html=True)
            st.markdown('<div style="color: #94A3B8; font-size: 0.82rem;">A: Clinical symptoms alone cannot provide a definitive diagnosis. Real medical practice requires blood panels, vital signs, and physical exams.</div>', unsafe_allow_html=True)


# =====================================================================
# 8. GLOBAL FOOTER
# =====================================================================
st.markdown("""
<div style="border-top: 1px solid #263B59; padding-top: 12px; padding-bottom: 18px; display: flex; align-items: center; justify-content: space-between; font-size: 0.80rem; color: #94A3B8;">
    <div>MediPredict AI · Educational ML Project</div>
    <div>238 Cleaned Records · 36 Disease Categories</div>
</div>
""", unsafe_allow_html=True)
