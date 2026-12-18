import streamlit as st

def apply_dark_theme():
    st.markdown(
        """
        <style>
        :root {
            color-scheme: dark;
        }
        .stApp {
            background: #0b1020;
            color: #e8edf8;
        }
        [data-testid="stHeader"] {
            background: rgba(11, 16, 32, 0.92);
        }
        [data-testid="stSidebar"] {
            background: #10182b;
            border-right: 1px solid #24304a;
        }
        [data-testid="stSidebar"] * {
            color: #dce5f7;
        }
        .block-container {
            max-width: 1450px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        h1, h2, h3 {
            color: #f4f7ff !important;
            letter-spacing: -0.025em;
        }
        p, label, .stMarkdown, .stCaption {
            color: #c0cbe0;
        }
        .dm-hero {
            padding: 2rem 2.2rem;
            border: 1px solid #273653;
            border-radius: 22px;
            background: linear-gradient(120deg, #172542 0%, #111a30 65%, #18234a 100%);
            margin-bottom: 1.4rem;
        }
        .dm-eyebrow {
            color: #8eb7ff;
            font-size: .78rem;
            font-weight: 700;
            letter-spacing: .13em;
            text-transform: uppercase;
        }
        .dm-hero h1 {
            font-size: clamp(2rem, 4vw, 3rem);
            margin: .45rem 0 .5rem;
            line-height: 1.1;
        }
        .dm-hero p {
            color: #c1cde2;
            font-size: 1.02rem;
            margin-bottom: 0;
        }
        .dm-card {
            background: #121c31;
            border: 1px solid #273653;
            border-radius: 18px;
            padding: 1.15rem;
            min-height: 120px;
        }
        .dm-card-title {
            color: #f3f6ff;
            font-weight: 700;
            margin-bottom: .35rem;
        }
        .dm-muted {
            color: #93a3bf;
            font-size: .9rem;
        }
        .dm-brand {
            font-size: 1.35rem;
            font-weight: 800;
            color: #f4f7ff;
            letter-spacing: -.04em;
        }
        .dm-brand span {
            color: #6ea8ff;
        }
        .stButton > button, .stFormSubmitButton > button {
            border-radius: 10px;
            border: 1px solid #3c75dc;
            background: #2864d7;
            color: white;
            font-weight: 650;
            min-height: 2.65rem;
            transition: background .15s ease, border-color .15s ease;
        }
        .stButton > button:hover, .stFormSubmitButton > button:hover {
            background: #3478f0;
            border-color: #6da0ff;
            color: white;
        }
        .stTextInput input, .stTextArea textarea {
            background: #0e1729 !important;
            color: #edf3ff !important;
            border: 1px solid #30415f !important;
            border-radius: 10px !important;
        }
        [data-testid="stFileUploader"] {
            background: #111c31;
            border: 1px dashed #45618d;
            border-radius: 16px;
            padding: 1rem;
        }
        [data-testid="stMetric"] {
            background: #121c31;
            border: 1px solid #273653;
            border-radius: 14px;
            padding: 1rem;
        }
        [data-testid="stMetricValue"] {
            color: #f4f7ff;
        }
        [data-testid="stChatMessage"] {
            background: #121c31;
            border: 1px solid #263651;
            border-radius: 16px;
            padding: .7rem 1rem;
        }
        [data-testid="stExpander"] {
            border: 1px solid #2b3c59;
            border-radius: 12px;
            background: #111b2e;
        }
        hr {
            border-color: #263651;
        }
        a {
            color: #82b2ff !important;
        }
        .stAlert {
            border-radius: 12px;
        }
        @media (max-width: 700px) {
            .block-container {
                padding-left: 1rem;
                padding-right: 1rem;
                padding-top: 1rem;
            }
            .dm-hero {
                padding: 1.35rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
