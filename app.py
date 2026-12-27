import streamlit as st
import sys 
from pathlib import Path
import time
from src.inference import YOLOv11Inference
from src.utils import save, load_data, get_class_freq
from src.config import load_config
from src.clip_search import (
    CLIPEmbedder,
    add_image_embeddings,
    cosine_similarity,
    remove_negated_classes,
)
from PIL import Image, ImageDraw, ImageFont, ImageOps
import base64
import io
import tempfile
import json

try:
    APP_CONFIG = load_config()
except FileNotFoundError:
    APP_CONFIG = {}

MODEL_DEFAULT = APP_CONFIG.get("model", {}).get("yolo", "yolo11m.pt")
GRID_DEFAULT = APP_CONFIG.get("app", {}).get("default_grid", 4)
SHOW_BOXES_DEFAULT = APP_CONFIG.get("app", {}).get("show_boxes", False)
HIGHLIGHT_DEFAULT = APP_CONFIG.get("app", {}).get("highlight_matches", True)
SEARCH_MODE_DEFAULT = APP_CONFIG.get("app", {}).get("search_mode", "Atleast one of the selected ones")
CONF_THRESHOLD = APP_CONFIG.get("model", {}).get("conf_threshold", 0.3)
CLIP_CONFIG = APP_CONFIG.get("clip", {})
CLIP_MODEL = CLIP_CONFIG.get("model", "ViT-B-32")
CLIP_PRETRAINED = CLIP_CONFIG.get("pretrained", "laion2b_s34b_b79k")
CLIP_DEVICE = CLIP_CONFIG.get("device", "auto")
CLIP_INDEX_BY_DEFAULT = CLIP_CONFIG.get("index_during_analysis", True)


@st.cache_resource(show_spinner=False)
def get_clip_embedder(model_name, pretrained, device):
    return CLIPEmbedder(model_name=model_name, pretrained=pretrained, device=device)



@st.cache_data
def load_image(path):
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)  # normalize orientation NOW, upfront.
                                         # cv2.imread on this OpenCV build already auto-rotates
                                         # to this same corrected orientation before YOLO sees it,
                                         # so this keeps the display frame and detection frame in sync.
    original_size = img.size            # (width, height) in that corrected/upright frame
    img.thumbnail((900, 900))           # Resize once, already upright
    return img.copy(), original_size

@st.cache_resource
def get_font():
    try:
        return ImageFont.truetype("arial.ttf",18)
    except:
        return ImageFont.load_default(size=18)

sys.path.append(str(Path(__file__).parent))

@st.cache_data
def img_to_base64(image_bytes):

    img=Image.open(io.BytesIO(image_bytes))

    buffered=io.BytesIO()

    img.save(buffered,format="PNG")

    return base64.b64encode(buffered.getvalue()).decode()

def init_session_state():
    session_defaults={
        'metadata':None,
        'unique_classes'  :[None],
        'freq_classes':{None},
        'search_param' : {
            'mode' : SEARCH_MODE_DEFAULT,
            'selected_ones' : [],
            'maxcnt' : {} #max cnt of each selected class by user
        },
        'results' : [],
        'semantic_query': '',
        'show_boxes' : SHOW_BOXES_DEFAULT,
        'grid' : GRID_DEFAULT,
        'highlight_matches' : HIGHLIGHT_DEFAULT,
        
        
    }
    
    for key,value in session_defaults.items():
        if key not in st.session_state:
            st.session_state[key]=value
            
init_session_state()

st.set_page_config(page_title='Vantage Vision' , page_icon='✨' , layout='wide')
st.title("✨ Vantage Vision")
st.caption("AI-powered visual search, refined.")
st.markdown("""
<div class="how-it-works">
<div class="step-card">
<div class="step-num">1</div>
<div class="step-title">Analyze</div>
<div class="step-text">Upload your images or a whole folder. A YOLOv11 model scans every photo and detects the objects in it, no manual tagging needed.</div>
</div>
<div class="step-card">
<div class="step-num">2</div>
<div class="step-title">Detect</div>
<div class="step-text">Detected objects and their counts are kept for your current session, ready to search right away.</div>
</div>
<div class="step-card">
<div class="step-num">3</div>
<div class="step-title">Search</div>
<div class="step-text">Pick the classes you care about, choose "at least one" or "all", and instantly filter down to the matching images.</div>
</div>
<div class="step-card">
<div class="step-num">4</div>
<div class="step-title">Review</div>
<div class="step-text">Browse results in a resizable grid with optional bounding boxes, and highlight only the classes you searched for.</div>
</div>
</div>
""", unsafe_allow_html=True)

# Custom CSS - dark olive and warm beige theme
st.markdown(f"""
<style>

/* ---------- Global background ---------- */
:root {{
    --olive-deep: #3E4D23;
    --olive: #556B2F;
    --olive-mid: #7A8A52;
    --sage: #A7B48A;
    --pale-sage: #D6E0C3;
    --cream: #F6E7C6;
    --cream-soft: #F2DBB0;
    --gold: #E8C88B;
    --tan: #D2A76A;
    --brown: #8B6F4E;
    --olive-bright: #D6E0C3;
    --beige: #F6E7C6;
    --muted-beige: #D6E0C3;
    --surface: rgba(62, 77, 35, 0.52);
    --border: rgba(167, 180, 138, 0.42);
}}
.stApp {{
    background: var(--olive-deep);
    background-attachment: fixed;
}}

/* Base text color + size inside main app */
.stApp, .stApp p, .stApp span, .stApp label, .stMarkdown {{
    color: var(--beige);
    font-size: 17px;
}}

div[data-testid="stCaptionContainer"] {{
    font-size: 16px !important;
}}

/* Title */
h1, h1 span {{
    background: linear-gradient(100deg, #D6E0C3, #F6E7C6 48%, #F2DBB0 72%, #D6E0C3);
    background-size: 220% 100%;
    animation: titleSheen 10s ease-in-out infinite alternate;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-weight: 800;
    font-size: 2.75rem !important;
    letter-spacing: -0.5px;
    padding-bottom: 4px;
}}

@keyframes titleSheen {{
    from {{ background-position: 0% 50%; }}
    to {{ background-position: 100% 50%; }}
}}

h2, h3, h4 {{
    color: var(--olive-bright) !important;
}}

/* Main container adjustments */
.st-emotion-cache-1v0mbdj {{
    width: 100% !important;
    height: 100% !important;
}}

/* Column container - critical for grid layout */
.st-emotion-cache-1wrcr25 {{
    max-width: none !important;
    padding: 0 1rem !important;
}}

/* Individual column styling */
.st-emotion-cache-1n76uvr {{
    padding: 0.5rem !important;
}}

/* ---------- Glass panels: expanders / containers ---------- */
div[data-testid="stExpander"] {{
    background: linear-gradient(140deg, rgba(85, 107, 47, 0.42), rgba(62, 77, 35, 0.58));
    backdrop-filter: blur(22px) saturate(125%);
    -webkit-backdrop-filter: blur(22px) saturate(125%);
    border: 1px solid rgba(167, 180, 138, 0.5);
    border-radius: 18px;
    box-shadow: 0 16px 42px rgba(0, 0, 0, 0.28), inset 0 1px 0 rgba(246, 231, 198, 0.12);
    transition: border-color 240ms ease, box-shadow 240ms ease, background 240ms ease;
    margin-bottom: 1rem;
}}

div[data-testid="stExpander"]:hover {{
    border-color: rgba(214, 224, 195, 0.7);
    box-shadow: 0 18px 46px rgba(0, 0, 0, 0.38), 0 0 26px rgba(167, 180, 138, 0.12), inset 0 1px 0 rgba(246, 231, 198, 0.14);
}}

div[data-testid="stExpander"] summary {{
    color: var(--beige) !important;
    font-weight: 600;
    justify-content: center;
}}

div[data-testid="stExpander"] label {{
    width: 100%;
    justify-content: center;
    text-align: center;
}}

div[data-testid="stExpander"] [data-testid="stTextInput"] input {{
    text-align: center;
}}

div[data-testid="stExpander"] [data-testid="stSelectbox"] [data-baseweb="select"] {{
    justify-content: center;
}}

div[data-testid="stExpander"] [data-testid="stMarkdownContainer"] {{
    text-align: center;
}}

/* ---------- Text inputs ---------- */
div[data-testid="stTextInput"] input {{
    background: linear-gradient(135deg, rgba(85, 107, 47, 0.78), rgba(62, 77, 35, 0.74)) !important;
    border: 1px solid rgba(167, 180, 138, 0.62) !important;
    border-radius: 12px !important;
    color: var(--beige) !important;
    backdrop-filter: blur(18px) saturate(125%);
    -webkit-backdrop-filter: blur(18px) saturate(125%);
    box-shadow: inset 0 1px 0 rgba(246, 231, 198, 0.12), 0 8px 20px rgba(0, 0, 0, 0.16);
}}

div[data-testid="stTextInput"] input:focus {{
    border: 1px solid var(--olive-bright) !important;
    background: linear-gradient(135deg, rgba(122, 138, 82, 0.92), rgba(85, 107, 47, 0.92)) !important;
    box-shadow: 0 0 0 3px rgba(167, 180, 138, 0.24), 0 0 18px rgba(167, 180, 138, 0.2) !important;
}}

div[data-testid="stTextInput"] input::placeholder {{
    color: var(--muted-beige) !important;
    opacity: 0.72;
}}

/* ---------- Buttons ---------- */
.stButton > button, .stDownloadButton > button {{
    background: linear-gradient(135deg, rgba(246, 231, 198, 0.98), rgba(242, 219, 176, 0.96));
    color: #3E4D23 !important;
    border: 1px solid rgba(246, 231, 198, 0.9);
    border-radius: 12px;
    padding: 0.55rem 1.4rem;
    font-weight: 600;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.28);
    backdrop-filter: blur(18px) saturate(125%);
    -webkit-backdrop-filter: blur(18px) saturate(125%);
    text-shadow: 0 1px 0 rgba(255, 255, 255, 0.22);
    transition: transform 180ms ease, box-shadow 180ms ease, background 180ms ease, border-color 180ms ease;
}}

.stButton > button span, .stDownloadButton > button span {{
    color: #F6E7C6 !important;
}}

.stButton > button:hover, .stDownloadButton > button:hover {{
    transform: translateY(-2px) scale(1.015);
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.4), 0 0 18px rgba(167, 180, 138, 0.2);
    background: linear-gradient(135deg, rgba(85, 107, 47, 0.98), rgba(122, 138, 82, 0.96));
    border: 1px solid rgba(214, 224, 195, 0.8);
    color: var(--beige) !important;
}}

.stButton > button:active, .stDownloadButton > button:active {{
    transform: translateY(0px) scale(0.985);
}}

.stButton > button:focus-visible, .stDownloadButton > button:focus-visible {{
    outline: 2px solid var(--olive-bright) !important;
    outline-offset: 3px;
}}

.stButton, .stDownloadButton {{
    display: flex;
    justify-content: center;
}}

/* ---------- Radio buttons ---------- */
div[data-testid="stRadio"] > div {{
    background: linear-gradient(135deg, rgba(85, 107, 47, 0.5), rgba(62, 77, 35, 0.62));
    border-radius: 12px;
    padding: 0.5rem 0.8rem;
    border: 1px solid var(--border);
    justify-content: center;
    backdrop-filter: blur(18px) saturate(125%);
    -webkit-backdrop-filter: blur(18px) saturate(125%);
    box-shadow: inset 0 1px 0 rgba(246, 231, 198, 0.1), 0 10px 24px rgba(0, 0, 0, 0.18);
}}

div[data-testid="stRadio"] label {{
    color: var(--beige) !important;
}}

/* ---------- Multiselect / Selectbox ---------- */
div[data-testid="stMultiSelect"] > div, div[data-baseweb="select"] > div {{
    background: linear-gradient(135deg, rgba(85, 107, 47, 0.66), rgba(62, 77, 35, 0.76)) !important;
    border: 1px solid rgba(167, 180, 138, 0.54) !important;
    border-radius: 12px !important;
    color: var(--beige) !important;
    backdrop-filter: blur(14px);
    box-shadow: inset 0 1px 0 rgba(246, 231, 198, 0.1);
}}

div[data-baseweb="popover"] {{
    background: rgba(62, 77, 35, 0.96) !important;
    backdrop-filter: blur(20px);
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
}}

div[data-baseweb="popover"] li {{
    color: var(--beige) !important;
}}

span[data-baseweb="tag"] {{
    background: linear-gradient(135deg, #556B2F, #7A8A52) !important;
    color: #F6E7C6 !important;
    border-radius: 8px !important;
}}

/* ---------- Slider ---------- */
div[data-testid="stSlider"] div[role="slider"] {{
    background-color: #D6E0C3 !important;
    box-shadow: 0 0 0 5px rgba(167, 180, 138, 0.3) !important;
}}

div[data-testid="stTickBar"] {{
    background: transparent !important;
}}

/* ---------- Checkbox ---------- */
div[data-testid="stCheckbox"] label span {{
    border-color: var(--olive) !important;
}}

/* ---------- Alerts (success / warning / error) ---------- */
div[data-testid="stAlert"] {{
    border-radius: 12px;
    background: rgba(85, 107, 47, 0.4) !important;
    backdrop-filter: blur(18px) saturate(120%);
    -webkit-backdrop-filter: blur(18px) saturate(120%);
    border: 1px solid rgba(167, 180, 138, 0.48);
    color: var(--beige) !important;
}}

header[data-testid="stHeader"] {{
    background: transparent;
}}

div[data-testid="stProgress"] > div > div {{
    background-color: #D6E0C3 !important;
}}

/* ---------- Image result cards (glassmorphism) ---------- */
.image-card {{
    border-radius: 18px;
    overflow: hidden;
    background: var(--surface);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(167, 180, 138, 0.42);
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.4);
    transition: transform 260ms cubic-bezier(.2,.8,.2,1), box-shadow 260ms ease, border-color 260ms ease;
    margin-bottom: 20px;
}}

.image-card:hover {{
    transform: translateY(-6px) scale(1.015);
    box-shadow: 0 16px 34px rgba(0, 0, 0, 0.5), 0 0 22px rgba(143, 151, 77, 0.13);
    border: 1px solid rgba(214, 224, 195, 0.78);
}}

.image-container {{
    position: relative;
    width: 100%;
    aspect-ratio: 4/3;
    background: rgba(62, 77, 35, 0.58);
}}

.image-container img {{
    width: 100%;
    height: 100%;
    object-fit: contain;
    transition: transform 420ms cubic-bezier(.2,.8,.2,1), filter 420ms ease;
}}

.image-card:hover .image-container img {{
    transform: scale(1.035);
    filter: saturate(1.06) brightness(1.04);
}}

.meta-overlay {{
    padding: 12px 14px;
    background: rgba(62, 77, 35, 0.94);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    color: var(--beige);
    font-size: 18px;
    line-height: 1.5;
    border-top: 1px solid var(--border);
}}

.meta-overlay strong {{
    color: var(--olive-bright);
    font-size: 19px;
}}

/* ---------- Editorial workflow overview ---------- */
.workflow-panel {{
    max-width: 1240px;
    margin: 14px auto 30px;
    padding: 10px 0 4px;
}}

.workflow-eyebrow {{
    color: #E8C88B;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.2em;
    margin: 0 0 14px 5px;
}}

.workflow-list {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
}}

.workflow-row {{
    display: flex;
    flex-direction: column;
    align-items: stretch;
    min-height: 64px;
    border: 1px solid rgba(167, 180, 138, 0.3);
    border-radius: 16px;
    padding: 7px;
    background: rgba(85, 107, 47, 0.26);
    backdrop-filter: blur(18px) saturate(120%);
    -webkit-backdrop-filter: blur(18px) saturate(120%);
    transition: transform 220ms ease, background 220ms ease, border-color 220ms ease, box-shadow 220ms ease;
    outline: none;
}}

.workflow-heading {{
    min-height: 50px;
    display: flex;
    align-items: center;
    gap: 13px;
    border: 1px solid rgba(246, 231, 198, 0.88);
    border-radius: 13px;
    padding: 0 14px;
    color: #3E4D23;
    background: linear-gradient(135deg, rgba(246, 231, 198, 0.98), rgba(242, 219, 176, 0.96));
    font-size: 17px;
    font-weight: 650;
    letter-spacing: 0.015em;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.56), 0 5px 15px rgba(0, 0, 0, 0.18);
    backdrop-filter: blur(18px) saturate(125%);
    -webkit-backdrop-filter: blur(18px) saturate(125%);
    transition: transform 200ms ease, color 200ms ease, background 200ms ease, border-color 200ms ease, box-shadow 200ms ease;
}}

.workflow-index {{
    color: #556B2F;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.08em;
}}

.workflow-detail {{
    margin: 0;
    padding: 0 14px;
    color: var(--beige);
    background: linear-gradient(135deg, rgba(85, 107, 47, 0.92), rgba(62, 77, 35, 0.94));
    border: 1px solid rgba(167, 180, 138, 0.5);
    border-radius: 12px;
    backdrop-filter: blur(20px) saturate(125%);
    -webkit-backdrop-filter: blur(20px) saturate(125%);
    box-shadow: inset 0 1px 0 rgba(246, 231, 198, 0.12), 0 8px 20px rgba(0, 0, 0, 0.18);
    font-size: 14px;
    line-height: 1.5;
    opacity: 0;
    visibility: hidden;
    max-height: 0;
    transform: translateY(-5px);
    transition: opacity 220ms ease, visibility 220ms ease, transform 220ms ease, max-height 260ms ease, margin 220ms ease, padding 220ms ease;
}}

.workflow-row:hover .workflow-heading,
.workflow-row:focus-visible .workflow-heading {{
    color: var(--beige);
    background: linear-gradient(135deg, rgba(85, 107, 47, 0.98), rgba(122, 138, 82, 0.96));
    border-color: rgba(214, 224, 195, 0.82);
    box-shadow: inset 0 1px 0 rgba(246, 231, 198, 0.16), 0 8px 22px rgba(0, 0, 0, 0.32);
}}

.workflow-row:hover,
.workflow-row:focus-visible {{
    background: linear-gradient(145deg, rgba(85, 107, 47, 0.36), rgba(62, 77, 35, 0.48));
    border-color: rgba(167, 180, 138, 0.66);
    box-shadow: 0 14px 34px rgba(0, 0, 0, 0.34), 0 0 22px rgba(167, 180, 138, 0.14), inset 0 1px 0 rgba(246, 231, 198, 0.12);
    transform: translateY(-4px);
}}

.workflow-row:hover .workflow-index,
.workflow-row:focus-visible .workflow-index {{
    color: #F2DBB0;
}}

.workflow-row:hover .workflow-detail,
.workflow-row:focus-visible .workflow-detail {{
    opacity: 1;
    visibility: visible;
    max-height: 90px;
    margin-top: 8px;
    padding-top: 4px;
    padding-bottom: 8px;
    transform: translateY(0);
}}

/* Keep the infer/load controls centered and let results use the full canvas. */
div[data-testid="stRadio"],
div[data-testid="stExpander"] {{
    max-width: 1040px;
    margin-left: auto;
    margin-right: auto;
}}

h1, div[data-testid="stCaptionContainer"] {{
    text-align: center;
}}

@media (max-width: 700px) {{
    .workflow-panel {{ margin: 10px 2px 24px; }}
    .workflow-list {{ grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }}
    .workflow-heading {{ min-height: 44px; gap: 9px; padding: 0 10px; font-size: 15px; }}
    .workflow-detail {{ font-size: 13px; }}
}}

@media (max-width: 440px) {{
    .workflow-list {{ grid-template-columns: 1fr; }}
}}

@media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
        scroll-behavior: auto !important;
    }}
}}

/* ---------- Clean olive and cream finish ---------- */
:root {{
    --olive-deep: #3E4D23;
    --olive: #556B2F;
    --olive-mid: #7A8A52;
    --sage: #A7B48A;
    --pale-sage: #D6E0C3;
    --cream: #F6E7C6;
    --cream-soft: #F2DBB0;
    --beige: #8B6F4E;
    --muted-beige: #8B6F4E;
    --olive-bright: #D6E0C3;
    --surface: #556B2F;
    --border: #7A8A52;
}}

.stApp {{
    background: #FFFFFF !important;
    color: #8B6F4E !important;
}}

.stApp p, .stApp span, .stApp label, .stMarkdown {{
    color: #8B6F4E;
}}

h1, h1 span {{
    background: none !important;
    animation: none !important;
    -webkit-text-fill-color: #8B6F4E !important;
    color: #8B6F4E !important;
}}

h2, h3, h4, div[data-testid="stCaptionContainer"] {{
    color: #8B6F4E !important;
}}

div[data-testid="stExpander"] {{
    background: #556B2F !important;
    border: 0 !important;
    border-radius: 18px !important;
    box-shadow: 0 12px 28px rgba(62, 77, 35, 0.16) !important;
    backdrop-filter: none !important;
    -webkit-backdrop-filter: none !important;
}}

div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] label,
div[data-testid="stExpander"] p,
div[data-testid="stExpander"] span,
div[data-testid="stExpander"] [data-testid="stMarkdownContainer"] {{
    color: #F6E7C6 !important;
}}

div[data-testid="stTextInput"] input {{
    background: #FFFFFF !important;
    color: #8B6F4E !important;
    border: 1px solid #A7B48A !important;
    border-radius: 8px !important;
    box-shadow: none !important;
    backdrop-filter: none !important;
    -webkit-backdrop-filter: none !important;
    text-align: center;
}}

div[data-testid="stTextInput"] input:focus {{
    border-color: #556B2F !important;
    box-shadow: 0 0 0 2px rgba(85, 107, 47, 0.16) !important;
}}

div[data-testid="stTextInput"] input::placeholder {{
    color: #8B6F4E !important;
    opacity: 0.7;
}}

.stButton > button, .stDownloadButton > button {{
    color: #F6E7C6 !important;
    background: #556B2F !important;
    border: 1px solid #556B2F !important;
    border-radius: 9px !important;
    box-shadow: none !important;
    text-shadow: none !important;
    backdrop-filter: none !important;
    -webkit-backdrop-filter: none !important;
}}

.stButton > button:hover, .stDownloadButton > button:hover {{
    color: #F6E7C6 !important;
    background: #7A8A52 !important;
    border-color: #7A8A52 !important;
    box-shadow: 0 6px 16px rgba(62, 77, 35, 0.2) !important;
}}

div[data-testid="stRadio"] > div {{
    background: #556B2F !important;
    border: 0 !important;
    border-radius: 12px !important;
    box-shadow: none !important;
    backdrop-filter: none !important;
    -webkit-backdrop-filter: none !important;
}}

div[data-testid="stRadio"] label,
div[data-testid="stRadio"] label span {{
    color: #F6E7C6 !important;
}}

div[data-testid="stMultiSelect"] > div,
div[data-testid="stSelectbox"] [data-baseweb="select"] {{
    background: #FFFFFF !important;
    border: 1px solid #A7B48A !important;
    border-radius: 8px !important;
    color: #8B6F4E !important;
    box-shadow: none !important;
    backdrop-filter: none !important;
}}

div[data-baseweb="popover"] {{
    background: #556B2F !important;
    border: 1px solid #7A8A52 !important;
    border-radius: 10px !important;
}}

div[data-baseweb="popover"] li,
span[data-baseweb="tag"] {{
    color: #F6E7C6 !important;
}}

span[data-baseweb="tag"] {{
    background: #556B2F !important;
    border-radius: 6px !important;
}}

.workflow-row {{
    background: #556B2F !important;
    border: 0 !important;
    border-radius: 14px !important;
    box-shadow: none !important;
    backdrop-filter: none !important;
    -webkit-backdrop-filter: none !important;
}}

.workflow-heading {{
    color: #F6E7C6 !important;
    background: transparent !important;
    border: 0 !important;
    box-shadow: none !important;
}}

.workflow-heading span {{
    color: #F6E7C6 !important;
}}

.workflow-index {{
    color: #F2DBB0 !important;
}}

.workflow-detail {{
    color: #F6E7C6 !important;
    background: transparent !important;
    border: 0 !important;
    border-radius: 0 !important;
    box-shadow: none !important;
    backdrop-filter: none !important;
    -webkit-backdrop-filter: none !important;
}}

.workflow-row:hover, .workflow-row:focus-visible {{
    background: #7A8A52 !important;
    border: 0 !important;
    box-shadow: 0 8px 20px rgba(62, 77, 35, 0.18) !important;
}}

.workflow-row:hover .workflow-heading,
.workflow-row:focus-visible .workflow-heading {{
    color: #F6E7C6 !important;
    background: transparent !important;
}}

.workflow-row:hover .workflow-index,
.workflow-row:focus-visible .workflow-index {{
    color: #F2DBB0 !important;
}}

.image-card {{
    background: transparent !important;
    border: 0 !important;
    border-radius: 12px !important;
    box-shadow: none !important;
}}

.image-card:hover {{
    border: 0 !important;
    box-shadow: 0 10px 24px rgba(62, 77, 35, 0.18) !important;
}}

.meta-overlay {{
    color: #F6E7C6 !important;
    background: #556B2F !important;
    border: 0 !important;
    border-radius: 0 0 12px 12px;
    backdrop-filter: none !important;
    -webkit-backdrop-filter: none !important;
}}

.meta-overlay strong {{
    color: #F2DBB0 !important;
}}

div[data-testid="stAlert"] {{
    color: #F6E7C6 !important;
    background: #556B2F !important;
    border: 0 !important;
    box-shadow: none !important;
}}

/* ---------- Revert to the original dark glass UI ---------- */
:root {{
    --beige: #e5e7eb;
    --muted-beige: #9ca3af;
    --olive-bright: #a78bfa;
    --surface: rgba(255, 255, 255, 0.04);
    --border: rgba(100, 116, 139, 0.35);
}}

.stApp {{
    background: radial-gradient(circle at 15% 15%, #080c10 0%, #030507 45%, #000000 100%) !important;
    background-attachment: fixed !important;
    color: #e5e7eb !important;
}}

.stApp, .stApp p, .stApp span, .stApp label, .stMarkdown {{
    color: #e5e7eb !important;
}}

h1, h1 span {{
    background: linear-gradient(90deg, #14b8a6, #64748b, #8b5cf6) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    background-clip: text !important;
    animation: none !important;
    text-align: left !important;
}}

h2, h3, h4 {{ color: #818cf8 !important; }}

div[data-testid="stCaptionContainer"] {{
    text-align: left !important;
    color: #e5e7eb !important;
}}

div[data-testid="stExpander"] {{
    max-width: none !important;
    background: rgba(255, 255, 255, 0.04) !important;
    backdrop-filter: blur(14px) !important;
    -webkit-backdrop-filter: blur(14px) !important;
    border: 1px solid rgba(100, 116, 139, 0.35) !important;
    border-radius: 16px !important;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.35) !important;
}}

div[data-testid="stExpander"] summary {{ color: #a78bfa !important; }}
div[data-testid="stExpander"] label,
div[data-testid="stExpander"] p,
div[data-testid="stExpander"] span,
div[data-testid="stExpander"] [data-testid="stMarkdownContainer"] {{
    color: #e5e7eb !important;
}}

div[data-testid="stTextInput"] input {{
    background: rgba(255, 255, 255, 0.05) !important;
    border: 1px solid rgba(100, 116, 139, 0.45) !important;
    border-radius: 10px !important;
    color: #e5e7eb !important;
    box-shadow: none !important;
    backdrop-filter: blur(6px) !important;
    -webkit-backdrop-filter: blur(6px) !important;
    text-align: left !important;
}}

div[data-testid="stTextInput"] input:focus {{
    border: 1px solid #6366f1 !important;
    box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.2) !important;
}}

div[data-testid="stTextInput"] input::placeholder {{ color: #9ca3af !important; }}

.stButton, .stDownloadButton {{ display: block !important; }}
.stButton > button, .stDownloadButton > button {{
    background: linear-gradient(135deg, #4338ca, #6d28d9) !important;
    color: #e5e7eb !important;
    border: 1px solid rgba(139, 92, 246, 0.35) !important;
    border-radius: 12px !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.3) !important;
    transform: none;
}}

.stButton > button span, .stDownloadButton > button span {{ color: #e5e7eb !important; }}
.stButton > button:hover, .stDownloadButton > button:hover {{
    background: linear-gradient(135deg, #6366f1, #a21caf) !important;
    border-color: rgba(217, 70, 239, 0.6) !important;
}}

div[data-testid="stRadio"] {{ max-width: none !important; }}
div[data-testid="stRadio"] > div {{
    background: rgba(255, 255, 255, 0.03) !important;
    border-radius: 12px !important;
    border: 1px solid rgba(100, 116, 139, 0.3) !important;
    box-shadow: none !important;
}}
div[data-testid="stRadio"] label,
div[data-testid="stRadio"] label span {{ color: #e5e7eb !important; }}

div[data-testid="stMultiSelect"] > div,
div[data-testid="stSelectbox"] [data-baseweb="select"] {{
    background: rgba(255, 255, 255, 0.05) !important;
    border: 1px solid rgba(100, 116, 139, 0.45) !important;
    border-radius: 10px !important;
    color: #e5e7eb !important;
    box-shadow: none !important;
}}
div[data-baseweb="popover"] {{ background: #171a20 !important; }}
div[data-baseweb="popover"] li {{ color: #e5e7eb !important; }}
span[data-baseweb="tag"] {{
    background: linear-gradient(135deg, #d946ef, #7c3aed) !important;
    color: #e5e7eb !important;
    border-radius: 8px !important;
}}
div[data-testid="stSlider"] div[role="slider"] {{
    background-color: #d946ef !important;
    box-shadow: 0 0 0 4px rgba(217, 70, 239, 0.18) !important;
}}
div[data-testid="stCheckbox"] label span {{ border-color: #6366f1 !important; }}

div[data-testid="stAlert"] {{
    color: #e5e7eb !important;
    background: rgba(255, 255, 255, 0.04) !important;
    border: 1px solid rgba(100, 116, 139, 0.3) !important;
}}

.image-card {{
    background: rgba(255, 255, 255, 0.04) !important;
    border: 1px solid rgba(100, 116, 139, 0.35) !important;
    border-radius: 18px !important;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.4) !important;
}}
.image-card:hover {{ border-color: rgba(139, 92, 246, 0.5) !important; }}
.image-container {{ background: rgba(0, 0, 0, 0.35) !important; }}
.meta-overlay {{
    color: #e5e7eb !important;
    background: rgba(10, 14, 19, 0.8) !important;
    border-top: 1px solid rgba(100, 116, 139, 0.3) !important;
}}
.meta-overlay strong {{ color: #a78bfa !important; }}

.workflow-panel {{ display: block !important; max-width: none !important; }}
.workflow-eyebrow, .workflow-list {{ display: none !important; }}
.how-it-works {{
    display: flex !important;
    gap: 16px !important;
    margin: 4px 0 24px !important;
    flex-wrap: wrap !important;
}}
.step-card {{
    flex: 1 !important;
    min-width: 220px !important;
    background: rgba(255, 255, 255, 0.04) !important;
    backdrop-filter: blur(14px) !important;
    -webkit-backdrop-filter: blur(14px) !important;
    border: 1px solid rgba(100, 116, 139, 0.35) !important;
    border-radius: 16px !important;
    padding: 16px 18px !important;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.35) !important;
    transition: all 0.2s ease !important;
}}
.step-card:hover {{
    border-color: rgba(139, 92, 246, 0.5) !important;
    transform: translateY(-2px);
}}
.step-num {{
    display: inline-flex !important;
    align-items: center;
    justify-content: center;
    width: 26px;
    height: 26px;
    border-radius: 50%;
    background: linear-gradient(135deg, #6366f1, #8b5cf6, #d946ef) !important;
    color: #e5e7eb !important;
    font-weight: 700;
    font-size: 14px;
    margin-bottom: 8px;
}}
.step-title {{ color: #a78bfa !important; font-weight: 600; font-size: 17px; margin-bottom: 4px; }}
.step-text {{ color: #9ca3af !important; font-size: 15px; line-height: 1.45; }}

div[data-testid="stCode"] {{
    color: #F6E7C6 !important;
    background: #3E4D23 !important;
    border-radius: 8px !important;
}}

div[data-testid="stExpander"] pre,
div[data-testid="stExpander"] code {{ color: #e5e7eb !important; background: #111318 !important; }}

.glow-layer, .particles-layer {{
    position: fixed;
    inset: 0;
    width: 100vw;
    height: 100vh;
    overflow: hidden;
    pointer-events: none;
    z-index: 0;
}}
.main .block-container {{ position: relative; z-index: 1; }}
.glow-blob {{ position: absolute; border-radius: 50%; filter: blur(110px); animation: pulseGlow 9s ease-in-out infinite; }}
.glow-teal {{ top: 8%; left: 8%; width: 560px; height: 560px; background: rgba(99, 102, 241, 0.45); }}
.glow-amber {{ bottom: 6%; right: 10%; width: 500px; height: 500px; background: rgba(217, 70, 239, 0.32); animation-delay: 3.5s; }}
@keyframes pulseGlow {{
    0%, 100% {{ opacity: 0.55; transform: scale(1); }}
    50% {{ opacity: 1; transform: scale(1.3); }}
}}
.particle {{
    position: absolute; bottom: -40px; border-radius: 50%;
    background: radial-gradient(circle, rgba(99, 102, 241, 0.55), transparent 70%);
    animation: floatUp linear infinite;
}}
.particle.amber {{ background: radial-gradient(circle, rgba(217, 70, 239, 0.5), transparent 70%); }}
@keyframes floatUp {{
    0% {{ transform: translateY(0) translateX(0); opacity: 0; }}
    10% {{ opacity: 0.7; }}
    90% {{ opacity: 0.5; }}
    100% {{ transform: translateY(-115vh) translateX(30px); opacity: 0; }}
}}
</style>
""", unsafe_allow_html=True)

# Ambient pulsing glow
st.markdown("""
<div class="glow-layer">
    <div class="glow-blob glow-teal"></div>
    <div class="glow-blob glow-amber"></div>
</div>
""", unsafe_allow_html=True)

# Ambient floating particles
st.markdown("""
<div class="particles-layer">
    <div class="particle"       style="left:4%;  width:10px; height:10px; animation-duration:19s; animation-delay:0s;"></div>
    <div class="particle amber" style="left:12%; width:6px;  height:6px;  animation-duration:14s; animation-delay:2s;"></div>
    <div class="particle"       style="left:20%; width:14px; height:14px; animation-duration:24s; animation-delay:1s;"></div>
    <div class="particle amber" style="left:29%; width:8px;  height:8px;  animation-duration:17s; animation-delay:5s;"></div>
    <div class="particle"       style="left:37%; width:5px;  height:5px;  animation-duration:12s; animation-delay:3s;"></div>
    <div class="particle"       style="left:46%; width:12px; height:12px; animation-duration:21s; animation-delay:6s;"></div>
    <div class="particle amber" style="left:55%; width:9px;  height:9px;  animation-duration:16s; animation-delay:0.5s;"></div>
    <div class="particle"       style="left:63%; width:7px;  height:7px;  animation-duration:18s; animation-delay:4s;"></div>
    <div class="particle"       style="left:71%; width:15px; height:15px; animation-duration:23s; animation-delay:2.5s;"></div>
    <div class="particle amber" style="left:79%; width:6px;  height:6px;  animation-duration:13s; animation-delay:7s;"></div>
    <div class="particle"       style="left:87%; width:11px; height:11px; animation-duration:20s; animation-delay:1.5s;"></div>
    <div class="particle"       style="left:94%; width:8px;  height:8px;  animation-duration:15s; animation-delay:3.5s;"></div>
</div>
""", unsafe_allow_html=True)

# Main features

upload_mode = st.radio("Upload:", ("Images", "A folder"), horizontal=True)
files = st.file_uploader(
    "Choose your images",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True if upload_mode == "Images" else "directory",
)

if st.button("Start Inferencing"):
    if files:
        try:
            with st.spinner("Detecting Objects...."):
                tmp = tempfile.TemporaryDirectory()
                for i, file in enumerate(files):
                    name = Path(file.name)
                    target = Path(tmp.name) / f"{i}_{name.stem}{name.suffix.lower()}"
                    target.write_bytes(file.getvalue())

                all_data = YOLOv11Inference(MODEL_DEFAULT).analyze_dir(tmp.name)

                st.session_state.upload_dir = tmp
                st.session_state.metadata = all_data
                st.session_state.results = []
                st.session_state.unique_classes, st.session_state.freq_classes = get_class_freq(all_data)
                st.success(f"Analyzed {len(all_data)} images")
        except Exception as e:
            st.error(f"Error occurred: {e}")
    else:
        st.warning("Please upload at least one image")
                

# Search Function

if st.session_state.metadata:
    st.header("Discover")         
    
    with st.container():
        semantic_query = st.text_input(
            "Describe what you want to find",
            placeholder="e.g. a red car parked beside a building",
            help="CLIP ranks images by how closely their visual content matches your description.",
        )
        st.session_state.search_param['mode'] = st.radio("Mode Of Search : " , ("Atleast one of the selected ones" , "All of the selected ones") , horizontal=True)
        
        st.session_state.search_param['selected_ones'] = st.multiselect("All Possible Classes :" , options=st.session_state.unique_classes)
        
        if st.session_state.search_param['selected_ones']:
            st.subheader('(Optional) Threshold Count :  ')
            
            cols =st.columns(len(st.session_state.search_param['selected_ones']))
            
            for i,cls in enumerate(st.session_state.search_param['selected_ones']):
                with cols[i]:
                    st.session_state.search_param['maxcnt'][cls] = st.selectbox(f"Maximum {cls} you want" ,options=["None"] + st.session_state.freq_classes[cls])
                    
        searchable_query, _ = remove_negated_classes(
            semantic_query.strip(), st.session_state.unique_classes
        )
        total_images = len(st.session_state.metadata)
        max_results = total_images
        if total_images > 1:
            max_results = st.slider(
                "Number of semantic results to show",
                min_value=1,
                max_value=total_images,
                value=min(100, total_images),
                disabled=not bool(searchable_query),
            )
        if semantic_query.strip():
            st.caption(
                "CLIP ranks every image by similarity; it does not make a strict yes/no decision. "
                "Lower-ranked matches may still be relevant. Simple 'without/no + object' phrases "
                "are enforced with YOLO detections."
            )

        if st.button("Find Images", type="primary"):
            if not semantic_query.strip() and not st.session_state.search_param['selected_ones']:
                st.warning("Enter a description or select at least one object class.")
            else:
                try:
                    query_embedding = None
                    clip_query, excluded_classes = remove_negated_classes(
                        semantic_query.strip(), st.session_state.unique_classes
                    )
                    if excluded_classes:
                        st.info(
                            "Excluding images with detected: "
                            + ", ".join(excluded_classes)
                            + (f". CLIP will search for: {clip_query}" if clip_query else ".")
                        )

                    if clip_query:
                        with st.spinner("Loading CLIP and preparing your search..."):
                            clip_embedder = get_clip_embedder(
                                CLIP_MODEL, CLIP_PRETRAINED, CLIP_DEVICE
                            )
                            if any("clip_embedding" not in item for item in st.session_state.metadata):
                                add_image_embeddings(st.session_state.metadata, clip_embedder)
                            query_embedding = clip_embedder.encode_text(clip_query)

                    result = []
                    for item in st.session_state.metadata:
                        if excluded_classes and any(
                            detection['class'] in excluded_classes
                            for detection in item['detections']
                        ):
                            continue

                        class_matches = {}
                        for cls in st.session_state.search_param['selected_ones']:
                            class_detect = [d for d in item['detections'] if d['class'] == cls]
                            found_count = len(class_detect)
                            maxcnt = st.session_state.search_param['maxcnt'].get(cls, "None")
                            class_matches[cls] = (
                                found_count >= 1
                                and (maxcnt == "None" or found_count <= int(maxcnt))
                            )

                        if not class_matches:
                            matches = True
                        elif st.session_state.search_param['mode'] == "Atleast one of the selected ones":
                            matches = any(class_matches.values())
                        else:
                            matches = all(class_matches.values())

                        if matches:
                            if query_embedding is None:
                                result.append(item)
                            else:
                                scored_item = dict(item)
                                scored_item["_clip_score"] = cosine_similarity(
                                    query_embedding, item["clip_embedding"]
                                )
                                result.append(scored_item)

                    if query_embedding is not None:
                        result.sort(key=lambda item: item["_clip_score"], reverse=True)
                        result = result[:max_results]
                    st.session_state.results = result
                except Exception as e:
                    st.error(f"Semantic search failed: {e}")
            
#display images

if st.session_state.results:

    results=st.session_state.results

    st.subheader(f"{len(results)} matching images")

    with st.expander("View Options : " , expanded=True):
        cols = st.columns(3)
        with cols[0]:
            st.session_state.show_boxes=st.checkbox("Show Object Detections" , value=st.session_state.show_boxes)
            
        with cols[1]:
            st.session_state.grid=st.slider("Grid size : " , min_value=2, max_value=6 ,value=st.session_state.grid)
            
        with cols[2]:
            st.session_state.highlight_matches=st.checkbox("Highlight Matching Classes" , value=st.session_state.highlight_matches)
        
        
    
    #create grid
    
    grid_cols=st.columns(st.session_state.grid)
    col_index=0
    
    for res in results:
        with grid_cols[col_index]:
            try:
                img, original_size = load_image(res["image_path"])
                img = img.copy().convert("RGBA")

                scale_x = img.width / original_size[0]
                scale_y = img.height / original_size[1]

                draw = ImageDraw.Draw(img)

                if st.session_state.show_boxes:

                    font = get_font()

                    for det in res["detections"]:

                        cls = det["class"]

                        if det["confidence"] < CONF_THRESHOLD:
                            continue

                        raw_bbox = det["coord"]
                        bbox = [
                            raw_bbox[0] * scale_x,
                            raw_bbox[1] * scale_y,
                            raw_bbox[2] * scale_x,
                            raw_bbox[3] * scale_y,
                        ]

                        thickness = 4

                        if cls in st.session_state.search_param["selected_ones"]:
                            color = "#00D9FF"

                        elif not st.session_state.highlight_matches:
                            color = "#FF6B6B"

                        else:
                            continue

                        draw.rounded_rectangle(bbox, radius=10, outline=color, width=thickness)

                        label = f"{cls} {det['confidence']:.2f}"

                        text_box = draw.textbbox((0, 0), label, font=font)

                        text_w = text_box[2] - text_box[0]
                        text_h = text_box[3] - text_box[1]

                        label_patch = Image.new("RGBA", (text_w + 8, text_h + 4), color)
                        label_draw = ImageDraw.Draw(label_patch)
                        label_draw.text((4, 2), label, fill="black", font=font)

                        img.paste(label_patch, (int(bbox[0]), int(bbox[1])), label_patch)

                img = img.convert("RGB")
                    
                data_items = [f"{k} : {v} " for k,v in res['class_counts'].items() if k in st.session_state.search_param['selected_ones']]
                if "_clip_score" in res:
                    data_items.append(f"CLIP similarity : {res['_clip_score']:.3f}")
                    
                    #image card
                    
                # prepare image bytes as base64
                buffer = io.BytesIO()
                img.save(buffer, format="PNG")
                img_b64 = base64.b64encode(buffer.getvalue()).decode()

                st.markdown(f"""
                    <div class="image-card">
                    <div class="image-container">
                        <img src="data:image/png;base64,{img_b64}">
                    </div>
                    <div class="meta-overlay">
                        <strong>{Path(res['image_path']).name}</strong><br>
                        {", ".join(data_items) if data_items else "Image match"}
                    </div>
                    </div>
                    """, unsafe_allow_html=True)
                        
            except Exception as e:
                st.error(f"Error displaying {res['image_path']} : {str(e)}")
             
        col_index = (col_index+1)% st.session_state.grid   
        
                
                
    with st.expander("Export Options"):
        st.download_button(
            label="Download Results (JSON)",
            data = json.dumps(results,indent=2),
            file_name="search_results.json",
            mime="application/json"
        )

                    
                
            
#C:\Users\ROG\Desktop\tp\Analyzed\tp\ALL_DATA.json
