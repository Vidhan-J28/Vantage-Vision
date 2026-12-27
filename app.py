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
import html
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
CARDS = [
    ("Analyze", "Upload your images or a whole folder. YOLOv11 scans every photo and detects its objects, with no manual tagging."),
    ("Detect", "Detected objects and their counts are kept for your current session, ready to search right away."),
    ("Search", "Describe what you want, pick object classes, or combine both to find the matching images."),
    ("Review", "Browse results in a resizable grid with optional bounding boxes and highlighted matches."),
]


def stream_words(text):
    """Wrap each word so CSS can reveal the words one by one while scrolling."""
    return " ".join(
        f'<span style="--i:{i}">{word}</span>' for i, word in enumerate(text.split())
    )


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@600;700&family=Inter:wght@400;500;600&display=swap');

.stApp {
    background:
        radial-gradient(ellipse at 12% 0%, rgba(128, 0, 32, 0.45), transparent 50%),
        radial-gradient(ellipse at 92% 25%, rgba(158, 42, 69, 0.25), transparent 45%),
        radial-gradient(ellipse at 50% 110%, rgba(90, 10, 35, 0.45), transparent 55%),
        #0e0508;
    background-attachment: fixed;
    font-family: 'Inter', sans-serif;
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1180px; padding-top: 3.5rem; }

html { font-size: 19px; }
[data-testid="stMain"] { scroll-behavior: smooth; }
.intro {
    min-height: 82vh;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
}
#start { scroll-margin-top: 4rem; }
a.skip-link {
    margin-top: 3rem;
    color: #d4af6a !important;
    text-decoration: none !important;
    letter-spacing: .15em;
    font-size: .85rem;
}
.scroll-cue {
    margin-top: 2.5rem;
    width: 2px; height: 70px;
    background: linear-gradient(transparent, #d4af6a);
    animation: bob 2.4s ease-in-out infinite;
}
@keyframes bob { 50% { transform: translateY(10px); } }
.hero { text-align: center; margin-bottom: 2.2rem; animation: rise .8s ease both; }
.hero-title {
    font-family: 'Cormorant Garamond', serif;
    font-size: clamp(2.8rem, 7vw, 5rem);
    font-weight: 700;
    line-height: 1.1;
    background: linear-gradient(100deg, #f7ebc9 20%, #d4af6a 40%, #a3324f 55%, #f7ebc9 80%);
    background-size: 250% auto;
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
    animation: shimmer 9s linear infinite;
}
.hero-sub { color: #d4af6a; letter-spacing: .28em; text-transform: uppercase; font-size: .95rem; }

.story-step {
    view-timeline-name: --step;
    min-height: 90vh;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
}
.story-name {
    font-family: 'Cormorant Garamond', serif;
    font-size: clamp(3rem, 9vw, 5.5rem);
    font-weight: 700;
    line-height: 1.1;
    color: #f0dcae;
    text-shadow: 0 0 42px rgba(158,42,69,.75);
}
.story-desc {
    max-width: 640px;
    margin-top: 1.2rem;
    font-size: 1.35rem;
    line-height: 1.7;
    color: #f4ebe6;
}
.story-line { width: 2px; height: 90px; margin: 0 auto; background: linear-gradient(transparent, #d4af6a, transparent); }

@supports (animation-timeline: view()) {
    @media (prefers-reduced-motion: no-preference) {
        .story-name {
            animation: reveal linear both;
            animation-timeline: --step;
            animation-range: entry 30% cover 44%;
        }
        .story-desc span {
            animation: word linear both;
            animation-timeline: --step;
            animation-range: cover calc(28% + var(--i) * 1.5%) cover calc(36% + var(--i) * 1.5%);
        }
        /* upload, search and result blocks stream in as they scroll into view */
        [data-testid="stElementContainer"]:has(#start) ~ div {
            animation: stream-in linear both;
            animation-timeline: view();
            animation-range: entry 10px entry 170px;
        }
        @keyframes stream-in { from { opacity: 0; transform: translateY(46px); filter: blur(8px); } to { opacity: 1; transform: none; filter: none; } }
        @keyframes reveal { from { opacity: 0; transform: translateY(70px) scale(.9); filter: blur(10px); } to { opacity: 1; transform: none; filter: none; } }
        @keyframes word { from { opacity: .08; } to { opacity: 1; } }
    }
}

h2, h3 { font-family: 'Cormorant Garamond', serif !important; color: #f0dcae !important; }

[data-testid="stFileUploaderDropzone"], [data-testid="stExpander"] details {
    background: rgba(255,255,255,.045);
    border: 1px solid rgba(212,175,106,.25);
    border-radius: 20px;
    backdrop-filter: blur(16px);
}
.stTextInput [data-baseweb="input"], [data-baseweb="select"] > div { border-radius: 14px; }

.stButton > button, .stDownloadButton > button, [data-testid="stFileUploaderDropzone"] button {
    background: linear-gradient(160deg, rgba(190,60,90,.55), rgba(128,0,32,.45));
    color: #fff;
    border: 1px solid rgba(240,220,174,.35);
    border-radius: 999px;
    padding: .3rem 1.1rem;
    min-height: 2.1rem;
    backdrop-filter: blur(12px);
    box-shadow: inset 0 1px 0 rgba(255,255,255,.22), 0 6px 20px rgba(128,0,32,.35);
    transition: transform .25s ease, box-shadow .25s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stFileUploaderDropzone"] button:hover {
    transform: translateY(-2px);
    color: #fff;
    border-color: #f0dcae;
    box-shadow: inset 0 1px 0 rgba(255,255,255,.3), 0 10px 30px rgba(158,42,69,.6);
}

.image-card {
    border-radius: 20px;
    overflow: hidden;
    margin-bottom: 20px;
    background: rgba(255,255,255,.05);
    border: 1px solid rgba(212,175,106,.22);
    box-shadow: 0 10px 28px rgba(0,0,0,.4);
    transition: transform .3s ease, border-color .3s ease;
    animation: rise .5s ease backwards;
}
.image-card:hover { transform: translateY(-6px); border-color: rgba(212,175,106,.65); }
.image-container { aspect-ratio: 4/3; background: rgba(0,0,0,.3); }
.image-container img { width: 100%; height: 100%; object-fit: contain; }
.meta-overlay { padding: 12px 16px; font-size: .95rem; color: #d8c3c4; overflow-wrap: anywhere; }
.meta-overlay strong { color: #f4ebe6; }

@keyframes rise { from { opacity: 0; transform: translateY(18px); } to { opacity: 1; transform: none; } }
@keyframes shimmer { to { background-position: -250% center; } }

@media (prefers-reduced-motion: reduce) {
    .hero, .hero-title, .scroll-cue, .image-card { animation: none; }
    [data-testid="stMain"] { scroll-behavior: auto; }
}
</style>
""", unsafe_allow_html=True)

story = '<div class="story-line"></div>'.join(
    f'<div class="story-step"><div class="story-name">{name}</div>'
    f'<div class="story-desc">{stream_words(text)}</div></div>'
    for name, text in CARDS
)

st.markdown(
    '<div class="intro">'
    '<div class="hero"><div class="hero-title">Vantage Vision</div>'
    '<div class="hero-sub">AI-powered visual search, refined</div></div>'
    '<div class="scroll-cue"></div>'
    '<a class="skip-link" href="#start" target="_self"> &darr;</a>'
    '</div>'
    f'{story}'
    '<div id="start"></div>',
    unsafe_allow_html=True,
)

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
                        <strong>{html.escape(Path(res['image_path']).name.split('_', 1)[-1])}</strong><br>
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