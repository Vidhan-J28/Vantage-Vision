import base64
import html
import io
import json
import tempfile
from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps
from ultralytics.utils import ASSETS

from src.clip_search import (
    CLIPEmbedder,
    remove_negated_classes,
)
from src.config import load_config
from src.inference import YOLOv11Inference
from src.utils import get_class_freq, matches_classes

try:
    APP_CONFIG = load_config()
except FileNotFoundError:
    APP_CONFIG = {}

MODEL_DEFAULT = APP_CONFIG.get("model", {}).get("yolo", "yolo11m.pt")
GRID_DEFAULT = APP_CONFIG.get("app", {}).get("default_grid", 4)
SHOW_BOXES_DEFAULT = APP_CONFIG.get("app", {}).get("show_boxes", False)
HIGHLIGHT_DEFAULT = APP_CONFIG.get("app", {}).get("highlight_matches", True)
SEARCH_MODE_DEFAULT = APP_CONFIG.get("app", {}).get(
    "search_mode", "Atleast one of the selected ones"
)
CONF_THRESHOLD = APP_CONFIG.get("model", {}).get("conf_threshold", 0.3)
CLIP_CONFIG = APP_CONFIG.get("clip", {})
CLIP_MODEL = CLIP_CONFIG.get("model", "ViT-B-32")
CLIP_PRETRAINED = CLIP_CONFIG.get("pretrained", "laion2b_s34b_b79k")
CLIP_DEVICE = CLIP_CONFIG.get("device", "auto")


@st.cache_resource(show_spinner=False)
def get_clip_embedder(model_name, pretrained, device):
    return CLIPEmbedder(model_name=model_name, pretrained=pretrained, device=device)


@st.cache_data
def load_image(path):
    # Keep display coordinates aligned with the orientation used for detection.
    with Image.open(path) as source:
        img = ImageOps.exif_transpose(source)
        original_size = img.size
        img.thumbnail((900, 900))
        return img, original_size


ASSET_DIR = Path(__file__).resolve().parent / "assets"
FONT_DIR = ASSET_DIR / "fonts"


@st.cache_data
def font_styles():
    rules = []
    for family, filename, weights in (
        ("DM Sans", "DMSans.ttf", "100 1000"),
        ("Lora", "Lora.ttf", "400 700"),
    ):
        data = base64.b64encode((FONT_DIR / filename).read_bytes()).decode("ascii")
        rules.append(
            f"@font-face {{font-family:'{family}';font-weight:{weights};font-display:swap;"
            f"src:url(data:font/ttf;base64,{data}) format('truetype');}}"
        )
    return "<style>" + "".join(rules) + "</style>"


@st.cache_resource
def get_font():
    font = ImageFont.truetype(str(FONT_DIR / "DMSans.ttf"), 18)
    font.set_variation_by_axes([18, 600])
    return font


def init_session_state():
    session_defaults = {
        "metadata": None,
        "unique_classes": [],
        "freq_classes": {},
        "search_param": {"mode": SEARCH_MODE_DEFAULT, "selected_ones": [], "maxcnt": {}},
        "results": [],
        "show_boxes": SHOW_BOXES_DEFAULT,
        "grid": GRID_DEFAULT,
        "highlight_matches": HIGHLIGHT_DEFAULT,
    }

    for key, value in session_defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()

st.set_page_config(page_title="Vantage Vision", page_icon="✨", layout="wide")
CARDS = [
    (
        "Analyze",
        "Upload your images or a whole folder. YOLOv11 scans every photo and detects its objects, with no manual tagging.",
    ),
    (
        "Detect",
        "Detected objects and their counts are kept for your current session, ready to search right away.",
    ),
    ("Search", "Describe a scene or search by detected object classes."),
    (
        "Review",
        "Browse results in a resizable grid with optional bounding boxes and highlighted matches.",
    ),
]


st.html(font_styles())
styles = (ASSET_DIR / "styles.css").read_text(encoding="utf-8")
st.markdown(f"<style>\n{styles}</style>", unsafe_allow_html=True)


FEATURE_PATHS = {
    "Analyze": "M5 13V7Q5 5 7 5H13 M23 5H29Q31 5 31 7V13 M31 23V29Q31 31 29 31H23 M13 31H7Q5 31 5 29V23 M3 18H33",
    "Detect": "M4 6H23V24H4Z M16 15H32V30H16Z",
    "Search": "M26 15A11 11 0 1 1 4 15A11 11 0 1 1 26 15 M23 23L32 32",
    "Review": "M4 5H15V16H4Z M21 5H32V16H21Z M4 22H15V31H4Z M21 22H32V31H21Z",
}


def feature_icon(name):
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 36 36" fill="none" '
        'stroke="#526034" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        f'<path d="{FEATURE_PATHS[name]}"/></svg>'
    )
    data = base64.b64encode(svg.encode()).decode("ascii")
    return f'<img class="feature-icon" alt="" src="data:image/svg+xml;base64,{data}">'


def ink_text(text, heading=False):
    words = text.split()
    parts = []
    for i, word in enumerate(words):
        delay = 0 if heading else 0.16 + 0.34 * i / max(1, len(words) - 1)
        label = html.escape(word)
        letters = "".join(f"<span>{html.escape(char)}</span>" for char in word)
        parts.append(
            f'<span class="ink-word" style="--delay:{delay:.3f}">'
            f'<span class="printed">{label}</span>'
            f'<span class="outline" aria-hidden="true">{letters}</span></span>'
        )
    return " ".join(parts)


layers = "".join(
    '<div class="layer"><div class="layer-body">'
    f"{feature_icon(name)}"
    f'<div class="story-name">{ink_text(name, heading=True)}</div>'
    f'<div class="story-desc">{ink_text(text)}</div></div></div>'
    for name, text in CARDS
)
rings = "".join(
    f'<i style="--start:{start}%;--end:{start + 60}%"></i>' for start in range(-60, 111, 10)
)
story = (
    f'<div class="stage-wrap"><div class="stage">{layers}'
    f'<div class="tunnel" aria-hidden="true">{rings}</div></div></div>'
)

st.html(
    '<div class="intro">'
    '<div class="hero"><div class="hero-title">Vantage Vision</div>'
    '<div class="hero-sub">Search your photos by scene or object.</div></div>'
    '<a class="down-arrow" href="#story" target="_self" aria-label="Scroll down"></a>'
    "</div>"
    f'<div id="story"></div>{story}'
)


@st.cache_data
def example_photo():
    # YOLO11n detections on the 810 x 1080 Ultralytics sample, confidence >= 0.65.
    boxes = [
        ("bus", 4, 229, 796, 728),
        ("person", 47, 400, 239, 904),
        ("person", 223, 409, 344, 860),
        ("person", 671, 395, 809, 879),
    ]
    overlay = "".join(
        f'<div class="box" style="left:{x / 810:.3%};top:{y / 1080:.3%};'
        f'width:{(x2 - x) / 810:.3%};height:{(y2 - y) / 1080:.3%}"><span>{label}</span></div>'
        for label, x, y, x2, y2 in boxes
    )
    return base64.b64encode((ASSETS / "bus.jpg").read_bytes()).decode("ascii"), overlay


if (ASSETS / "bus.jpg").is_file():
    with st.container(key="example"):
        photo, explanation = st.columns([2, 3], vertical_alignment="center", gap="large")
        with explanation:
            st.subheader("One photo, two searches")
            focus = st.segmented_control(
                "Example prompt",
                ["Scene", "Background"],
                default="Scene",
                label_visibility="collapsed",
            )
            detail = focus == "Background"
            prompt = (
                "Tall buildings and balconies in the background"
                if detail
                else "People standing beside a bus on a city street"
            )
            st.markdown(f'<div class="example-prompt">“{prompt}”</div>', unsafe_allow_html=True)
            st.write(
                "Look at the railings above the bus. CLIP can match those details even when "
                "the detector has no label for a balcony. The zoom illustrates the prompt."
                if detail
                else "YOLO detected one bus and three people. Search by those classes for exact "
                "filters, or describe the whole scene to CLIP."
            )
            st.caption("Example photo from Ultralytics · YOLO11n")
        with photo:
            sample, overlay = example_photo()
            st.markdown(
                f'<div class="sample-photo {"detail" if detail else ""}">'
                f'<img alt="People beside a blue bus below apartment balconies" '
                f'src="data:image/jpeg;base64,{sample}">{overlay}</div>',
                unsafe_allow_html=True,
            )

st.markdown(
    '<nav id="start" class="workspace-nav" aria-label="Image search steps">'
    '<a href="#step-01" target="_self">Image library</a>'
    '<a href="#step-02" target="_self">Discover</a>'
    '<a href="#step-03" target="_self">Results</a></nav>',
    unsafe_allow_html=True,
)


def section_title(step, title):
    st.markdown(
        f'<div class="section-title" id="step-{step}">'
        f'<span class="name" role="heading" aria-level="2">{title}</span></div>',
        unsafe_allow_html=True,
    )


with st.container(key="library"):
    section_title("01", "Image library")
    upload_mode = st.radio(
        "Upload", ("Images", "A folder"), horizontal=True, label_visibility="collapsed"
    )
    files = st.file_uploader(
        "Choose your images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True if upload_mode == "Images" else "directory",
    )

    if st.button("Start Inferencing"):
        if files:
            try:
                with st.spinner("Detecting objects..."):
                    tmp = tempfile.TemporaryDirectory()
                    for i, file in enumerate(files):
                        name = Path(file.name)
                        target = Path(tmp.name) / f"{i}_{name.stem}{name.suffix.lower()}"
                        target.write_bytes(file.getvalue())

                    all_data = YOLOv11Inference(MODEL_DEFAULT).analyze_dir(tmp.name)

                    st.session_state.upload_dir = tmp
                    st.session_state.metadata = all_data
                    st.session_state.pop("clip_index", None)
                    st.session_state.results = []
                    st.session_state.unique_classes, st.session_state.freq_classes = get_class_freq(
                        all_data
                    )
                    if not all_data:
                        st.warning("No images could be analyzed. Try another upload.")
            except Exception as e:
                st.error(f"Error occurred: {e}")
        else:
            st.warning("Please upload at least one image")


def clear_search_results():
    st.session_state.results = []


if st.session_state.metadata:
    with st.container(key="discover"):
        section_title("02", "Discover")
        metadata = st.session_state.metadata
        st.markdown(
            f'<div class="summary"><span><b>{len(metadata)}</b> Images analyzed</span>'
            f"<span><b>{sum(item['total_obj'] for item in metadata)}</b> Objects detected</span>"
            f"<span><b>{len(st.session_state.unique_classes)}</b> Classes</span></div>",
            unsafe_allow_html=True,
        )
        search_type = st.radio(
            "Search by",
            ("CLIP search", "Object classes"),
            horizontal=True,
            label_visibility="collapsed",
            on_change=clear_search_results,
        )
        params = st.session_state.search_param
        semantic_query = clip_query = ""
        excluded_classes = []
        if search_type == "CLIP search":
            params["selected_ones"] = []
            semantic_query = st.text_input(
                "Image description",
                placeholder="Describe a scene or background, e.g. balconies above a blue bus",
                label_visibility="collapsed",
                help="CLIP compares the full scene and close-ups. Mention the background to give details more weight. Object exclusions use YOLO detections.",
            )
            clip_query, excluded_classes = remove_negated_classes(
                semantic_query.strip(), st.session_state.unique_classes
            )
            total_images = len(st.session_state.metadata)
            max_results = total_images
            if clip_query and total_images > 1:
                max_results = st.slider(
                    "Maximum ranked results", 1, total_images, min(100, total_images)
                )

        else:
            selected = st.multiselect(
                "Detected classes",
                options=st.session_state.unique_classes,
                placeholder="Select detected objects"
                if st.session_state.unique_classes
                else "No objects detected",
                disabled=not st.session_state.unique_classes,
                label_visibility="collapsed",
            )
            params["selected_ones"] = selected
            if len(selected) > 1:
                params["mode"] = st.radio(
                    "Match",
                    ("Atleast one of the selected ones", "All of the selected ones"),
                    format_func=lambda mode: "Any selected class"
                    if mode.startswith("Atleast")
                    else "All selected classes",
                    horizontal=True,
                    label_visibility="collapsed",
                )
            if selected:
                with st.expander("Maximum counts per image"):
                    for start in range(0, len(selected), 2):
                        columns = st.columns(2)
                        for column, cls in zip(columns, selected[start : start + 2]):
                            params["maxcnt"][cls] = column.selectbox(
                                cls,
                                options=["None"] + st.session_state.freq_classes[cls],
                                format_func=lambda value: "No limit"
                                if value == "None"
                                else str(value),
                            )

        if st.button("Find Images", type="primary"):
            if not semantic_query.strip() and not st.session_state.search_param["selected_ones"]:
                st.warning(
                    "Enter a description."
                    if search_type == "CLIP search"
                    else "Select at least one object class."
                )
            else:
                try:
                    clip_scores = None
                    if excluded_classes:
                        st.info(
                            "Excluding images with detected: "
                            + ", ".join(excluded_classes)
                            + (f". CLIP will search for: {clip_query}" if clip_query else ".")
                        )

                    if clip_query:
                        with st.spinner("Comparing your prompt with scenes and image details..."):
                            clip_embedder = get_clip_embedder(
                                CLIP_MODEL, CLIP_PRETRAINED, CLIP_DEVICE
                            )
                            if "clip_index" not in st.session_state:
                                paths = [item["image_path"] for item in metadata]
                                st.session_state.clip_index = clip_embedder.encode_images(paths)
                            clip_scores = clip_embedder.search(
                                st.session_state.clip_index, clip_query
                            )

                    result = []
                    for image_id, item in enumerate(metadata):
                        if not matches_classes(item["class_counts"], params, excluded_classes):
                            continue
                        if clip_scores is not None:
                            item = {**item, "_clip_score": clip_scores[image_id]}
                        result.append(item)

                    if clip_scores is not None:
                        result.sort(key=lambda item: item["_clip_score"], reverse=True)
                        result = result[:max_results]
                    st.session_state.results = result
                    if not result:
                        st.info("No images matched. Try adjusting your search.")
                except Exception as e:
                    st.error(f"Search failed: {e}")

else:
    with st.container(key="preview"):
        section_title("02", "Discover")
        st.markdown(
            '<p class="waiting">Analyze your images to search by description or object class.</p>',
            unsafe_allow_html=True,
        )

if st.session_state.results:
    with st.container(key="gallery"):
        results = st.session_state.results
        section_title("03", "Search results")
        st.caption(f"{len(results)} of {len(metadata)} images · {search_type}")

        with st.expander("View Options", expanded=False):
            cols = st.columns(3)
            with cols[0]:
                st.session_state.show_boxes = st.checkbox(
                    "Show boxes", value=st.session_state.show_boxes
                )

            with cols[1]:
                st.session_state.grid = st.slider(
                    "Columns", min_value=2, max_value=6, value=st.session_state.grid
                )

            with cols[2]:
                st.session_state.highlight_matches = st.checkbox(
                    "Selected classes only",
                    value=st.session_state.highlight_matches,
                    disabled=not params["selected_ones"],
                )

        grid_cols = st.columns(st.session_state.grid)
        col_index = 0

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
                                color = "#d4eb83"

                            elif (
                                not st.session_state.highlight_matches
                                or not params["selected_ones"]
                            ):
                                color = "#ffe3ac"

                            else:
                                continue

                            draw.rounded_rectangle(bbox, radius=10, outline=color, width=thickness)

                            label = f"{cls} {det['confidence']:.2f}"

                            text_box = draw.textbbox((0, 0), label, font=font)

                            text_w = text_box[2] - text_box[0]
                            text_h = text_box[3] - text_box[1]

                            label_patch = Image.new("RGBA", (text_w + 8, text_h + 4), color)
                            label_draw = ImageDraw.Draw(label_patch)
                            label_draw.text(
                                (4 - text_box[0], 2 - text_box[1]), label, fill="black", font=font
                            )

                            img.paste(label_patch, (int(bbox[0]), int(bbox[1])), label_patch)

                    img = img.convert("RGB")

                    data_items = [
                        f"{k} : {v} "
                        for k, v in res["class_counts"].items()
                        if k in st.session_state.search_param["selected_ones"]
                    ]
                    if "_clip_score" in res:
                        data_items.append(f"Similarity {res['_clip_score']:.3f}")

                    buffer = io.BytesIO()
                    img.save(buffer, format="PNG")
                    img_b64 = base64.b64encode(buffer.getvalue()).decode()

                    st.markdown(
                        f"""
                        <div class="image-card">
                        <div class="image-container">
                            <img alt="{html.escape(Path(res["image_path"]).name.split("_", 1)[-1])}" src="data:image/png;base64,{img_b64}">
                        </div>
                        <div class="meta-overlay">
                            <strong>{html.escape(Path(res["image_path"]).name.split("_", 1)[-1])}</strong>
                            {", ".join(data_items) if data_items else "Image match"}
                        </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                except Exception as e:
                    st.error(f"Error displaying {res['image_path']} : {str(e)}")

            col_index = (col_index + 1) % st.session_state.grid

        with st.expander("Export Options"):
            st.download_button(
                label="Download Results (JSON)",
                data=json.dumps(results, indent=2),
                file_name="search_results.json",
                mime="application/json",
            )
else:
    with st.container(key="results_preview"):
        section_title("03", "Search results")
        st.markdown(
            '<p class="waiting">Matching images will appear here after you run a search.</p>',
            unsafe_allow_html=True,
        )
