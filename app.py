import base64
import hashlib
import html
import io
import json
from importlib.util import find_spec
from functools import partial
import os
import secrets
import tempfile
from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from ultralytics.utils import ASSETS

from src.clip_search import CLIPEmbedder
from src.config import load_config
from src.evidence import match_notice
from src.exports import original_photos, photo_name, result_json
from src.hybrid import parse_rules, prioritize_counts, requested_objects
from src.inference import YOLOv11Inference, coco_labels
from src.library import PhotoIndex, detect_changes, prepare_uploads
from src.local_store import check_pending, index_path, read_index, save_index, scan_folder
from src.photos import PHOTO_TYPES, open_photo
from src.progress import photo_progress
from src.utils import get_class_freq, matches_classes
from src.verification import check_first, verdict_message
from src.vlm import FOLDER as VERIFIER_FOLDER, Verifier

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
RESULT_BATCH_SIZE = 20
UPLOAD_TYPES = [suffix[1:] for suffix in PHOTO_TYPES]
DETECTION_SETTINGS = (MODEL_DEFAULT, CONF_THRESHOLD)
INDEX_SETTINGS = (CLIP_MODEL, CLIP_PRETRAINED, CLIP_DEVICE, "five-views-72-v1")


@st.cache_resource(
    show_spinner="Loading the search model… The first search can take a while. Your search will start automatically.",
    show_time=True,
)
def get_five_view_embedder(model_name, pretrained, device):
    return CLIPEmbedder(model_name=model_name, pretrained=pretrained, device=device)


@st.cache_resource(show_spinner=False)
def get_verifier(device):
    return Verifier(device)


@st.cache_data(scope="session", max_entries=100)
def load_image(path, content_key=None):
    # Keep display coordinates aligned with the orientation used for detection.
    img = open_photo(path)
    original_size = img.size
    img.thumbnail((900, 900))
    return img, original_size


def preview_image(path):
    key = None
    if local_path:
        resolved = Path(path).resolve(strict=True)
        if not resolved.is_relative_to(local_folder):
            raise ValueError("Photo moved outside the library.")
        stat = resolved.stat()
        key = (stat.st_size, stat.st_mtime_ns)
    return load_image(path, key)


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
        "visible_results": RESULT_BATCH_SIZE,
        "search_number": 0,
        "show_boxes": SHOW_BOXES_DEFAULT,
        "grid": GRID_DEFAULT,
        "highlight_matches": HIGHLIGHT_DEFAULT,
    }

    for key, value in session_defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()

st.set_page_config(page_title="Vantage Vision", page_icon="✨", layout="wide")
local_folder = os.environ.get("VV_LOCAL_FOLDER")
local_code = os.environ.get("VV_LOCAL_CODE")
local_path = None
if local_folder:
    if not local_code or st.get_option("server.address") != "127.0.0.1":
        st.error("Use the local library launcher on this computer.")
        st.stop()
    if not st.session_state.get("local_access"):
        st.title("Open local library")
        with st.form("unlock", clear_on_submit=True):
            code = st.text_input("Library code from the launch terminal", type="password")
            if st.form_submit_button("Unlock"):
                if secrets.compare_digest(code.encode(), local_code.encode()):
                    st.session_state.local_access = True
                    st.rerun()
                else:
                    st.error("Incorrect library code.")
        st.stop()
    local_folder = Path(local_folder)
    local_path = index_path(local_folder)
CARDS = [
    (
        "Analyze",
        "Upload your images or a whole folder. YOLOv11 scans every photo and detects its objects, with no manual tagging.",
    ),
    (
        "Detect",
        "Detected objects and their counts are kept for your current session, ready to search right away.",
    ),
    ("Search", "Describe a scene, choose a reference photo or search by detected objects."),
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
    '<div class="hero-sub">Search by description, object or similar photo.</div></div>'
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


def scroll_to_results(panel, card_count=0):
    # Streamlit streams cards one by one. Start as soon as the gallery has
    # space to scroll, without waiting for the entire page of photos.
    st.html(
        f"<script>/* search {st.session_state.search_number} */"
        f"(() => {{ const panel = '.st-key-{panel}'; const expected = {card_count};"
        """
        const deadline = performance.now() + 3000;
        function jump() {
            const section = document.querySelector(panel);
            const heading = section?.querySelector('#step-03');
            const growing = section && section.offsetHeight < window.innerHeight &&
                section.querySelectorAll('.image-card').length < expected;
            if ((!heading || growing) && performance.now() < deadline) {
                requestAnimationFrame(jump);
                return;
            }
            heading?.scrollIntoView({block: 'start'});
        }
        requestAnimationFrame(jump);
        })();</script>
        """,
        unsafe_allow_javascript=True,
    )


with st.container(key="library"):
    section_title("01", "Image library")
    if local_path:
        st.text(str(local_folder))
        st.caption("Scan this folder and its subfolders. Detections and search vectors are saved on this computer.")
        if local_path.exists():
            with st.expander("Manage saved index"):
                st.text(str(local_path))
                st.caption("Deleting the index leaves your original photos untouched.")
                if st.button("Delete saved index"):
                    local_path.unlink(missing_ok=True)
                    load_image.clear()
                    for key in ("metadata", "results", "photo_keys", "photo_index",
                                "unique_classes", "freq_classes", "detection_settings", "search_param"):
                        st.session_state.pop(key, None)
                    st.rerun()
        analyze = st.button("Open or refresh library")
    else:
        upload_mode = st.radio(
            "Upload", ("Images", "A folder"), horizontal=True, label_visibility="collapsed"
        )
        if upload_mode == "A folder":
            script = (ASSET_DIR / "folder_upload.js").read_text(encoding="utf-8")
            script = script.replace("PHOTO_EXTENSIONS", json.dumps(list(PHOTO_TYPES)))
            st.html(f"<script>{script}</script>", unsafe_allow_javascript=True)
        files = st.file_uploader(
            "Choose your images",
            type=UPLOAD_TYPES,
            accept_multiple_files=True if upload_mode == "Images" else "directory",
        )
        st.caption("Keep all photos you want to search selected. Unchanged photos reuse this session’s analysis.")
        analyze = st.button("Start Inferencing")
    if analyze:
        if local_path or files:
            try:
                if local_path:
                    tmp = None
                    entries = scan_folder(local_folder, photo_progress)
                    previous, cached = read_index(local_path, DETECTION_SETTINGS, INDEX_SETTINGS)
                else:
                    tmp = tempfile.TemporaryDirectory()
                    with photo_progress("Checking file contents", len(files)) as progress:
                        entries = prepare_uploads(files, Path(tmp.name), progress)
                    previous = {}
                    if st.session_state.get("detection_settings") == DETECTION_SETTINGS:
                        previous = dict(zip(st.session_state.photo_keys, st.session_state.metadata))
                    cached = st.session_state.get("photo_index", PhotoIndex(INDEX_SETTINGS))

                def make_detector():
                    with st.spinner("Loading the detector..."):
                        return YOLOv11Inference(MODEL_DEFAULT)

                keys, all_data, checked = detect_changes(entries, previous, make_detector, photo_progress)
                retained = cached.retain(keys, INDEX_SETTINGS)
                classes, frequencies = get_class_freq(all_data)
                if local_path and all_data and (checked or set(keys) != set(previous)):
                    save_index(local_path, DETECTION_SETTINGS, keys, all_data, retained)
                st.session_state.update(
                    upload_dir=tmp, metadata=all_data, photo_keys=keys, photo_index=retained,
                    detection_settings=DETECTION_SETTINGS, results=[], empty_message="",
                    unique_classes=classes, freq_classes=frequencies,
                )
                st.session_state.pop("clip_index", None)
                if not all_data:
                    st.warning("No images could be analyzed. Try another upload.")
                else:
                    st.caption(
                        f"{checked:,} unique files sent to the detector · "
                        f"{len(keys) - len(set(keys)):,} duplicate copies · "
                        f"{len(set(keys) & previous.keys()):,} reused"
                    )
                    if len(keys) < len(entries):
                        st.warning(f"Skipped {len(entries) - len(keys):,} unreadable files.")
            except Exception as e:
                st.error(f"Error occurred: {e}")
        else:
            st.warning("Please upload at least one image")


def clear_search_results():
    st.session_state.results = []
    st.session_state.empty_message = ""


def show_more_results():
    st.session_state.visible_results += RESULT_BATCH_SIZE


def set_photo_selection(keys, selected):
    for key in keys:
        st.session_state[key] = selected


jump_to_results = False
if st.session_state.metadata:
    with st.container(key="discover"):
        section_title("02", "Discover")
        metadata = st.session_state.metadata
        # Older sessions predate content keys. Rebuild their index on first use.
        if "photo_keys" not in st.session_state:
            st.session_state.photo_keys = [
                hashlib.sha256(Path(item["image_path"]).read_bytes()).digest()
                for item in metadata
            ]
            st.session_state.pop("clip_index", None)
        st.markdown(
            f'<div class="summary"><span><b>{len(metadata)}</b> Images analyzed</span>'
            f"<span><b>{sum(item['total_obj'] for item in metadata)}</b> Objects detected</span>"
            f"<span><b>{len(st.session_state.unique_classes)}</b> Classes</span></div>",
            unsafe_allow_html=True,
        )
        search_type = st.radio(
            "Search by",
            ("CLIP search", "Object classes", "Similar photos"),
            horizontal=True,
            label_visibility="collapsed",
            on_change=clear_search_results,
        )
        params = st.session_state.search_param
        semantic_query = clip_query = ""
        excluded_classes = []
        active_rules = []
        preferred_counts = []
        verify_description = False
        visual = search_type == "Similar photos"
        reference_key = reference_bytes = None
        hide_copies = False
        if search_type == "CLIP search":
            params["selected_ones"] = []
            semantic_query = st.text_input(
                "Image description",
                placeholder="Try a beach at sunset with two people and no cars",
                label_visibility="collapsed",
                on_change=clear_search_results,
                help="Try 'more than 5 people', 'at least 3 dogs' or 'with a bus'. 'No cars' excludes detected cars.",
            )
            labels = set(st.session_state.unique_classes)
            if MODEL_DEFAULT == "yolo11n.pt":
                labels.update(coco_labels())
            clip_query, excluded_classes, rules = parse_rules(semantic_query, labels)
            if rules:
                strict = st.checkbox(
                    "Require detected objects and counts",
                    value=False,
                    on_change=clear_search_results,
                    help="Keep only photos that meet every listed rule. CLIP still ranks the matches.",
                )
                if strict:
                    active_rules = rules
                counts = [r for r in rules if r.explicit_count]
                if counts and not strict and st.checkbox(
                    "Show matching counts first", value=True, on_change=clear_search_results,
                    help="Keep other photos below the count matches. Turn off for similarity order.",
                ):
                    preferred_counts = counts
                st.caption(("Required detections · " if strict else "Recognized rules · ")
                           + " · ".join(map(str, rules)))
                if strict or preferred_counts:
                    st.caption("Counts cover the entire photo. The detector can miss objects.")
            if excluded_classes:
                excluded_names = ", ".join("people" if label == "person" else label for label in excluded_classes)
                st.caption(f"Hide photos where the detector found {excluded_names}. It can miss small or partly hidden objects.")
            if ((clip_query or not excluded_classes) and (VERIFIER_FOLDER / "model.safetensors").is_file()
                    and find_spec("transformers") is not None):
                verify_description = st.checkbox(
                    "Show a match rating for the first photo",
                    value=False, on_change=clear_search_results,
                    help="Experimental. A second AI model checks your description against the first "
                         "photo. Loading it for the first time may take a while.",
                )
                st.caption("Only the first photo gets a rating. The order stays the same, "
                           "and a better match may appear below it.")

        elif visual:
            params["selected_ones"] = []
            st.caption("Find similar subjects and scenes. This search doesn’t verify anyone’s identity.")
            source = st.radio(
                "Reference photo", ("Upload a reference", "Choose from library"),
                horizontal=True, on_change=clear_search_results,
            )
            try:
                if source == "Upload a reference":
                    upload = st.file_uploader(
                        "Choose a reference photo", type=UPLOAD_TYPES,
                        key="visual_upload", on_change=clear_search_results,
                    )
                    if upload is not None:
                        reference_bytes = upload.getvalue()
                else:
                    def reference_name(i):
                        path = Path(metadata[i]["image_path"])
                        name = path.relative_to(local_folder) if local_path else photo_name(path, False)
                        return f"{i + 1} · {name}"

                    choice = st.selectbox(
                        "Reference from your library", range(len(metadata)), index=None,
                        format_func=reference_name, placeholder="Search filenames",
                        on_change=clear_search_results,
                    )
                    if choice is not None:
                        photo = Path(metadata[choice]["image_path"]).resolve(strict=True)
                        if local_path and not photo.is_relative_to(local_folder):
                            raise ValueError("Photo moved outside the library.")
                        reference_bytes = photo.read_bytes()
                if reference_bytes is not None:
                    with Image.open(io.BytesIO(reference_bytes)) as original:
                        preview = CLIPEmbedder.prepare_image(original)
                    preview.thumbnail((320, 240))
                    st.image(preview, caption="Reference photo")
                    digest = hashlib.sha256(reference_bytes).digest()
                    if source == "Choose from library":
                        known = st.session_state.photo_keys[choice]
                        if isinstance(known, bytes) and known != digest:
                            raise ValueError("Photo changed since the last scan.")
                        digest = known
                    reference_key = digest
            except (OSError, ValueError, Image.DecompressionBombError):
                st.error("Unable to use this photo. Choose another image or refresh your library.")
            hide_copies = st.checkbox(
                "Hide the reference and exact copies", value=True, on_change=clear_search_results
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
            if visual and reference_key is None:
                st.warning("Choose a reference photo first.")
            elif not visual and not semantic_query.strip() and not params["selected_ones"]:
                st.warning(
                    "Enter a description."
                    if search_type == "CLIP search"
                    else "Select at least one object class."
                )
            else:
                try:
                    clip_scores = None
                    if clip_query or visual:
                        if local_path and not local_folder.is_dir():
                            raise ValueError("Reconnect the photo folder and refresh the library.")
                        clip_embedder = get_five_view_embedder(
                            CLIP_MODEL, CLIP_PRETRAINED, CLIP_DEVICE
                        )
                        keys = st.session_state.photo_keys
                        cached = st.session_state.get("photo_index", PhotoIndex(INDEX_SETTINGS))
                        index = cached.retain(keys, INDEX_SETTINGS)
                        if local_path and len(index.keys) < len(set(keys)):
                            check_pending(local_folder, keys, metadata, index)
                        updated = index.extend(keys, metadata, clip_embedder, photo_progress)
                        if local_path and updated is not index:
                            save_index(local_path, DETECTION_SETTINGS, keys, metadata, updated)
                        st.session_state.photo_index = updated
                        with st.spinner(f"Searching {len(metadata):,} indexed photos..."):
                            if visual:
                                def encode_external():
                                    with Image.open(io.BytesIO(reference_bytes)) as source_image:
                                        return clip_embedder.encode_reference(source_image)

                                clip_scores = updated.similar(keys, reference_key, encode_external)
                            else:
                                clip_scores = updated.search(keys, clip_embedder, clip_query)

                    result = []
                    for image_id, item in enumerate(metadata):
                        if hide_copies and keys[image_id] == reference_key:
                            continue
                        if not matches_classes(item["class_counts"], params, excluded_classes):
                            continue
                        if active_rules and not all(rule.matches(item["class_counts"]) for rule in active_rules):
                            continue
                        if clip_scores is not None:
                            item = {**item, "_clip_score": clip_scores[image_id]}
                        result.append(item)

                    if clip_scores is not None:
                        result.sort(key=lambda item: item["_clip_score"], reverse=True)
                    st.session_state.count_matches = None
                    if preferred_counts:
                        result, st.session_state.count_matches = prioritize_counts(result, preferred_counts)
                    st.session_state.match_notice = ""
                    st.session_state.verdict = ""
                    if clip_query and st.session_state.count_matches != 0:
                        objects = requested_objects(clip_query, labels, rules)
                        st.session_state.match_notice = match_notice(result, objects, preview_image)
                        if verify_description and result:
                            try:
                                root = local_folder if local_path else Path(st.session_state.upload_dir.name).resolve()
                                first_key = next(key for key, row in zip(keys, metadata, strict=True)
                                                 if row["image_path"] == result[0]["image_path"])
                                with st.spinner("Rating the first photo… The first check can take a while.", show_time=True):
                                    st.session_state.verdict = check_first(
                                        semantic_query.strip(), result[0], root, first_key,
                                        partial(get_verifier, clip_embedder.device),
                                    )
                            except Exception:
                                # Optional dependencies or insufficient VRAM must never hide results.
                                st.session_state.verdict = "unavailable"
                    st.session_state.results = result
                    st.session_state.search_number += 1
                    st.session_state.visible_results = RESULT_BATCH_SIZE
                    jump_to_results = True
                    st.session_state.empty_message = ""
                    if not result:
                        st.session_state.empty_message = (
                            "Only exact copies were found. Uncheck the copy filter to include them."
                            if hide_copies else
                            "No photos met all detection rules. Turn off the strict filter to see visual matches."
                            if active_rules else "No images matched. Try adjusting your search."
                        )
                except Exception as e:
                    st.error(f"Search failed: {e}")

else:
    with st.container(key="preview"):
        section_title("02", "Discover")
        st.markdown(
            '<p class="waiting">Analyze your images to search by description, object or reference photo.</p>',
            unsafe_allow_html=True,
        )

if st.session_state.results:
    with st.container(key="gallery"):
        results = st.session_state.results
        section_title("03", "Search results")
        shown = min(st.session_state.visible_results, len(results))
        if jump_to_results:
            scroll_to_results("gallery", shown)
        st.caption(f"Showing {shown:,} of {len(results):,} results · {search_type}")
        if excluded_classes and not clip_query:
            st.caption("Shown in library order. The detector can miss people or objects, so check the photos before downloading.")
        notice = st.session_state.get("match_notice", "")
        message = verdict_message(st.session_state.get("verdict"), bool(notice))
        if message:
            st.info(message)
            if notice:
                st.caption(notice)
        elif notice:
            st.info(notice)
        elif clip_query and not preferred_counts:
            st.caption("Sorted by visual similarity. If the first photo misses a detail, check the next few.")
        if preferred_counts:
            matches = st.session_state.count_matches
            if matches:
                st.caption(f"Photos matching detected counts appear first ({matches:,} of {len(results):,}). "
                           "Each group is ordered by visual similarity.")
            else:
                st.info("No photos met the requested counts according to the detector. "
                        "Here are the closest visual matches.")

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

        selection_keys = [f"pick_{st.session_state.search_number}_{i}" for i in range(shown)]
        selected = [Path(row["image_path"]) for key, row in zip(selection_keys, results)
                    if st.session_state.get(key, False)]
        is_local = local_path is not None
        pick, clear, download = st.columns([1, 1, 2])
        pick.button("Select shown", on_click=set_photo_selection, args=(selection_keys, True))
        clear.button("Clear selection", on_click=set_photo_selection,
                     args=(selection_keys, False), disabled=not selected)
        if selected:
            root = local_folder if is_local else Path(st.session_state.upload_dir.name).resolve()
            single = len(selected) == 1
            download.download_button(
                "Download original" if single else f"Download {len(selected):,} originals (ZIP)",
                data=partial(original_photos, tuple(selected), root, is_local),
                file_name=photo_name(selected[0], is_local) if single else "vantage-photos.zip",
                mime=PHOTO_TYPES[selected[0].suffix.lower()]
                if single else "application/zip",
                on_click="ignore",
            )
            st.caption("Original files include embedded metadata such as location, without drawn boxes.")
        else:
            download.caption("Select photos below to download the originals.")

        grid_cols = st.columns(st.session_state.grid)
        col_index = 0

        for choice_key, res in zip(selection_keys, results):
            with grid_cols[col_index]:
                try:
                    photo = Path(res["image_path"])
                    if local_path:
                        name = str(photo.resolve().relative_to(local_folder))
                    else:
                        name = photo_name(photo, False)
                    img, original_size = preview_image(res["image_path"])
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
                    for label in dict.fromkeys(rule.label for rule in active_rules or preferred_counts):
                        data_items.append(f"{label} detected: {res['class_counts'].get(label, 0)}")
                    if "_clip_score" in res:
                        data_items.append(f"Similarity {res['_clip_score']:.3f}")

                    buffer = io.BytesIO()
                    img.save(buffer, format="PNG")
                    img_b64 = base64.b64encode(buffer.getvalue()).decode()

                    st.markdown(
                        f"""
                        <div class="image-card">
                        <div class="image-container">
                            <img alt="{html.escape(name)}" src="data:image/png;base64,{img_b64}">
                        </div>
                        <div class="meta-overlay">
                            <strong>{html.escape(name)}</strong>
                            {", ".join(data_items) if data_items else "Image match"}
                        </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.checkbox("Select", key=choice_key)

                except Exception as e:
                    st.error(f"Error displaying {res['image_path']} : {str(e)}")

            col_index = (col_index + 1) % st.session_state.grid

        if shown < len(results):
            next_count = min(RESULT_BATCH_SIZE, len(results) - shown)
            st.button(f"Show {next_count} more ↓", on_click=show_more_results, key="show_more")

        with st.expander("Advanced · Export analysis"):
            st.caption(f"Filenames and analysis for all {len(results):,} results, including hidden rows. No photos.")
            st.download_button(
                label="Download analysis (JSON)",
                data=partial(result_json, results, is_local),
                file_name="search_results.json",
                mime="application/json",
                on_click="ignore",
            )
else:
    with st.container(key="results_preview"):
        section_title("03", "Search results")
        if st.session_state.metadata and st.session_state.get("empty_message"):
            st.info(st.session_state.empty_message)
        else:
            st.markdown(
                '<p class="waiting">Matching images will appear here after you run a search.</p>',
                unsafe_allow_html=True,
            )

        if jump_to_results:
            scroll_to_results("results_preview")
