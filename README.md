# ✨ Vantage Vision

AI-powered visual search, refined.

Vantage Vision is a Streamlit app for searching your own images. Upload photos or a whole folder, let YOLOv11 detect the objects in them, then filter by object class, describe what you want in plain language (ranked with CLIP), or both.

## How it works

1. **Analyze** — Upload images or a whole folder. A YOLOv11 model scans every photo and detects the objects in it, with no manual tagging.
2. **Detect** — Detected objects and their counts are kept for your current session.
3. **Search** — Filter by detected classes, describe what you want in natural language, or combine the two.
4. **Review** — Browse results in a resizable grid with optional bounding boxes and match highlighting.

## Features

- 📁 Upload individual images or an entire folder (JPG, JPEG, PNG)
- 🔍 Object detection with YOLOv11 (`ultralytics`)
- 💬 Natural-language image search with CLIP (`open-clip-torch`)
- 🎛️ Match "at least one" or "all" selected classes, with optional maximum counts
- 🚫 Simple exclusions such as "without a person", enforced using YOLO detections
- 🖼️ Adjustable grid (2–6 columns) with bounding boxes and highlighting
- 📤 Export search results as JSON

## Using the app

1. Choose **Images** or **A folder** and upload your files.
2. Click **Start Inferencing**.
3. Under **Discover**, enter a description, select object classes, or both.
4. Click **Find Images**.
5. Adjust **View Options**, or download the results from **Export Options**.

CLIP ranks images by similarity to your description. It does not make a strict yes/no decision, so lower-ranked results may not match. The first description search is slower because the CLIP weights have to be downloaded.

Uploaded images are processed on the server running the app and are used for your current session. Avoid uploading private or sensitive photos to a public deployment.

## Run locally

```bash
git clone https://github.com/Vidhan-J28/Vantage-Vision.git
cd Vantage-Vision
pip install -r requirements.txt
streamlit run app.py
```

A GPU is used automatically for both models if PyTorch can access one. Otherwise the app runs on the CPU.

## Configuration

Defaults are set in `configs/default.yaml`:

| Setting | Purpose |
|---|---|
| `model.yolo` | YOLO weights to use |
| `model.conf_threshold` | Minimum detection confidence |
| `clip.model`, `clip.pretrained` | OpenCLIP model and weights |
| `clip.device` | `auto`, `cpu` or `cuda` |
| `app.default_grid` | Default number of grid columns |
| `app.show_boxes` | Show bounding boxes by default |
| `app.highlight_matches` | Highlight only searched classes by default |
| `app.search_mode` | Default class matching mode |

## Project structure

```
.
├── app.py               # Streamlit UI and search logic
├── configs/
│   └── default.yaml     # App and model settings
├── src/
│   ├── inference.py     # YOLOv11 wrapper
│   ├── clip_search.py   # CLIP embeddings and similarity
│   ├── utils.py         # Metadata helpers
│   └── config.py        # Config loader
├── requirements.txt     # Python dependencies
└── packages.txt         # System packages for Streamlit Cloud
```