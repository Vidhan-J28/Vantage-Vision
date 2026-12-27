# ✨ Vantage Vision

AI-powered visual search, refined.

Vantage Vision is a Streamlit app that runs YOLOv11 object detection over a folder of images, then lets you search, filter, and browse them by the objects found inside — with bounding boxes, class highlighting, and a customizable grid view.

## How it works

1. **Analyze** — Point Vantage Vision at a folder of images. A YOLOv11 model scans every photo and detects the objects in it, no manual tagging needed.
2. **Store** — Detections are saved to a metadata file you can reload anytime, so you only need to analyze a folder once.
3. **Search** — Filter by YOLO-detected classes, or describe what you want in natural language and rank images with CLIP. Both search methods can be combined.
4. **Review** — Browse results in a resizable grid with optional bounding boxes, and highlight only the classes you searched for.

## Features

- 🔍 Object detection search across an entire image folder
- 🧠 Powered by YOLOv11 (via the `ultralytics` package)
- 💬 Natural-language image search with CLIP embeddings (via `open-clip-torch`)
- 💾 Save/reload analyzed metadata so you don't have to re-run detection every time
- 🎛️ Filter by "at least one selected class" or "all selected classes", with optional max-count thresholds per class
- 🖼️ Adjustable grid view (2–6 columns) with bounding-box overlays and match highlighting
- 📤 Export search results as JSON
- 🌌 Dark, glassmorphic UI with animated ambient glow

## Requirements

- Python 3.9+
- [Streamlit](https://streamlit.io/)
- [Ultralytics](https://github.com/ultralytics/ultralytics) (YOLOv11)
- Pillow

Install dependencies:
```bash
pip install -r requirements.txt
```

//.\.venv\Scripts\python.exe -m streamlit run app.py


> If you don't have a `requirements.txt` yet, a minimal one looks like:
> ```
> streamlit
> ultralytics
> pillow
> ```

## Configuration

Vantage Vision reads optional defaults from a config file (see `src/config.py`), including:
- `model.yolo` — path/name of the YOLO weights to use by default
- `model.conf_threshold` — confidence threshold for displaying detections
- `app.default_grid` — default grid size for the results view
- `app.show_boxes` — whether bounding boxes are shown by default
- `app.highlight_matches` — whether only matching classes are highlighted by default
- `app.search_mode` — default search mode ("Atleast one of the selected ones" / "All of the selected ones")

If no config is found, sensible defaults are used automatically.

## Running the app

```bash
streamlit run app.py
```

Then in the browser:
1. Choose **"Analyze New Images"**, enter the path to a folder of images and your YOLO weights, leave **Enable text-based semantic search** on, and click **Start Inferencing**. YOLO detections and CLIP image embeddings are saved together.
2. In **Discover**, enter a natural-language description to rank images, select YOLO classes to narrow results, or use both. Simple absence requests such as "a photo without a person" use YOLO detections to exclude images containing that class. Set class count limits as needed, then click **Find Images**.
3. Adjust the **View Options** (show boxes, grid size, highlight matches) to browse your results.
4. Optionally export your results as JSON from the **Export Options** section.

Next time, skip analysis entirely by choosing **"Load Existing Data"** and pointing to the saved metadata file. Older metadata without CLIP embeddings is indexed when you run a text search; those embeddings stay in the current app session, while newly analyzed collections save them in `ALL_DATA.json`.

The first CLIP search downloads the configured OpenCLIP weights if they are not already cached. Configure the model, pretrained weights, and device in `configs/default.yaml`. CLIP search can be disabled during analysis to keep metadata smaller and avoid the additional model load.

## Project structure

```
.
├── app.py                 # Streamlit UI and app logic
├── src/
│   ├── inference.py        # YOLOv11Inference wrapper
│   ├── clip_search.py      # CLIP image/text embeddings and similarity
│   ├── utils.py             # save / load_data / get_class_freq helpers
│   └── config.py            # load_config helper
└── README.md
```

## License

Add your preferred license here (e.g. MIT).
