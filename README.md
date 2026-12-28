# Vantage Vision

Search a photo collection by detected objects or a text description.
YOLO11 detects and counts objects. OpenCLIP ranks photos by how closely they match a description.

## Run locally

From the project root in Windows PowerShell, use Python 3.11 to set up the environment.
Skip the first command if you already have a virtual environment in `.venv`.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

For Conda or NVIDIA GPU setup, see [instruction.txt](instruction.txt).
Both models use CUDA when available and otherwise run on the CPU.
The first run may download YOLO weights. OpenCLIP loads on the first search that needs text ranking.

## Analyze and search

1. Upload JPG, JPEG, or PNG images individually or as a folder.
2. Click **Start Inferencing** to detect objects.
3. Under **Discover**, choose **CLIP search** for a description such as
   `a beach without people`, or **Object classes** to filter by class and count.
   Switching modes clears the previous results.
4. Click **Find Images**. Use **View Options** to inspect bounding boxes
   or **Export Options** to download results as JSON.

The first description search builds a session index from six views per photo.
CLIP compares the whole frame, center and four overlapping crops. Later searches
reuse the index. Try a scene like `people beside a bus on a city street` or a
detail like `balconies in the background`. Background prompts give local matches
more weight. Crops can include foreground objects too.

Similarity scores rank results without a pass/fail cutoff. Exclusions such as
`without people` depend on YOLO detections, so missed objects can still appear.

Uploads are processed on the server running Streamlit. The app keeps analysis
results in the current session. Exported image paths refer to temporary files.

## Inference settings

Edit [configs/default.yaml](configs/default.yaml) before launching the app.

| Setting | Default | Purpose |
| --- | --- | --- |
| `model.yolo` | `yolo11n.pt` | YOLO weights |
| `model.conf_threshold` | `0.65` | Minimum confidence for detections |
| `clip.model` | `ViT-B-32` | OpenCLIP architecture |
| `clip.pretrained` | `laion2b_s34b_b79k` | Pretrained weights |
| `clip.device` | `auto` | Device selection, also accepts `cpu` or `cuda` |
