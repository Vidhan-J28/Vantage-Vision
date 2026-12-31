# Vantage Vision

Search a photo collection by detected objects or a text description.
YOLO11 detects and counts objects. OpenCLIP ranks photos by description or visual similarity.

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

## Optional local folder library

For a private computer, start the local launcher from the project root.
Replace the example path with your photo folder.

```powershell
.\.venv\Scripts\python.exe local_library.py "D:\Photos"
```

1. Enter the code printed in the terminal. Each launch generates a new code.
2. Click **Open or refresh library**. This checks JPG, JPEG, PNG, HEIC and HEIF files
   recursively. Keep the drive connected and refresh after changing files.
3. Run a description search to save the five-view vectors. Object detections
   are already saved after scanning. Run the same command on your next visit
   and open the library again. All photos are read to verify contents, but
   unchanged photos reuse the saved analysis. Models still need to load.
4. Stop the launcher with Ctrl+C. To remove its saved data, choose
   **Manage saved index** and **Delete saved index** while the app is open.
   This leaves originals in place. Close other sessions before deleting.

Each folder path has its own file under `~/.vantage-vision/indexes` in the
current computer account. The index contains content hashes, object labels,
counts, bounding boxes, model settings and vectors. It stores no original
photos. It is unencrypted. Use a trusted computer and keep the terminal code
private. Anyone with the code and access to the local service can browse
the selected folder's photos. Downloaded originals retain embedded metadata,
which may include GPS coordinates.

This mode binds to 127.0.0.1 and is intended for one user. Do not expose it
through a network proxy or use it as a shared service. Launching the ordinary
upload app continues to use session-only analysis.

## Analyze and search

1. Upload JPG, JPEG, PNG, HEIC or HEIF images individually or as a folder.
   Folder mode skips videos and unrelated file extensions in the browser.
   HEIC and HEIF use the primary still image. Downloads preserve the original bytes.
2. Click **Start Inferencing** to detect objects.
3. Under **Discover**, choose **CLIP search** for a description such as
   `a beach without people`, **Object classes** for class and count filters,
   or **Similar photos** to upload a reference or choose a library photo.
   Switching modes clears the previous results.
4. Click **Find Images** to jump to the first 20 results. **Show 20 more** reveals
   the next batch without repeating the search. Each new search starts at 20.
5. Check **Select** below individual photos or use **Select shown** for the
   visible results. Use the download button above the gallery for one original
   or a ZIP of selected originals numbered in search order. Drawn boxes stay
   in the preview. Loading more keeps your picks. A new search clears them.
6. **Advanced · Export analysis** downloads JSON for every match, including
   those beyond the visible batch. The `image_path` field now holds only the
   filename. Identical filenames can appear more than once. No photos are
   embedded in JSON.

The first description or visual search indexes five views per photo. A progress bar
estimates how long preparation will take. Later searches reuse that index.
CLIP gives 70% of the score to the center crop and 30% to the best match
among four overlapping corner crops. Try a scene like `people beside a bus on a city street`
or a detail like `balconies in the background`. The same weights apply to every description.

Similarity scores rank results without a pass/fail cutoff. Exclusions such as
`without people` depend on YOLO detections, so missed objects can still appear.
An exclusion-only search like **images with no people** keeps library order
and skips CLIP. Add a subject like **a beach with no people** to rank the
remaining photos by visual similarity. The first search that needs CLIP
shows elapsed time while the model loads.
For supported object names, a notice appears when the detector can't confirm
the objects together. For simple phrases like `a blue bus`, the app also checks
color inside detection boxes in up to five leading candidate photos. This
approximation can pick up background colors or miss objects in poor lighting.
The notice leaves results available.

### Optional first-result check

With the local verifier installed, choose **CLIP search**, enable
**Show a match rating for the first photo**, and click **Find Images**.
This experimental check is off by default. It compares the first displayed
photo with your description after filtering and count priority.

- **Strong match** means CLIP and the verifier both support the result.
- **Possible match** means the models disagree or another detection check raises a concern.
- **No clear match** means neither model found enough evidence in the first photo.

Always check important details. The models can agree on the wrong photo,
especially when a description swaps who is doing what. A better match can
appear lower down. This check keeps all results, selections and downloads
in the same order. The app skips it for exclusion-only searches and when
no photo passes the preferred counts. Object and visual searches are unchanged.

To install locally in the project environment, run these once before starting
Streamlit. The model download is about 1 GB. No photo goes to a model API.
The ordinary upload app still processes photos on its Streamlit server.

```powershell
.\.venv\Scripts\python.exe -m pip install "transformers==5.27.1"
.\.venv\Scripts\python.exe -m evaluation.vlm
```

The first check loads the model. Later checks reuse it across sessions
on the same server. Changing view options or showing more results does
not repeat verification. See the [evaluation notes](evaluation/README.md)
for the hardware measurements and accuracy limits.

### Optional object and count filters

Type `a beach at sunset with two people and no cars` in **CLIP search**.
CLIP keeps the positive wording, including the number. Detected cars are
excluded. **Show matching counts first** puts photos with two detected people
first, then shows the remaining photos. Each group keeps its similarity order.
Turn it off for similarity alone. Enable **Require detected objects and counts** to keep only photos
with exactly two detected people. The remaining photos keep their CLIP order.
Click **Find Images** after changing the option.

The preview lists recognized rules. Examples include `with a dog`,
`exactly 2 buses`, `at least three people`, `at most 2 cars`, `over 5 people`
and `fewer than 3 dogs`. “More than 5” means six or more. Upper bounds include zero.
Use digits or English numbers zero through twenty immediately before a
supported object name. Only listed rules are enforced. Complex alternatives,
descriptive phrases like `two red cars` and unsupported labels such as
`brides` do not get exact counts. Counts cover the entire photo. If YOLO
misses a person, the strict filter can hide a useful match.

### Similar photos

Choose **Upload a reference** for any supported photo, or **Choose from library**
to search filenames. Check the preview, then click **Find Images**. By default
the app hides the reference and all byte-identical copies. Uncheck the filter
to include them. Visually similar edits can still appear.

Visual search compares CLIP center crops, reusing the existing index.
An external reference goes to the running app for processing and stays out of
the saved library. Matches can reflect scene, action or subject. This feature
does not establish that two pictures show the same person.

### Updating your library

Keep the photos you want in the uploader, add or remove files and click
**Start Inferencing** again. Each nonempty selection replaces the previous
library. The app checks every file's contents and writes temporary copies.
Within this session it reuses detections and existing search vectors for
unchanged files, including renamed files. Exact copies appear separately
and share the same analysis. Editing or re-saving a file can change its bytes
and trigger new analysis. Removed files leave the active index. Adding one
back after removal requires processing it again.

Uploads are processed on the Streamlit server. A new session starts without
the previous library. Downloads are prepared in memory when clicked, so use
smaller selections for large originals.

## Inference settings

Edit [configs/default.yaml](configs/default.yaml) before launching the app.

| Setting | Default | Purpose |
| --- | --- | --- |
| `model.yolo` | `yolo11n.pt` | YOLO weights |
| `model.conf_threshold` | `0.65` | Minimum confidence for detections |
| `clip.model` | `ViT-B-32` | OpenCLIP architecture |
| `clip.pretrained` | `laion2b_s34b_b79k` | Pretrained weights |
| `clip.device` | `auto` | Device selection, also accepts `cpu` or `cuda` |
