# Vantage Vision | Project history and handoff

## Start here

**1 January 2027 · Local scroll fix.** Find Images now schedules scrolling at the results heading while Streamlit renders the gallery. Previously the script arrived after all visible cards. Headless desktop Chrome with 23 sample entries and “images with no people” scrolled once on each of two searches. Select shown did not trigger a new jump. All 55 tests passed. No push or deployment. The next retrieval experiment remains open.

**Checkpoint · 31 December 2026.** Phase 6E is complete locally. The experimental CLIP search option **Show a match rating for the first photo** is off by default. It checks only the first displayed photo and never hides or reranks results. A better match may appear farther down. The result breakdown is still deferred.

**Search follow-up.** “Images with no people” now skips CLIP and keeps library order after excluding detected people. Previously CLIP ranked the survivors against “images”. The reported photo was unavailable for diagnosis. YOLO can still miss people at the unchanged 0.65 threshold. A simulated Streamlit test verified exclusion of a row with two detected people and the timed loading message on a cold search only. A local real-model AppTest reproduced all three ratings and unchanged ordering.

**Resume here.** Test searches where the correct photo ranks below first place. All 30 genuine queries in the last experiment put the source first, so the experiment could not measure how often a first-photo warning might discourage users from finding a good result lower down. See [Next experiment](#next-experiment).

- **Local only.** All 55 tests passed on 31 December. The Phase 6E figures below were checked against the saved results from 30 December. No commit, push or deployment. Preserve the working tree, including untracked files. A fresh clone lacks the local features below.
- **Decision.** Explicit counts prioritize matching detections by default. The user can switch to similarity order or opt into strict filtering. Strict mode applies YOLO rules to the entire photo and can hide good matches.
- **Evaluation.** The Flickr8k test split was used once for the frozen five-view selection. Keep it out of tuning. Use [evaluation/README.md](evaluation/README.md) for full protocols, timings and limitations.
- **Product.** The private photo archive idea is still exploratory. See [Commercial exploration](#commercial-exploration). No recorded customer interviews or pricing validation.

- The owner wants to learn by implementing one change at a time. Explain the hypothesis, what the code does, how it was tested and what the result means. Distinguish measured results from ideas.
- Check `git status -sb -uall` and `git log -1 --oneline` before editing. At this checkpoint, `main` and the local `origin/main` reference both point to `fe6f719`. The app changes, benchmarks, tests and this handoff are **uncommitted**. Preserve them.
- Tracked modifications include `README.md`, `app.py`, `configs/default.yaml`, `requirements.txt`, `src/clip_search.py`, `src/inference.py` and `src/utils.py`. Untracked work includes this file, `evaluation/`, `tests/`, `local_library.py`, `assets/folder_upload.js` and the new modules in the code map.

- [GitHub](https://github.com/Vidhan-J28/Vantage-Vision) · [Streamlit app](https://vantagevision.streamlit.app/). The deployment tracks `main`. Keep experiments local until the owner requests publication. Live behavior after the cloud dependency fix has not been independently verified.

## What the project does

Vantage Vision searches photo collections using pretrained YOLO11 and OpenCLIP. An optional local SmolVLM verifier checks the first description result. The engineering work covers image processing, retrieval, filtering, ranking, verification and the Streamlit interface. No model was trained or fine-tuned in this project.

1. Upload JPG, JPEG, PNG, HEIC or HEIF files or a folder. **Start Inferencing** runs YOLO11n at confidence 0.65. An alternative local launcher scans originals in place.
2. **Discover** has three independent modes. **CLIP search** ranks descriptions and supports optional object/count rules. **Object classes** uses any/all matching and maximum counts. **Similar photos** accepts uploads or library references. Switching modes clears results and keeps the library.
3. The first text or visual search fills missing five-view rows. Content hashes allow reuse after renames and reordering. Each nonempty selection replaces the active library. Modified and new files get new analysis. Removed files leave the index. Exact duplicates share computation and keep separate gallery entries.
4. Show 20 results initially. **Show more** preserves selections without repeating inference. New searches reset picks. Download one original or a numbered ZIP in result order. Originals retain embedded metadata. Advanced JSON includes all matches and uses filenames only. Similarity scores are ranking values, never probabilities.

### Code map

| File | Responsibility |
| --- | --- |
| `app.py` | Uploads, session state, model caching, independent search modes, example, gallery and export |
| `src/inference.py`, `src/utils.py` | YOLO inference, class frequencies, count filters and exclusions |
| `src/clip_search.py` | Image views, embeddings, prompt blending and text scoring |
| `src/library.py`, `src/progress.py` | Incremental analysis, duplicate mapping, visual ranking and time estimates |
| `local_library.py`, `src/local_store.py` | Loopback launcher, folder refresh, snapshot validation and replacement |
| `src/hybrid.py`, `src/evidence.py` | English rules, count priority and fallback notices |
| `src/verification.py`, `src/vlm.py` | Frozen first-photo agreement rule, original verification and local SmolVLM inference |
| `src/photos.py`, `assets/folder_upload.js` | Supported formats, HEIF decoding and browser folder filtering |
| `src/exports.py` | Original downloads, ZIP and JSON |
| `configs/default.yaml`, `src/config.py` | Model, confidence, device and UI settings |
| `assets/styles.css`, `assets/fonts/`, `.streamlit/config.toml` | Olive and beige theme, local fonts, scroll animations and glass panels |
| `evaluation/`, `tests/` | Validation protocol, measured results and regression tests |

### Current CLIP pipeline

- OpenCLIP ViT-B-32 with `laion2b_s34b_b79k` weights. CUDA when available, otherwise CPU. Each normalized embedding has 512 dimensions.
- `encode_images()` handles EXIF orientation, RGB conversion and resizing. View 0 is the standard center crop and views 1–4 are overlapping corner crops with sides equal to 72% of the shorter dimension. Batches contain four photos. The CPU index has shape `[N, 5, 512]`.
- `encode_query()` returns the original and blended vectors. The blend uses 65% original prompt and 35% “a photo of …”. For more than 40 words, it also averages chunk embeddings into the target. Normalized dot products compute cosine similarity.
- `CLIPEmbedder.score()` uses 70% center similarity and 30% best corner for every prompt. Historical padding and keyword weighting are isolated in `evaluation/benchmark.py`. The app uses `src/progress.py` for photo counts and estimated time left.

## Work completed

| Milestone | Outcome |
| --- | --- |
| App and interface, `a12fb8d` | Separated search modes, added six-view retrieval, interactive bus example, Lora and DM Sans, tunnel and pen effects, and animated panels. Desktop and mobile Chrome checks showed no heading drift on scroll reversal. Preserve the UI while testing retrieval. |
| Cloud dependencies, `fe6f719` | Switched Linux to headless Ultralytics and OpenCV, pinned CPU wheels for Linux x86-64 Python 3.14 and removed `packages.txt`. Linux dependency resolution and local startup passed. Local CPU detection found one bus and three people in the sample. |
| Phase 1, local | Replaced hidden backspace characters with regex word boundaries for background, backdrop, distance and behind. A controlled score changed from 0.32 to 0.40 as intended. Added a benchmark and four passing unit tests covering weighting, ordinary queries, ranking ties and metrics. |

## Phase 1 evidence (historical)

The [validation protocol and dataset instructions](evaluation/README.md) are the source of record. Flickr8k validation has 1,000 candidate photos and 5,000 captions. Each caption has one expected source photo. The six-view index took **144.1 seconds** on an NVIDIA RTX 3050 6GB Laptop GPU. Query latency and single-view indexing time were not measured. At that stage the test split was untouched. Phase 2 subsequently used it for the frozen evaluation.

| Captions | Method | Recall@1 | Recall@5 | MRR |
| --- | --- | ---: | ---: | ---: |
| All 5,000 | Center crop + original prompt | 62.96% | 87.46% | 0.7346 |
| All 5,000 | Six views before fix | 61.10% | 85.44% | 0.7187 |
| All 5,000 | Six views after fix | 61.08% | 85.42% | 0.7187 |
| 174 keyword matches | Center crop + original prompt | 75.29% | 92.53% | 0.8285 |
| 174 keyword matches | Six views before fix | 75.29% | 93.68% | 0.8272 |
| 174 keyword matches | Six views after fix | 74.71% | 93.10% | 0.8279 |

Recall@K is the fraction of captions whose source image appears in the first K results. MRR averages reciprocal rank. The corrected pipeline retrieved 94 fewer first-place matches than single view. The keyword fix alone cost one first-place match. The 174 keyword matches are a proxy for background queries, not a separately labeled dataset. The experiment changed both prompts and views, so it cannot identify the cause of the overall gap.

## Measured progress after Phase 1

### Phase 2 · Retrieval quality, 29 December

The blended center scored 63.18% Recall@1 versus 62.96% raw. Adding 60% padded-frame weight dropped it to 56.92%. Removing padding and using the strongest corner with the center gave the best overall validation result at 30% corner weight. The integrated implementation exactly reproduced all 5,000 validation source ranks.

| Split and method | Recall@1 | Recall@5 | MRR |
| --- | ---: | ---: | ---: |
| Validation, blended center | 63.18% | 87.46% | 0.7364 |
| Validation, current five views | 65.34% | 88.58% | 0.7555 |
| Held-out, original center | 62.20% | 86.34% | 0.7288 |
| Held-out, blended center | 62.20% | 86.50% | 0.7297 |
| Held-out, frozen five views | 64.90% | 88.58% | 0.7515 |

On the RTX 3050 laptop, 1,000 photos took 43.08 s for center alone, 108.80 s for five views and 126.73 s for legacy six views. Five views used 9.77 MiB of CPU index storage. Median warm text-to-score time was 36.46 ms, excluding sorting and rendering.

### Phase 3 · Speed, reuse and storage, 29 December

- Retained PyTorch. Median exact CPU scoring and sorting was 1.06 ms versus FAISS direct 1.34 ms on 1,000 real photos. PyTorch also led at 10k and 50k simulated photos. Top five order matched for all 5,000 queries. FAISS remains optional for evaluation.
- Adding 10 photos to 100 took 2.120 s versus 20.407 s rebuilding 110 with models loaded. Vectors matched exactly in this run. Upload, model loading and display were excluded.
- Standard uploads remain session-only. Two Streamlit test sessions stayed isolated. The opt-in local launcher binds to 127.0.0.1, uses a fresh terminal code per launch and saves unencrypted per-folder NPZ indexes under `~/.vantage-vision/indexes`. It rereads files to verify contents. Designed for one trusted computer account. Never expose this mode publicly.
- Two separate AppTest processes restored identical scores on two photos without rerunning YOLO or image encoding. Wrong code and index deletion without deleting originals were checked. Large-library restart and browser performance remain unmeasured. Gallery tests used 103 synthetic photos to check selection, paging, reset and exports.

### Phase 4 · Visual search and hybrid filters, 30 December

- Visual search compares normalized center crops. Existing library references reuse their vectors. External references stay outside the saved index. Hide exact copies by default. This feature cannot establish identity. Real-model Streamlit tests covered both reference sources, copy filtering, downloads, switching modes and persistence. [Local visual examples](.venv/similar-photos.html) show eight validation queries. No labeled visual accuracy estimate yet.
- `parse_rules()` recognizes simple English counts, bounds and required objects. Example “a beach at sunset with two people and no cars”. CLIP ranks the positive wording. Detected cars are excluded. **Require detected objects and counts** additionally enforces exactly two detected people. Strict mode defaults off. Independent object-class and reference modes remain available.
- **Counting evaluation.** Six prompts for one, two or three dogs or people across 1,000 validation photos. Assistant visual review of 35 distinct photos yielded 19 correct out of 30 returned by ordinary search and 22 out of 29 by strict search. First-place matches were 5/6 and 6/6. Strict mode removed five wrong and three correct top-five entries. All three lost matches were for “exactly three dogs”, which returned only four strict results. Small sample without independent human review. [Local comparison](.venv/count-comparison.html) and [labels](evaluation/count_labels.csv).

### Phase 5 · Folder uploads and search feedback, 30 December

- Installed pillow-heif locally. Photo extensions now come from `src/photos.py`. A HEIC conversion of the sample retained one bus and three person detections. Its five-view index had shape [1, 5, 512] and the center/reference dot product was 0.99999946. Try real phone photos and orientation variants next.
- Chrome on Windows skipped MOV while accepting HEIC and JPG through directory selection and drag-and-drop. The filter uses Streamlit's current DOM and browser file APIs. Recheck on other browsers and after Streamlit upgrades. Find Images scrolls once to results. Select shown kept the scroll position.
- “More than 5 people” becomes person ≥ 6. A synthetic composite with six detected people ranked ahead of three-person examples. Strict mode kept the composite alone. The six-query replay scored 23/30 count-first versus 19/30 ordinary and 22/29 strict. Same limited labels, no independent crowd benchmark. See evaluation/README.md.
- A missing elephant and red bus triggered notices on blue bus samples. Blue bus did not. Seven hue ranges check at least 10% saturated, sufficiently bright pixels inside a detection box in up to five leading candidates. These heuristics are uncalibrated. Evaluate absent and present prompts on diverse scenes. No global similarity cutoff.

### Phase 6 · Description mismatch, 30 December

- **6A** · 200 provisional prompts across two disjoint 25-photo validation libraries. Assistant visual review only. See [protocol](evaluation/README.md), [prompt families](evaluation/mismatch_queries.psv) and [local gallery](.venv/mismatch-report.html). Corrected false fruit rules for phrases like “orange ball”. After correction, app notices warned on 16/75 evaluation mismatches and 0/25 genuine prompts.
- **6B** · A calibration-only choice of best cosine warned on 49/75 mismatches including 25/25 unrelated scenes but just 7/25 hard changes. Two genuine matches drew warnings. Do not use this threshold globally.
- **6C** · The simple automatic clause check warned on 29/75 mismatches and 0/25 positives. Warm CLIP median 37.21 ms, extra median 74.52 ms on 156 split prompts. Both query paths peaked at 635.74 MiB allocated by PyTorch on CUDA. No VLM measurement.
- **6D** · Tested SmolVLM-500M-Instruct locally with Transformers 5.27.1. Files under `.venv/smolvlm-500m` are ignored. Compared 300 prompts across three 25-photo validation galleries. On the new confirmation library, experimental CLIP warned on 56/75 mismatches and 3/25 genuine searches. First-photo VLM warned on 62/75 and 7/25. Three-photo VLM warned on 61/75 and 8/25. Median added time was 259 ms or 680 ms, with peak PyTorch CUDA allocation of 1,662 MiB or 1,712 MiB. See [local comparison](.venv/vlm-report.html) and [protocol](evaluation/README.md). All labels provisional.

### Phase 6E · First-result verification, 30 December

- **Decision rule.** After filtering and count priority, CLIP and SmolVLM assess the same first photo. CLIP uses the positive wording and SmolVLM receives the original description. The frozen thresholds in [src/verification.py](src/verification.py) are 0.30395713448524475 for CLIP similarity and −0.75 for SmolVLM's Yes minus No logit. Neither score is a probability. Meeting both thresholds gives **Strong match**, disagreement gives **Possible match**, and falling below both gives **No clear match in the first photo**. A detection concern softens a strong verdict to possible.
- **Safeguards.** The verifier checks the original path and content hash. It skips exclusion-only searches, empty results and count fallback when no photo meets the preferred counts. If verification fails, the app keeps the search results available. Keep the feature opt-in.
- **Streamlit check.** A real-model AppTest reproduced all three verdicts and preserved ranking with verification on and off. Selection and paging did not repeat verification. A simulated verifier failure preserved results. Switching modes cleared results, and exclusion-only search omitted verification and similarity scores.

The [local comparison](.venv/agreement-report.html) and [per-query results](.venv/agreement.csv) cover 30 caption families from validation rows 100–199. The experiment measured model agreement before any separate detection notice. The median extra first-photo check was **253 ms**. See [evaluation/README.md](evaluation/README.md) for the full protocol.

| Search condition | Strong | Possible | No clear match |
| --- | ---: | ---: | ---: |
| Genuine caption, source present | 20 | 10 | 0 |
| Same caption, source removed | 1 | 11 | 18 |
| Source restored, one detail changed | 3 | 9 | 18 |

Both models supported four incorrect matches, including a reversal of which dog was lying down. The assistant reviewed the negatives without independent human verification. The three searches per caption are related. Avoid treating these results as archive-wide accuracy.

## Next experiment

**Proposed, not started.** Keep the ranking and thresholds fixed. Use Flickr8k validation to compare genuine searches where the source ranks first, 2–5, 6–20 or below 20. Review whether the first result is also acceptable, since another photo can match the same caption. Report the three verdicts separately for each group and record when a useful result falls beyond the first page.

Follow up with mixed count and scene prompts, role reversals, larger libraries and independent labels before considering default use. Keep the Flickr8k test split out of tuning.

## Deferred · Explainable search results

1. Start with one change. Explain in plain language how the center and best corner contribute to a description score. Read `src/clip_search.py`, `src/library.py` and the results gallery in `app.py`. Preserve scores, ranking, paging, selections, exports and index compatibility.
2. Proposed first experiment: show an optional breakdown for one selected text result. Reuse the five existing cosine scores and the actual crop geometry. Show the matching corner, center score, best corner score and final 70/30 score. Describe the crop as matching evidence, without claiming it explains the model’s reasoning.
3. Keep mode differences clear. Similar photos uses only the center. Object-class searches use YOLO. Show applied filters and observed counts separately. Avoid showing a score for exclusion-only searches. Check duplicate and reordered files, ties, EXIF orientation, portrait and landscape examples. Verify unchanged ordering and avoid re-encoding the collection.
4. Later ideas include broader independent count and visual labels, multi-scale or YOLO-guided crops, ViT-B/16, SigLIP and benchmark publication. None are approved production changes.

## Commercial exploration

**Status:** Early hypothesis. No customer interviews, paid pilots or pricing validation have been recorded. The current Streamlit demo processes uploads on the server and keeps a session index. A local folder pilot exists. A packaged desktop product remains proposed.

### First customer and problem

Start with Indian wedding photographers and studios. Test whether they spend enough time finding specific moments across old client folders and external drives to pay for faster retrieval. A successful search ends when the photographer opens the original file. Compare the experience with their existing tools, including Google Photos, Lightroom, Excire or manual folder browsing.

**Next business step:** Interview 10–15 photographers or studios. Ask them to walk through their last difficult retrieval request before showing the demo. Record archive size, storage setup, current tools, search frequency, time spent, missed results, privacy constraints and what they already pay. Keep notes anonymized. Use sample photos for the public demo.

### What to build if interviews confirm the problem

1. **Local desktop pilot.** Index existing folders and external drives in place, preserve the folder structure and let users open or reveal originals. Build on the existing local folder index. Handle changed files, disconnected drives and reconnects. Verify offline search after model setup and provide a way to remove indexed data.
2. **Professional search evaluation.** With permission, test representative tasks on a studio's own machine. Compare time to find the correct original, task completion, indexing time, disk use and repeat-query latency against the current workflow. Keep these results separate from Flickr8k metrics.
3. **Search features to test.** Prioritize reference photos and combined scene, object, count and exclusion queries according to interview evidence. Evaluate Hindi and Hinglish alongside English, including prompts such as “Dulhan red lehenga mein mandap ke paas”. Multilingual performance is unknown.
4. **Later candidates.** Duplicate and near-duplicate detection, Lightroom integration, shared studio libraries and video search. Rank these by observed demand before expanding the scope.

### Commercial decisions still open

- Invite up to three studios to try a paid pilot if the same problem recurs. Track actual commitments, repeat use and time saved. Interest alone does not establish willingness to pay.
- Illustrative price hypotheses from the discussion include a limited free tier, ₹999 personal and ₹2,999–₹4,999 professional one-time licenses, ₹999/month for a shared studio plan and custom enterprise pricing. Test the professional offer first. No prices or revenue forecasts are approved.
- Before commercial distribution, review [Ultralytics licensing](https://www.ultralytics.com/license), alternatives to YOLO, the specific OpenCLIP checkpoint, dependencies, fonts, sample media and redistribution terms. Document photo access, consent, local storage, deletion and any network transfers before handling client archives.
- Other possible markets include media agencies, content creators, e-commerce and real estate. Revisit these if the first interviews point elsewhere.

## Local commands

Run in PowerShell from the project root. The current local environment uses Python 3.14. The validation file already exists under `.venv` on this machine. If missing, see [evaluation/README.md](evaluation/README.md). The five-view benchmark rebuilds its index. The count comparison uses cached validation vectors. See evaluation/README.md to recreate missing files.

```powershell
git status -sb -uall
git log -1 --oneline
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m evaluation.five_views .venv/flickr8k-validation.parquet --compare .venv/center-corners.csv
.\.venv\Scripts\python.exe -m evaluation.count_search
.\.venv\Scripts\python.exe -m evaluation.count_report
.\.venv\Scripts\python.exe -m evaluation.mismatch
.\.venv\Scripts\python.exe -m evaluation.mismatch_report
.\.venv\Scripts\python.exe -m evaluation.vlm_benchmark
.\.venv\Scripts\python.exe -m evaluation.vlm_report
.\.venv\Scripts\python.exe -m evaluation.agreement
.\.venv\Scripts\python.exe -m evaluation.agreement_report
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The optional verifier is already installed on this machine. On a fresh setup, see [verifier setup](README.md#optional-first-result-check) for Transformers 5.27.1 and the explicit model download (about 1 GB). The app never downloads the verifier automatically. The checkbox requires Transformers and `.venv/smolvlm-500m/model.safetensors`. Keep these files out of Git.

For the separate local folder pilot, run `.\.venv\Scripts\python.exe local_library.py "D:\Photos"` with the intended folder. See [README.md](README.md).

Keep datasets, model weights, local caches, credentials and user photos out of Git. Update this handoff after each phase with measured results, remaining questions, deployment state and the next experiment.
