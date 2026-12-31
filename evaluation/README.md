# CLIP retrieval benchmark

## Description mismatch pilot · 30 December 2026

Use the validation parquet described below, the app environment and PyArrow.
From the project root run the following commands.

```powershell
.\.venv\Scripts\python.exe -m evaluation.mismatch
.\.venv\Scripts\python.exe -m evaluation.mismatch_report
```

The first command checks the validation file's SHA-256 before reading photos.
It rebuilds detections and five-view vectors for 50 photos. The second command
reads [local results](../.venv/mismatch-results.csv) and produces an
[offline review gallery](../.venv/mismatch-report.html). These outputs are
overwritten on rerun. Keep them private and outside Git.

### 6A · Labels and baseline

[Prompt families](mismatch_queries.psv) use dataset row IDs. Rows 0–24 form
the calibration library and rows 25–49 form the evaluation library. Each
query searches only its own 25 photos. Each family supplies four queries.

| Kind | Meaning |
| --- | --- |
| present | Subject plus a visible condition, with the family row as the expected source |
| absent | Unrelated standalone scene missing from the gallery |
| partial | Correct subject plus a missing detail or setting |
| hard | Correct subject with a changed attribute, action or relationship |

All three negative kinds have no expected source. The assistant composed
the prompts after inspecting contact sheets of both galleries and checking
some dataset captions. Labels are provisional and have no independent human
review. Repeated subjects correlate the four queries. The two libraries
have different mixes of subjects, and the unrelated prompts differ in style
from the other categories. Only 25 candidates compete for each query.
These numbers do not estimate performance on full archives.

The baseline runs the app's positive text scoring, default count priority
and detection notices. It supplies original images for color checks (these
photos are smaller than the preview limit). The correct source ranked first
for all 25 positive queries in each library. An initial run exposed two
incorrect fruit notices in calibration. After disambiguating “orange” before
a noun, genuine calibration warnings fell from 3 to 1. One hard warning in
each split also disappeared. The table uses the corrected parser.

### 6B · Score calibration

Compare the highest raw cosine, mean of the top five, gap between the first
two, and the best score's distance above the library mean in population
standard deviations (zero for a flat library). These statistics precede
count priority. For each feature, try each observed calibration value as a
strict lower cutoff. Allow at most one false warning on 25 genuine prompts,
maximize detected negatives, then minimize false warnings. Remaining ties
use feature order and the lowest cutoff. This exploratory constraint is a
design choice. The selected feature was highest cosine, warning below
0.30395713. This cutoff is specific to this experiment.

### 6C · Clause check

The rule splits on the first supported phrase boundary with at least three
words on each side. It uses only the query string. It scores both fragments
against the ten highest CLIP candidates and takes each candidate's weakest
score across the full query and the two parts. Use the highest such score.
Unsplit prompts use their full best score. One cutoff for this mixed statistic
was fit by the same procedure (0.18165873). This simple split can misread
grammar, and the two score scales may differ. No production cutoff was added.

| Evaluation warnings | Genuine (false alarms) | Absent | Partial | Hard | Total negatives detected |
| --- | ---: | ---: | ---: | ---: | ---: |
| App notices | 0/25 | 6/25 | 9/25 | 1/25 | 16/75 |
| Best cosine | 2/25 | 25/25 | 17/25 | 7/25 | 49/75 |
| Clause check | 0/25 | 22/25 | 5/25 | 2/25 | 29/75 |

For reporting, treat no warning as accepting the query. False acceptance
rate is the fraction of negatives without a warning. False rejection rate
is the fraction of positives warned. Precision is the positive fraction
among accepted queries. Recall is the accepted fraction of positives.
For best cosine these were 34.7%, 8%, 46.9% and 92%. The app itself makes
no positive claim when it simply displays results.

In one RTX 3050 laptop run the warm CLIP median was 37.21 ms across 200
queries. The 156 split prompts cost a median 74.52 ms extra for sequential
clause checks and 111.79 ms combined. These timers exclude indexing,
initial ranking, notices and UI. Peak allocated PyTorch CUDA memory with
YOLO and CLIP resident was 635.74 MiB for both paths during query processing.
This excludes driver overhead, reserved memory and indexing peaks. No VLM
was loaded. The evaluation results were inspected during development, so
use fresh, independently reviewed galleries for future confirmation. Keep
Flickr8k test out of development.

### 6D · Local vision-language verification

This optional experiment uses [SmolVLM-500M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct/tree/753c1752602b5e739af7a7fa6947a635051897a3).
Phase 6E shares the verifier with the optional app check. Prepare the validation parquet and the 200-row
`.venv/mismatch-results.csv` from 6A–6C first. The first two commands below
need network access. Model files take about 1 GB under `.venv/smolvlm-500m`.
The benchmark checks the weight checksum and opens local files only.

```powershell
.\.venv\Scripts\python.exe -m pip install "transformers==5.27.1"
.\.venv\Scripts\python.exe -m evaluation.vlm
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe -m evaluation.vlm_benchmark
.\.venv\Scripts\python.exe -m evaluation.vlm_report
```

Review [the comparison](../.venv/vlm-report.html) or inspect the
[per-query scores and timings](../.venv/vlm-results.csv). Both are local
and regenerated on rerun. The benchmark reuses the earlier shortlists and
adds [100 prompts](mismatch_confirmation.psv) for a third gallery, validation
rows 50 through 74. These prompts were written before running the verifier.
The assistant reviewed contact sheets and captions. All labels remain
provisional. This is a new gallery for the mismatch experiment, not an
independent human assessment or a new Flickr8k test split.

Each candidate receives the complete description and a yes/no question.
The score is the first-token logit for “ Yes” minus the logit for “ No”.
Each photo has one 512-pixel view, with automatic splitting disabled. The
benchmark measures a single first candidate and separately batches three
candidates, retaining the highest score for that query. It calibrates each
method separately on the original calibration library with the same false
warning budget as 6B. A warning indicates insufficient evidence among the
checked photos. It cannot establish absence from the entire library.

Timings include opening the original files, image conversion, tokenization,
device transfer, one forward pass and returning the scores to the CPU.
They exclude initial retrieval, model load, gallery rendering and downloads.
YOLO and CLIP stay loaded. Memory numbers are PyTorch allocations on CUDA,
excluding driver memory and unused reserved blocks. Single-image verification
runs first, so the batch may benefit from filesystem caching.

#### 6D measurements · 30 December 2026

The calibration rule chose a strict warning boundary below −0.75 for
both VLM methods. The comparison uses the 6B CLIP cutoff, which remains
experimental. All methods saw the same query families. Mismatch columns
count correct warnings. False alarms count genuine queries warned.

| Gallery and method | Absent / 25 | Partial / 25 | Hard / 25 | Caught / 75 | False alarms / 25 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Calibration · CLIP | 25 | 17 | 12 | 54 | 1 |
| Calibration · VLM first | 23 | 12 | 18 | 53 | 1 |
| Calibration · VLM three | 23 | 12 | 16 | 51 | 1 |
| Evaluation · CLIP | 25 | 17 | 7 | 49 | 2 |
| Evaluation · VLM first | 25 | 23 | 14 | 62 | 3 |
| Evaluation · VLM three | 25 | 23 | 14 | 62 | 2 |
| Confirmation · CLIP | 25 | 20 | 11 | 56 | 3 |
| Confirmation · VLM first | 25 | 22 | 15 | 62 | 7 |
| Confirmation · VLM three | 24 | 22 | 15 | 61 | 8 |

On the RTX 3050 laptop with BF16 verifier weights, the warm app models
occupied 633.66 MiB before loading the verifier and 1,636.33 MiB afterward.
Loading the verifier including checksum and imports took 6.61 s in one run.

| Additional check over 300 queries | Median | 95th percentile | Total peak allocated |
| --- | ---: | ---: | ---: |
| First photo | 259 ms | 385 ms | 1,662 MiB |
| Three as one batch | 680 ms | 962 ms | 1,712 MiB |

The first-photo verifier accepted the red bowling ball and warned on
the green substitution (31). It missed the reversal of who was pouring
water on whom (58) and swapped instrument positions (69). Confirmation
query 55 placed its correct photo fifth, beyond both shortlists. The
other six false alarms for the single method occurred despite the correct
photo ranking first. Batch and single forward passes can give slightly
different scores. For example, the genuine armchair query (61) scored
−0.75 alone and −0.875 in the batch, crossing the warning boundary.

The additional false alarms argue against automatic deployment. A follow-up
could reserve a strong warning for agreement between CLIP and the verifier.
That idea arose after inspecting these results and needs a fresh evaluation
with independently checked labels and larger galleries.

### 6E · Model agreement on 100 validation photos

Use the model setup above. Run the following commands from the project root.

```powershell
.\.venv\Scripts\python.exe -m evaluation.agreement
.\.venv\Scripts\python.exe -m evaluation.agreement_report
```

The [local report](../.venv/agreement-report.html) compares each original
caption, its result after removing the source, and a modified caption with the
source restored. Filter for incorrect decisive calls to see the failures.
[Local scores](../.venv/agreement.csv) include the first image ID and times.

Both cutoffs were frozen from 6B and 6D. Check the same first photo with
CLIP and SmolVLM. Scores at or above both cutoffs yield strong, two below
yield unclear and disagreement yields possible. No query-specific tuning.
The experiment tests these model decisions alone. The optional app also
softens a strong call when existing detection checks raise a concern.

The gallery uses validation rows 100–199, disjoint from the three prior
mismatch galleries. The assistant reviewed the 100 photos in contact sheets
and selected 30 specific source captions from Flickr8k. A trailing spaced
period was removed. Each source was masked in a second search, leaving 99
candidates. The third search uses a [single edited detail](agreement_edits.psv)
against all 100. The original photo ranked first for every genuine caption.
Two English articles were corrected in the edits and the run repeated with
the same outcome counts. Source captions come from the dataset. The negative
labels are provisional assistant judgments without independent human review.
The gallery is larger, but still small and the three searches per photo are
correlated. Do not extrapolate these rates to a private archive.

| Search | Strong | Possible | No clear match |
| --- | ---: | ---: | ---: |
| Original caption | 20 | 10 | 0 |
| Source removed | 1 | 11 | 18 |
| Edited detail | 3 | 9 | 18 |

The combined rule gave no clear match for 36/60 negatives and 0/30 positives.
CLIP alone raised 47/60 and 7/30 warnings. The first-photo VLM alone raised
45/60 and 3/30. Agreement traded fewer false alarms for more uncertainty.
Both models gave strong support to four incorrect results. For example,
row 144 swapped which dog was lying down. Median extra verifier time was
253 ms on the RTX 3050 laptop. The app option remains experimental.

## Six exact-count queries, 30 December 2026

After preparing the local Flickr8k validation vectors below, run these from
the project root. The second command requires the reviewed rows in
`evaluation/count_labels.csv`. Review any new rows before scoring another run.

```powershell
python -m evaluation.count_search
python -m evaluation.count_report
```

Open `.venv/count-comparison.html` for side-by-side results. The first script
scores all 1,000 validation photos for each prompt, then applies the app's
parsed count rule to YOLO11n detections at 0.65. It saves up to five results
per mode in `.venv/count-results.csv` and extracts the corresponding photos.

I inspected 35 distinct photos as an AI assistant. I counted recognizable
subjects across the frame, including background figures and cropped bodies,
ignoring isolated fragments, reflections and pictures within the scene.
Counts of four or more are grouped as 4+. Some rows had been inspected in
earlier checks. These judgments have no independent human verification.
For example, row 335 includes a distant pedestrian and row 710 includes
a partially obscured person. Ambiguity matters for whole-photo counting.

| Prompt | Correct in first five, ordinary | Correct in first five, strict |
| --- | ---: | ---: |
| exactly one dog | 4/5 | 5/5 |
| exactly two dogs | 4/5 | 4/5 |
| exactly three dogs | 4/5 | 3/4 returned |
| exactly one person | 2/5 | 4/5 |
| exactly two people | 2/5 | 2/5 |
| exactly three people | 3/5 | 4/5 |

Strict filtering removed five incorrect and three correct entries from the
ordinary top fives. Seven replacements included six correct photos. The
strict lists had 22 correct among 29 returned versus 19 among 30 ordinary.
One slot went unfilled. First-place matches rose from 5/6 to 6/6.
Do not infer library-wide recall or tune thresholds from this small pool.
Strict filtering remains optional.

The count-first replay in `count_report` scored **23/30** on those same labels.
It uses the union of the two lists in the CSV. The strict list contains the
first five qualifying rows or every qualifying row if fewer than five exist.
The ordinary list contains enough remaining rows to fill any empty slots.
For “exactly three dogs” the fifth result was row 721, a correct fallback.
This replay reuses the earlier judgments. It gives no accuracy estimate for
crowded scenes or queries such as “more than 5 people”.

## Counting spot check, 30 December 2026

On the 1,000 validation photos, the existing blended five-view CLIP search
for `exactly three dogs` ranked rows 721, 534, 71, 667 and 226 first.
YOLO11n at 0.65 detected 2, 2, 3, 2 and 1 dogs respectively. Visual
inspection showed three dogs in 721 and two in 534. Filtering removed both.
This checks specific failure modes. It is not a count accuracy benchmark.

A separate Streamlit AppTest used those five rows and rows 32, 4, 369,
174 and 208. The optional filter kept only row 71 for three dogs. For
`a beach at sunset with two people and no cars` it returned rows 32, 369
and 4 in that order. The test also checked zero matches for two elephants,
exclusion-only behavior and reuse of the same ten image embeddings.

## Visual search examples, 30 December 2026

After preparing the validation vectors below, run
`python -m evaluation.visual_examples` to generate `.venv/similar-photos.html`.
It shows the closest other photo for eight fixed random references (seed 42).
These pairs illustrate center-to-center retrieval. Flickr8k captions do not
label which other photos should match each reference. Use separately labeled
visual queries before comparing accuracy or choosing alternative weights.

## Incremental analysis, 29 December 2026

Local single-run comparison using the first 110 Flickr8k validation photos,
in dataset order. Load YOLO and OpenCLIP once, use two PyTorch CPU threads,
then analyze the first 100. For the next 110-file selection compare reusing
the first 100 against starting empty. Both runs include checking file contents,
writing temporary copies, object detection and five-view CLIP indexing.
Upload, model loading, search and display are excluded. The app loads a
detector when it has new work, so its total wait may be longer.

| Selection | Unique photos processed | File preparation | YOLO | CLIP | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial 100 | 100 | 0.169 s | 8.585 s | 11.355 s | 20.109 s |
| Add 10 | 10 | 0.182 s | 0.761 s | 1.178 s | 2.120 s |
| Full rebuild of 110 | 110 | 0.178 s | 7.642 s | 12.587 s | 20.407 s |

All 110 content keys and five-view vectors matched exactly. A separate
Streamlit test with reordered files, duplicates, removal, a rename and a
same-name replacement differed from a fresh rebuild by at most 7.83e-8
in similarity scores. Batch composition can change floating-point rounding.

## Phase 3, exact CPU search on 29 December 2026

Use the validation file described below. Install FAISS only in the local
benchmark environment. Generate a fresh cache after any change to model,
preprocessing, prompts or dataset. Keep generated vectors out of Git.

```powershell
python -m pip install faiss-cpu==1.16.1
python -m evaluation.validation_vectors .venv/flickr8k-validation.parquet .venv/five-view-validation.npz
python -m evaluation.faiss_benchmark .venv/five-view-validation.npz --synthetic 10000 50000
```

PyTorch 2.14.1 and FAISS 1.16.1 used two CPU threads per engine, shared
normalized float32 inputs, 20 warmups and rotating timing order. Each query
scores all five views, combines 70% center with 30% best corner and stably
sorts all photos for Show more. Timings exclude CLIP encoding, filtering,
index construction, export and UI. FAISS direct uses IndexFlatIP with all
IDs in input order. FAISS sorted retrieves all views with search, then restores
their photo order before aggregation. Taking just 20 views can miss top photos.

Median / 95th percentile in milliseconds per query on this Windows laptop

| Photos | Queries | PyTorch | FAISS direct | FAISS sorted |
| --- | ---: | ---: | ---: | ---: |
| 1,000 validation | 5,000 | 1.06 / 1.29 | 1.34 / 1.67 | 2.17 / 2.69 |
| 10,000 synthetic | 100 | 9.47 / 10.31 | 9.93 / 11.99 | 35.74 / 38.83 |
| 50,000 synthetic | 100 | 48.96 / 53.05 | 53.91 / 59.69 | 193.17 / 205.51 |

Synthetic rows use seeded random unit vectors and the first 100 validation
queries for timing only. Raw vector storage per engine was 9.77, 97.66 and
488.28 MiB. FAISS construction took 4.86, 24.98 and 250.15 ms respectively.
The direct variant also stores one 64-bit ID per view.

All 5,000 source ranks matched, giving 65.34% Recall@1, 88.58% Recall@5
and 0.7555 MRR. Top five order always matched. Both FAISS methods swapped
positions 19 and 20 for caption row 3113, the only first-page difference.
Full list order differed on 160 captions with maximum score difference
1.20e-7 or less. A second validation run reproduced these differences and
median times of 1.02, 1.30 and 2.07 ms respectively. Keep PyTorch for
exact full ranking. This does not evaluate approximate or GPU FAISS.

Run from the project root with the project's Python environment active. The benchmark
uses PyArrow, installed with Streamlit. The dataset stays local and is not needed
to run the app.

## Reproduce the validation run

Download the [Flickr8k validation split](https://huggingface.co/datasets/jxie/flickr8k)
into the ignored virtual environment folder in PowerShell.

```powershell
$data = ".venv/flickr8k-validation.parquet"
$url = "https://huggingface.co/datasets/jxie/flickr8k/resolve/56f58c967835f7c508d684f36bd7897cca9d7634/data/validation-00000-of-00001-7025a2b596f14b7b.parquet"
Invoke-WebRequest -Uri $url -OutFile $data
python -m unittest discover -s tests -v
python -m evaluation.benchmark $data
# Alternatively, save per-caption output (choose a fresh filename for each run)
python -m evaluation.benchmark $data --ranks .venv/center-corners.csv
```

The file contains 1,000 images and five captions per image. The benchmark searches
all 1,000 images for each caption and treats its source photo as the single
expected result. Other photos may also fit the caption. The test split stays
separate for a final evaluation after tuning.

## What the comparison measures

- **Single view** uses the standard center crop and original text embedding.
- **Center blended** uses the identical center crop with the app's query blend
  (65% original and 35% prefixed with “a photo of”, plus chunk handling above
  40 words). Compare these first two rows to isolate query processing.
- **Before fix** uses six views and blended prompts, with 30% weight on the best
  corner crop for every caption.
- **After fix** uses the same scoring with 50% weight on the best corner for
  captions containing a background keyword. The keyword group includes words like
  “behind” and “distance”, so it is only a proxy for searches about backgrounds.
- **Full padded** keeps the whole photo by adding borders to make it square.
- **Scene** averages the padded and center scores with weights of 60% and 40%.
- **Corner** gives the highest of four corner scores the specified percentage
  and the scene the remainder. Scene alone is the 0% case. The 30% result
  should match Before fix for every caption. All image variants use blended text.

- **Center + corner** replaces the scene with the center alone. The app uses the 30% variant.

All variants share the same model, decoded images and embedding pass.
The benchmark measures CLIP retrieval independently of YOLO, upload time and UI
rendering. Indexing time covers all six views. It is not a per-query latency.

Recall@1 and Recall@5 measure how often the source photo ranks first or within
the top five. Mean reciprocal rank (MRR) averages 1 divided by the source photo's
rank. Higher values are better for all three metrics.

## First validation run

OpenCLIP ViT-B-32 with `laion2b_s34b_b79k` weights took 144.1 seconds to index
1,000 images on an NVIDIA GeForce RTX 3050 6GB Laptop GPU.

| Captions | Method | Recall@1 | Recall@5 | MRR |
| --- | --- | ---: | ---: | ---: |
| All 5,000 | Single view | 62.96% | 87.46% | 0.7346 |
| All 5,000 | Before fix | 61.10% | 85.44% | 0.7187 |
| All 5,000 | After fix | 61.08% | 85.42% | 0.7187 |
| 174 keyword matches | Single view | 75.29% | 92.53% | 0.8285 |
| 174 keyword matches | Before fix | 75.29% | 93.68% | 0.8272 |
| 174 keyword matches | After fix | 74.71% | 93.10% | 0.8279 |

The keyword change cost one first-place match across the 174 relevant captions.
That is a small difference. The comparison with single view changes both the
image scoring and prompt processing, so it cannot isolate which change caused
the larger overall gap.

## Phase 2 experiment 1, 29 December 2026

All three Phase 1 controls reproduced the table above to displayed precision.
No caption exceeded 40 words. Only the prompt blend changed between center runs.

| Captions | Center prompt | Recall@1 | Recall@5 | MRR |
| --- | --- | ---: | ---: | ---: |
| All 5,000 | Original | 62.96% | 87.46% | 0.7346 |
| All 5,000 | Blended | 63.18% | 87.46% | 0.7364 |
| 174 keyword matches | Original | 75.29% | 92.53% | 0.8285 |
| 174 keyword matches | Blended | 76.44% | 93.10% | 0.8361 |

Blending gained 39 first places and lost 28. Top five gained and lost 28 each.
With blended text held constant, corrected six-view scoring lost a net 105
first places versus center alone. Next isolate padding and corner weighting.

Shared six-view indexing took 129.0 s, with 11.72 MiB of CPU tensor storage.
Combined query evaluation took 187.5 s for four methods. Peak PyTorch CUDA
allocation including the model was 644.0 MiB. These are shared run costs.
Per-caption ranks are local in `.venv/prompt-validation.csv`.

## Phase 2 image views, 29 December 2026

All four earlier methods reproduced every rank in the prompt run. The fixed
30% and keyword-dependent controls also matched the corresponding weights on
every row. All methods below use blended text. Each cell shows overall results
followed by results for the 174 keyword captions.

| Method | Recall@1 | Recall@5 | MRR |
| --- | ---: | ---: | ---: |
| Center | 63.18% / 76.44% | 87.46% / 93.10% | 0.7364 / 0.8361 |
| Full padded | 46.60% / 61.49% | 70.90% / 82.76% | 0.5779 / 0.7109 |
| Scene | 56.92% / 70.11% | 81.88% / 89.66% | 0.6806 / 0.7909 |
| Corner 10% | 58.68% / 72.41% | 83.36% / 92.53% | 0.6964 / 0.8080 |
| Corner 20% | 60.24% / 72.41% | 84.44% / 91.95% | 0.7098 / 0.8086 |
| Corner 30% (Before fix) | 61.10% / 75.29% | 85.44% / 93.68% | 0.7187 / 0.8272 |
| Corner 50% | 62.14% / 74.71% | 86.04% / 93.10% | 0.7284 / 0.8279 |
| After fix | 61.08% / 74.71% | 85.42% / 93.10% | 0.7187 / 0.8279 |

Center to scene gained 333 first places and lost 646. Scene to After fix
gained 320 and lost 112. The comparison cannot separate border effects from
changes in subject scale or framing. Next test center plus corners without padding.

Local ranks are in `.venv/views-validation.csv`. Shared indexing took 127.0 s
(11.72 MiB CPU index), combined evaluation 189.1 s, peak CUDA tensors 644.0 MiB.
Single-view indexing and independent query costs remain unmeasured.

## Phase 2 center and corners, 29 December 2026

Use the same blended text, replacing the scene score with the center score.
Each cell lists all 5,000 captions followed by the 174 keyword matches.
All earlier ranks reproduced exactly. Local output is `.venv/center-corners.csv`.

| Best corner weight | Recall@1 | Recall@5 | MRR |
| --- | ---: | ---: | ---: |
| 0% | 63.18% / 76.44% | 87.46% / 93.10% | 0.7364 / 0.8361 |
| 10% | 64.30% / 78.16% | 88.00% / 92.53% | 0.7462 / 0.8487 |
| 20% | 65.20% / 78.74% | 88.58% / 92.53% | 0.7534 / 0.8517 |
| 30% | 65.34% / 78.74% | 88.58% / 92.53% | 0.7555 / 0.8527 |
| 50% | 65.26% / 78.74% | 88.44% / 93.10% | 0.7552 / 0.8522 |

At 30%, 239 captions gained first place and 131 lost it versus center alone.
Top five gained 117 and lost 61, including a net loss of one keyword match.
Versus previous six-view scoring, net gains were 213 first places and 158 top-five matches.
The lead over 50% was only four first places. This is a validation candidate.
Accuracy uses a shared six-view pass. The test split was still untouched at this stage.

### Standalone costs

Run each layout in a fresh process with the same local model and validation file.

```powershell
foreach ($layout in 'center','app','legacy') {
    python -m evaluation.profile_views .venv/flickr8k-validation.parquet $layout
}
```

One RTX 3050 Laptop GPU run per layout, four photos per batch. Indexing includes
decoding and preprocessing 1,000 files after model setup and Parquet extraction.
Query time is the median of the first 100 captions after five warmups, including
blended text encoding and scores for all photos, excluding filtering, sorting
and display. The five-view run uses 30% corner weight. Peak working set includes
the whole Python process (Windows with psutil). GPU figures cover allocated
PyTorch tensors including model weights. Small timing differences may be noise.

| Layout | Index time | CPU index | Median query | Peak GPU | Peak working set |
| --- | ---: | ---: | ---: | ---: | ---: |
| Center | 43.08 s | 1.95 MiB | 35.87 ms | 602.6 MiB | 1636.7 MiB |
| Center + corners (app) | 108.80 s | 9.77 MiB | 36.46 ms | 635.7 MiB | 1685.4 MiB |
| Six views (legacy) | 126.73 s | 11.72 MiB | 36.66 ms | 644.0 MiB | 1713.6 MiB |

## Frozen five-view evaluation

The standalone index contains the standard center plus four overlapping corners
and has shape [1000, 5, 512]. It reproduced all 5,000 saved validation ranks
exactly. Before evaluating test, we fixed blended text and 70% center plus 30%
best corner for every query, including keywords. Both center controls share the
same center embeddings. The local app and this evaluation now share the five-view encoder and scoring code.

```powershell
python -m evaluation.five_views .venv/flickr8k-validation.parquet --compare .venv/center-corners.csv
$test = ".venv/flickr8k-test.parquet"
$url = "https://huggingface.co/datasets/jxie/flickr8k/resolve/56f58c967835f7c508d684f36bd7897cca9d7634/data/test-00000-of-00001-42a2661d12c73e48.parquet"
Invoke-WebRequest -Uri $url -OutFile $test
if ((Get-FileHash $test).Hash -ne "f3bc4c3548ec1d9bb3c445c871cfcd3aca6003e3d4786e404fc9356b5215410d") { throw "Unexpected checksum" }
python -m evaluation.five_views $test
```

Each split has 1,000 distinct image files. No byte-identical files cross splits.
Longest side is 500 pixels for 987 validation and 986 test photos. The rest
are smaller. An eight-photo random validation sample (Python random seed 42)
included backlighting, motion blur and distant subjects. This visual check
does not establish how frequently these issues occur across the dataset.

### Held-out results, 29 December 2026

| Method | Recall@1 | Recall@5 | MRR |
| --- | ---: | ---: | ---: |
| Center, original text | 62.20% | 86.34% | 0.7288 |
| Center, blended text | 62.20% | 86.50% | 0.7297 |
| Frozen five views, blended text | 64.90% | 88.58% | 0.7515 |
| Five views, 150 keyword matches only | 70.00% | 88.00% | 0.7818 |

Across 5,000 test captions the fixed method gained 135 first places and 104
top-five results versus blended center. Keep further tuning on validation.
