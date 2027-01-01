# Be My Eyes: Grounded Scene Descriptions from a Single Photo

*Describe a photo for someone who can't see it: what is there, where it is as a clock direction, and how near.<br>
Two vision models joined by geometry. A language model that may only repeat what they measured.*

Université Paris-Est Créteil (UPEC) · AI and Innovation Workshop

[`Project page`](https://nosainwe.github.io/be-my-eyes/) | [`Notebook`](https://nosainwe.github.io/be-my-eyes/walkthrough.html) | [`Results`](docs/RESULTS.md) | [`Teaching guide`](docs/TEACHING_GUIDE.md) | [`BibTeX`](#citation)

**Be My Eyes: Grounded Scene Descriptions for Blind and Low-Vision Users from a Single Photo**<br>
*Nosa Peter Inwe*, AI and Innovation Workshop, UPEC, 2026

![Be My Eyes: photo, YOLO11 boxes, depth map, spoken description](docs/assets/teaser.png)

I detect objects with **YOLO11**, plus a second **YOLO11n I fine-tuned on mobility hazards** (stairs, poles,
manholes, guard rails, crosswalks, traffic cones). I predict a depth map from the same single photo with **Depth
Anything V2**. Fusion lays each box on the depth map and turns it into a clock direction, a distance band and a
near-to-far rank. Only that small scene JSON goes to a **language model**, never the pixels, and a **CHAIR-based
guardrail** checks every sentence against the detections and asks for one rewrite if anything was invented.
**Text-to-speech** reads the result out. Everything runs on a CPU in one Docker image, offline if needed.

> This is a teaching prototype. It misses objects and misjudges distance. Nobody should use it to decide whether a
> path is safe, and it never says "the path is clear".

## Table of contents
- [Results](#results)
- [Usage](#usage)
    - [Installation](#installation)
    - [Getting started](#getting-started)
    - [Evaluation](#evaluation)
    - [Training the hazard detector](#training-the-hazard-detector)
- [Model zoo](#model-zoo)
- [How it works](#how-it-works)
- [Repository layout](#repository-layout)
- [Documentation](#documentation)
- [License](#license)
- [Citation](#citation)

## Results

Every set of photos has one job. I choose thresholds on **tuning** or **validation** data and report numbers on a
**test** set that played no part in any choice, run once. Details and the reasoning:
[docs/RESULTS.md](docs/RESULTS.md) and [docs/QA_PREP.md](docs/QA_PREP.md).

**Detector (YOLO11s), COCO val2017.** Threshold chosen on 200 tuning photos by a fixed rule (precision ≥ 0.80, then
the highest recall): conf 0.40, NMS IoU 0.5. Reported on 100 different photos (934 boxes):

| metric | final test set | 95 % CI (bootstrap over photos) |
|---|---|---|
| precision | **0.819** | 0.776 – 0.860 |
| recall | 0.519 | 0.467 – 0.582 |
| recall, objects ≥ 1 % of the photo | 0.692 | 0.646 – 0.742 |
| mAP@0.5 | 0.662 | 0.626 – 0.745 |
| random boxes (what guessing scores) | precision 0.002 | |
| right clock direction for detected objects | 0.971 | |

**On a larger scale:** the same frozen settings on the 4,600 COCO val2017 photos I hadn't used give precision **0.831**
(95 % CI 0.824 to 0.838), recall 0.513 and mAP@0.5 0.613. YOLO26s, tuned by the same rule, finds slightly more on the
same photos (recall 0.528) at equal precision and speed. Details:
[docs/RESULTS.md](docs/RESULTS.md#the-large-test-yolo11s-against-yolo26s-on-4600-photos).

**Depth (Depth Anything V2 Small), NYU Depth v2 test, 50 photos with Kinect depth:**

| model | AbsRel ↓ | δ1 ↑ | object order matches measured order |
|---|---|---|---|
| **Depth Anything V2 Small**, scale-and-shift aligned | **0.060** | **0.959** | 91 % of pairs |
| DPT-hybrid (MiDaS v3), aligned | 0.093 | 0.920 | |
| Depth Anything V2 Metric Indoor, raw metres | 0.251 | 0.622 | (19 % too far: why I never speak metres) |

**Descriptions (rules mode), final test set:** CHAIR-i against the detections 0.000, against COCO ground truth
0.045 (every remaining error comes from the detector, none from the language side), 0 % of descriptions give metres.

**Hazard detector (my YOLO11n fine-tune), ROD test split, 400 photos, run once:** precision 0.48, recall
0.63, mAP50 0.56, mAP50-95 0.38, at conf 0.15 chosen on validation by F2.

## Usage

### Installation

1. Clone this repository:
```bash
git clone https://github.com/nosainwe/be-my-eyes
cd be-my-eyes
```

2. **Docker** (what I deploy). The first build downloads every model into the image (about 1.7 GB, once):
```bash
cp .env.example .env          # optional: paste a free GROQ_API_KEY or GEMINI_API_KEY
docker compose up --build     # then open http://localhost:8000
```
I tested the finished container with its network switched off (`--network none`): detection, depth, OCR and the
rules mode all run. Only an API language model needs the internet.

3. **Without Docker** (Python 3.11 recommended; RapidOCR has no wheel for 3.13 yet):
```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

4. **A local LLM, no API at all.** Install [Ollama](https://ollama.com), `ollama pull llama3.2:3b`, then pick
"ollama" in the page. Or pick "No LLM (rules)", which needs nothing.

### Getting started

Open `http://localhost:8000`, press **Take or choose photo**, and listen. The page shows each intermediate result:
boxes, depth map, the fused scene table, the JSON the LLM receives, the guardrail's verdict and the time per stage.
On a phone on the same Wi-Fi, open `http://<laptop-ip>:8000`.

From Python:
```python
from app import pipeline as P

out = P.run(open("photo.jpg", "rb").read(), provider="template")   # "groq", "gemini", "ollama", "local"...
print(out["description"])          # "Caution: a flight of stairs is close, at 12 o'clock. ..."
print(out["scene"])                # the JSON the language model sees
print(out["timings"])              # seconds per stage
```

The teaching notebook, [notebooks/be_my_eyes_walkthrough.ipynb](notebooks/be_my_eyes_walkthrough.ipynb), runs every
stage on real photos and draws what each one produces. Its first cell downloads the photos it needs. To read it
without running anything, open the [web version](https://nosainwe.github.io/be-my-eyes/walkthrough.html). After I change
the notebook, I export it again with
`jupyter nbconvert --to html --output-dir docs --output walkthrough notebooks/be_my_eyes_walkthrough.ipynb`.

### Evaluation

```bash
# COCO: development, tuning and final test sets (no photo in two sets; the script asserts it)
python -m eval.download_coco --n 100                                   # development set
python -m eval.download_coco --n 200 --out data/coco_tune --exclude data/coco_val_subset/annotations.json
python -m eval.download_coco --n 100 --out data/coco_test_final --seed 1 \
    --exclude data/coco_val_subset/annotations.json,data/coco_tune/annotations.json

python -m eval.tune_and_test                                           # choose on tuning, report on test, CIs
python -m eval.run_eval --data data/coco_test_final --ocr --out final_test_100   # the whole pipeline

# depth against measured metres
python -m eval.download_nyu --n 50 && python -m eval.depth_nyu

# grounded LLM against a free-form VLM, free local models, no key
python -m eval.run_eval --provider local --vlm --limit 50 --out coco50_local
```

Each run writes `results/<name>/report.md`, `metrics.json`, and for pipeline runs `per_image.jsonl` and a
`gallery.html` with boxes, depth maps and descriptions.

### Training the hazard detector

```bash
python -m eval.prepare_hazards --out data/hazards   # 1,500 / 300 / 400 photos from ROD, 6 classes, leakage check
bash eval/train_hazards.sh                          # YOLO11n, early stopping, plus the overfitting demo (CPU: hours)
python -m eval.hazard_report                        # threshold on validation, test once -> results/hazards/, models/hazards.pt
```

## Model zoo

| model | role | params | weights | licence |
|---|---|---|---|---|
| YOLO11s | 80 COCO classes | 9.4 M | `yolo11s.pt` (downloaded by Ultralytics) | AGPL-3.0 |
| **YOLO11n, hazards (mine)** | stairs, pole, manhole, guard rail, crosswalk, traffic cone | 2.6 M | [`models/hazards.pt`](models/hazards.pt) | AGPL-3.0 |
| Depth Anything V2 Small | relative depth | 25 M | `depth-anything/Depth-Anything-V2-Small-hf` | Apache-2.0 |
| DPT-hybrid (MiDaS v3) | depth comparison | 123 M | `Intel/dpt-hybrid-midas` | MIT |
| CLIP ViT-B/32 | scene type, zero-shot | 151 M | `openai/clip-vit-base-patch32` | MIT |
| RapidOCR (PP-OCR) | reading signs | small | bundled in the wheel | Apache-2.0 |
| Piper (VITS) | offline voices, EN and FR | 63 MB each | `rhasspy/piper-voices` | MIT code; each voice has its own licence |

Every threshold lives in [`app/config.py`](app/config.py), each with a comment saying where its value comes from.

## How it works

![Data flow](docs/slides/workflow_runtime.png)

1. **Detection.** YOLO11s finds objects (80 COCO classes); my YOLO11n adds six mobility hazards. Both give boxes in
   the photo's own pixels.
2. **Depth.** Depth Anything V2 predicts relative inverse depth, which I resize back to the photo's exact size so it
   lines up with the boxes, and normalise per photo with the 2nd and 98th percentiles.
3. **Fusion** ([`app/fusion.py`](app/fusion.py)). One depth per object: the median of the central half of its box.
   Clock direction from five sectors, 10 to 2 o'clock. Distance band at quartiles of nearness. Near-to-far rank,
   occlusion hints, and "possible obstacle" for close hazards between 11 and 1 o'clock.
4. **Language** ([`app/describe.py`](app/describe.py)). The LLM receives only the scene JSON and rules (only listed
   objects, clock directions, no metres, hazards first, never "the path is clear"). Temperature 0.2.
5. **Guardrail** ([`app/grounding.py`](app/grounding.py)). Every object word in the answer, English or French, is
   checked against the detections (CHAIR, Rohrbach et al., 2018). An invented object or a distance in metres sends it
   back for one rewrite. If the API fails, a rules-based sentence answers.
6. **Speech.** The browser's own voices by default, or Piper, edge-tts or gTTS on the server.

## Repository layout

```
app/                 the application
  config.py          every threshold, with the reason for its value
  detector.py        YOLO11 wrapper (used for both detectors)
  depth.py           Depth Anything V2, DPT/MiDaS and metric variants, all as one "nearness" map
  fusion.py          boxes + depth -> clock direction, distance band, order, occlusion, hazards
  describe.py        LLM prompts, guardrail retry, rules fallback, follow-up questions, VLM baseline
  grounding.py       hallucination and invented-distance checks (CHAIR)
  scene.py, ocr.py, tts.py    CLIP scene type, text reading, server voices
  pipeline.py        runs everything and times each stage
  main.py            FastAPI server; static/index.html is the accessible page
eval/                datasets, metrics, evaluation, tuning/test protocol, hazard training and report
models/hazards.pt    my fine-tuned hazard detector
notebooks/           the teaching notebook
results/             every report, metric file and gallery quoted in the docs
docs/                results, teaching guide, Q&A, video script, slides, and the project page (index.html)
tests/               unit tests (pytest, no model downloads)
```

## Documentation

* [docs/RESULTS.md](docs/RESULTS.md): every number, which data it comes from, and the failure analysis.
* [docs/TEACHING_GUIDE.md](docs/TEACHING_GUIDE.md): each component, why I chose it, the alternatives, every
  threshold, the metrics with formulas and papers, costs, risks, and what a GPU or a budget would change.
* [docs/QA_PREP.md](docs/QA_PREP.md): train, validation or test? epochs? overfitting? is it guessing? inference vs
  test? Answered with my numbers.
* [docs/VIDEO_SCRIPT.md](docs/VIDEO_SCRIPT.md) and [docs/slides/](docs/slides/): my recorded presentation.

## License

The code in this repository is released under the [GNU Affero General Public License v3.0](LICENSE), because it
builds on Ultralytics YOLO11 (AGPL-3.0); `models/hazards.pt` is a fine-tune of YOLO11n and inherits that licence.
Depth Anything V2 Small is Apache-2.0 (its Base and Large versions are CC-BY-NC-4.0). COCO images come from Flickr
under their own Creative Commons licences. The ROD sidewalk dataset, including the 3 photos in
`data/hazard_samples/`, is MIT-licensed. NYU Depth v2 is provided for research use by its authors.

## Citation

If you use this code or its evaluation protocol, please cite:

```bibtex
@misc{inwe2026bemyeyes,
  title  = {Be My Eyes: Grounded Scene Descriptions for Blind and Low-Vision Users from a Single Photo},
  author = {Inwe, Nosa Peter},
  note   = {AI and Innovation Workshop, Universit\'e Paris-Est Cr\'eteil},
  year   = {2026},
  url    = {https://github.com/nosainwe/be-my-eyes}
}
```

The methods I build on are listed with full references in [docs/TEACHING_GUIDE.md](docs/TEACHING_GUIDE.md#15-references).
