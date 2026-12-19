# My recorded presentation: script and set-up

**Nosa Peter Inwe** · AI and Innovation Workshop, UPEC · Prof. Masoud Navidi

What he asked for, from the end of the 15 December session: a video of at most 20 minutes, camera on, screen
recorded. Explain how the code works and how the data flows (with a flowchart), how it's deployed, every decision,
and the metrics. Upload it to his Google Drive or to the Teams assignment. Put the code on GitHub. He said to send
it before the first session of next term, which he thought starts around 18 January; I'll confirm the exact date on
Teams and aim to submit by the second week of January.

I'm aiming for 18 minutes so I've got 2 in hand. The timings below add up to 18:00.

---

## Before I press record

**Screen, in this order of tabs and windows** (so I never hunt for anything on camera):

1. `docs/slides/workflow_runtime.png` full screen (slide 1)
2. `docs/slides/workflow_evaluation.png` full screen (slide 2)
3. Browser tab: `http://localhost:8000` (the app, container already running)
4. VS Code with these files open as tabs, left to right: `app/config.py`, `app/detector.py`, `app/depth.py`,
   `app/fusion.py`, `app/describe.py`, `app/grounding.py`, `app/pipeline.py`, `Dockerfile`
5. Browser tab: `results/split_protocol/report.md` rendered (VS Code preview is fine)
6. Browser tab: `results/hazards/report.md` with its two plots
7. Browser tab: `results/final_test_100/gallery.html`, and a second one with `results/dev100_conf035/gallery.html` (my failure examples)
8. A terminal in the project folder

**Set-up**

* `docker compose up --build` the day before, so the image already has its models. On the day: `docker compose up`,
  wait for "Application startup complete", open `localhost:8000` once and describe a photo, so the first slow call
  isn't on camera.
* Recording: OBS Studio (free). One "Display capture" source plus a "Video capture device" for the webcam, small,
  bottom right. Microphone on, desktop audio on (so the app's voice is recorded). 1080p, 30 fps, MP4.
  On Windows, the Xbox Game Bar (Win+Alt+R) works too, but it can't add the webcam on top, so OBS is better.
* Close notifications (Windows: Focus assist on). Phone on silent.
* Have two test photos ready: `kitchen.jpg` (busy, objects at several distances; any photo of my own room works)
  and `data/hazard_samples/stairs_IMG_20722.jpg` (for the hazard model).
* Speak slowly. If I lose my place, pause, and cut it later; nobody needs to see a perfect take.

---

## The script

The words in normal type are what I say. Lines in *italics* are what I do on screen. I don't have to read word for
word; it's there so I don't freeze.

### 0:00 – 0:45 · Who I am and what it does (camera large)

Hello, I'm Nosa Peter Inwe, and this is my project for the AI and Innovation Workshop with Professor Navidi:
Be My Eyes. Someone who can't see takes a photo, and my app tells them what's in front of them, where each thing is
as a clock direction, and what's near or far. Then it reads that out loud.

I'll show it working first, then the flowchart, then the code file by file, then how it's deployed, and I'll finish
with the metrics: how I measured it, on which data, and where it fails.

### 0:45 – 2:00 · Live demo

*Switch to the app tab. Provider "No LLM (rules)" or Groq if the key works. Voice: browser.*

This is the app, running in a Docker container on my laptop. I'll give it a photo of a kitchen.

*Choose `kitchen.jpg`. Let it speak. Don't talk over it.*

What you just heard came from four steps. On the left, the boxes from the object detector. Here, the depth map: bright
means near. This table is the fused scene: each object with its clock direction, a distance band and a rank from
nearest to farthest. And this is the JSON that the language model receives. It never sees the photo itself, only this.

*Point at the timing bar.* Each stage is timed. Depth is the slow one: on my laptop's CPU it takes about half a second of the roughly 0.9 seconds the perception side needs.

*Choose `data/hazard_samples/stairs_IMG_20722.jpg`.*

"Caution: a flight of stairs is close, at 12 o'clock." COCO has no stairs class at all. That sentence comes from a
second detector I trained myself; I'll come back to how in the metrics.

*Tick "Compare with free-form VLM" only if a key is set; otherwise skip.*

### 2:00 – 3:30 · The flowchart (slide 1)

*Switch to `workflow_runtime.png`.*

Here's how data flows. A photo comes in, I fix its rotation from the EXIF data and cap it at 1280 pixels.

It goes to two models that never talk to each other. YOLO11 gives boxes and labels. Depth Anything V2 gives a
depth map for every pixel. OCR reads any text, and CLIP guesses the type of scene.

The key idea is the green box, fusion. Both outputs live in the same pixel coordinates, so I lay each box on the
depth map and read the depth inside it. That's geometry, not a model. Fusion produces a small JSON: what, which
clock direction, how near, what's in front of what, and which objects could be in the way.

Only that JSON goes to the language model. The guardrail then checks the sentence: did it name an object that
wasn't detected, or give a distance in metres? If so, it gets one chance to rewrite. Then text-to-speech.

Everything inside the dashed line runs in one Docker container.

### 3:30 – 9:30 · The code, file by file

*VS Code. Keep each file on screen for the time given.*

**`config.py` (0:45).** I start here because every threshold lives in this one file, each with a comment saying
why. Confidence 0.40, and the comment says where it comes from: I chose it on 200 separate tuning photos, I'll
come back to that in the metrics. NMS IoU 0.5. At most 15 objects, because nobody can take in 40 by ear.

**`detector.py` (0:45).** A thin wrapper around Ultralytics YOLO11s. One forward pass: the backbone extracts
features, the neck mixes scales, the head predicts a box and 80 class scores at every grid cell. Then the confidence
filter and non-maximum suppression, which removes duplicate boxes on the same object. Ultralytics letterboxes the
photo to 640 and maps boxes back, so they come out in the photo's own pixels. I chose the small model, `s`: on
Ultralytics' table it's 7.5 points of mAP better than nano for about 34 milliseconds more.

**`depth.py` (1:00).** Depth from one photo is ambiguous up to scale: a toy car up close and a real car far away
can look identical. So Depth Anything V2 predicts *relative* inverse depth, correct up to an unknown scale and
shift. Bigger means closer, but it isn't metres. *Point at the resize line.* This line is the coordinate alignment:
the network works at 518 pixels, and I resize its output back to the exact photo size, otherwise I'd read depth from
the wrong place. Then I normalise with the 2nd and 98th percentiles, so a few noisy pixels can't stretch the scale.

**`fusion.py` (1:15).** *Point at `object_depth`.* One depth per object: the median of the central half of the box.
A box around a person also contains the wall behind them; the centre is mostly person and the median ignores the
rest. A mean would average person and wall. *Point at `_sector`.* Clock directions: five sectors from 10 to 2
o'clock, which is how orientation and mobility instructors teach blind people to describe direction. *Point at the
bands.* Distance bands at quartiles of nearness. And the hazard rule: a person, chair, bike and so on, close, and
between 11 and 1 o'clock, gets said first.

**`describe.py` and `grounding.py` (1:30).** *Show the system prompt.* The rules: only listed objects, clock
directions, no metres, hazards first, never say the path is clear. Temperature 0.2 to keep it from improvising.
*Switch to `grounding.py`.* After it answers, I pull every object word out of the text, in English and French, and
compare it with the detections. That's the CHAIR metric from Rohrbach et al., 2018, used as a guard. If it invented
something, I send back the exact complaint and ask once more. Only once, because each retry costs time. If the API
fails, a rules-based sentence answers, so the user always hears something.

**`pipeline.py` (0:45).** Runs the stages in order, times each one, and returns the scene, the sentence and the
images you saw in the page. `main.py` is the FastAPI server: `/api/describe`, `/api/ask` for follow-up questions,
`/api/tts` for server voices.

### 9:30 – 11:00 · Deployment

*Open the `Dockerfile`.*

The container starts from Python 3.11 slim. I install the CPU-only build of PyTorch, which is about 200 MB instead of
2.5 GB with CUDA. Then the requirements. This line downloads every model *during the build*, and the next one
switches Hugging Face to offline mode. So the image contains everything, and I tested it with the network switched
off completely, `--network none`: detection, depth, OCR and the rules mode all work. Only an API language model
needs the internet. There's a health check on `/api/health`.

*Terminal:* `docker ps` *(show it healthy).*

To run it anywhere: clone the repository from GitHub, copy `.env.example` to `.env`, optionally paste a free Groq
key, and `docker compose up --build`. A phone on the same Wi-Fi can open the laptop's address and take photos.

For the cloud, the image runs on any container host; it needs about 2 GB of RAM, so free 512 MB tiers are too small.

### 11:00 – 16:30 · Metrics, and which data each number comes from

*Slide 2, `workflow_evaluation.png`.*

This is the part I care most about. Every dataset here has exactly one job. The rule is: I make choices on tuning or
validation data, and the number I report comes from a test set that played no part in any choice.

For the detector, I don't train on COCO; Ultralytics did. I had 100 development photos, which I built and debugged
the whole app on. In my first version I chose my threshold on those same photos and reported precision on them.
That's a mistake: the reported number has seen my choice. So I drew 200 new photos for tuning, wrote my rule as a
requirement, at least 80 % of the objects I keep must be real, and within that, find as many as possible. It
chose 0.40. Then I drew a third set of 100 photos and ran it once.

*Switch to `results/split_protocol/report.md`.*

On that final test set: precision 0.82, with a 95 % bootstrap interval from 0.78 to 0.86. Recall 0.52, or 0.69 on
objects big enough to matter. mAP at IoU 0.5 is 0.66.

Precision is the share of what I *said* that was real. Recall is the share of what was *there* that I found. A
prediction counts if it has the right class and overlaps a true box with an IoU of at least 0.5: the overlap divided
by the union. I wrote those functions myself, in `eval/metrics.py`.

*Point at the F1 plot.* Lowering the threshold raises recall and lowers precision. For a blind user that trade
isn't symmetric. A false object is spoken out loud as a fact; a missed cup is silent.

Is 0.52 recall low? COCO labels every spoon in the background, so yes, it looks low. Is it guessing? I measured
guessing: random boxes with realistic classes and sizes get a precision of 0.002. Mine is 0.82.

*Switch to the gallery, scroll to the description metrics.*

On the descriptions: CHAIR measures objects mentioned that aren't really in the photo. Against the detections, it's zero:
the sentence never names something the models didn't find. Against the COCO ground truth it's 0.045, about one
spoken object in twenty, and every one of those comes from the detector, not from the language model. My guardrail stops the language model inventing things. It can't fix
a wrong detection.

*Slide 2 again, middle column.*

For depth, COCO has no ground truth, so I used 50 photos from NYU Depth v2, recorded with a Kinect, with distances in
metres. Depth Anything V2 gets an AbsRel of 0.060 and a δ1 of 0.959, which is the standard Eigen et al. metric. The
near-to-far order of my objects matches the measured order for 91 % of pairs. I tuned nothing on NYU.

*Switch to `results/hazards/report.md`.*

My biggest weakness is vocabulary: COCO has no stairs, poles or kerbs. So I fine-tuned a small YOLO, nano, on six
mobility hazards from the ROD sidewalk dataset: stairs, poles, manholes, guard rails, crosswalks and traffic cones.
1,500 training photos, 300 for validation, 400 for test.

*Point at the loss curves.* Both losses fall together, and validation mAP at IoU 0.5 climbs from 0.10 to 0.57.
Validation loss was still at its lowest in the last epoch, so early stopping never fired: forty epochs stopped
before overfitting, and more would probably still help a little. I stopped at forty because each epoch takes about
three and a half minutes on my CPU.

I chose its threshold on the validation set, not the test set, and with a different rule: F2, which counts recall
twice. For a cup I protect precision; for stairs, missing them is the worse mistake. On the 400 test photos, run
once: recall 0.63, precision 0.48, mAP50 0.56. Cones and stairs work well, AP50 0.93 and 0.76. Manholes and guard
rails don't, 0.17 and 0.27: they're flat, low-contrast and easy to confuse with the road. And half of the hazard
calls are false alarms at this threshold, which is the price of the recall rule, and something only a study with
blind users could tell me is acceptable.

*Point at the overfitting plot.* To show what overfitting looks like, I trained the same model on only 100 photos
with augmentation switched off. Training loss falls from 10.4 to 1.1. Validation loss starts
at 11.3 and ends at 11.2: it never follows. Validation mAP tops out at 0.09, against 0.59 for the real run. It learnt
its hundred photos by heart. That's why I use early stopping on the validation set and
keep the best epoch, not the last.

*Latency, from the report.* The whole perception side takes about 0.9 seconds a photo on my laptop's CPU, measured on the development run.
A GPU would bring it under a tenth of a second.

### 16:30 – 17:30 · Where it fails, and what I'd do with more

*Development gallery (`results/dev100_conf035/gallery.html`): show two failures.*

Here a parking meter fills the bottom of the frame, so it takes "very close" and the cars a few metres behind it
become "far". That's relative depth: "very close" means "closest in this photo". And here, a yellow truck called a bus.

With more money or hardware: a stereo camera or LiDAR for real metres, a GPU for bigger models at video rate,
segmentation masks for exact per-object depth, and a proper study with blind users, which is the only evaluation
that really counts.

### 17:30 – 18:00 · Close (camera large)

To sum up: two models joined by geometry, a language model that only rephrases what was measured, a guardrail that
checks it, all in one container. Every threshold was chosen on tuning data and every reported number comes from a
test set used once. And the rule I never break: it never says the path is clear. It's an extra pair of eyes, not a
replacement for a cane. Thank you.

---

## After recording

1. Trim the start and end (the free Shotcut or Clipchamp on Windows both do it). Check it's under 20:00.
2. Export MP4, 1080p. Name it `Inwe_Nosa_BeMyEyes.mp4`.
3. Upload to the Teams assignment, or the Google Drive folder he shares. If the file is too big for Teams, upload
   to Google Drive and paste the link in the assignment.
4. In the same submission, paste the GitHub link. Make sure the repository is public, or that he's invited.

## If something breaks while recording

* No internet: provider "No LLM (rules, offline)", voice "browser". Everything else runs in the container.
* The app hangs on the first photo: that's model loading. Describe one photo before recording.
* I misspeak a number: keep going, say it again correctly. Cut later if it bothers me.
