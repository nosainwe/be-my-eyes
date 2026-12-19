# My 15-minute class plan

**Nosa Peter Inwe** · AI and Innovation Workshop, UPEC · Prof. Masoud Navidi · 18 December 2026

Prof. Navidi's brief says *teach it, don't report it*: a live demo, the board and my code. He assesses concept,
technology, choices, deployment and metrics, so I've made sure each of those gets its own minute or two.

The day before, I build the image (`docker compose up --build`) so the models are already baked in. In the room I
start the container, open `localhost:8000`, put my phone on the same Wi-Fi, and keep
`results/dev100_conf035/gallery.html` open in a second tab. My `.env` holds a Groq key, and Ollama runs in the
background in case the Wi-Fi dies. Volume up.

| min | what I do | what the class should take away |
|---|---|---|
| 0-1 | I close my eyes, a classmate hands me my phone, I photograph the room and let it speak. | The goal, felt before it's explained. |
| 1-3 | I draw the pipeline from the README on the board. Two models that never talk to each other, joined by geometry: boxes laid on a depth map. | How you chain models. |
| 3-5 | **YOLO.** I show the boxes image: one forward pass, grids, confidence, NMS. Why YOLO11s (the speed table). Why 0.40 (chosen on a tuning set, reported on a separate test set). The catch: 80 COCO classes, so no stairs, doors or kerbs; my fine-tuned hazard model adds stairs, poles and cones. | Detection, and a threshold backed by data. |
| 5-8 | **Depth.** I show the depth map and list the cues: perspective, size, occlusion, the ground plane. Relative inverse depth has an unknown scale and shift, hence no metres. Why Depth Anything V2 beat MiDaS for me. On the board: `Z = f · B / d` for the stereo alternative. | Relative vs metric depth, the core idea of the brief. |
| 8-9 | **Fusion.** I open `fusion.py`: the centre-median depth (I draw a person box with wall pixels round it), the clock sectors, the quartile bands, the hazard rule. Then the scene JSON panel. | Coordinate alignment and statistics that background can't wreck. |
| 9-11 | **LLM and guardrail.** I show the system prompt rules, then tick "Compare with free-form VLM" on a busy photo. The VLM reads better but invents things, and the badges catch it. CHAIR and my numbers. | Grounding vs hallucination, and why my LLM never sees pixels. |
| 11-12 | **TTS and extras.** I switch voices (browser, then edge), switch to French, ask "Is there somewhere to sit?" out loud, and point the camera at a sign for OCR. | Local vs API options, and what they cost. |
| 12-14 | **Metrics and failures.** I open report.md: precision, recall, mAP50, position agreement, depth agreement, latency per stage. Then 2 or 3 failures from the gallery: the parking-meter photo where cars a few metres away turn "far", the truck called a bus, the giant bat sculpture nobody detects. | What each metric means, and honest error analysis. |
| 14-15 | **Docker and what's next.** `docker ps`, the Dockerfile (CPU torch, baked models, offline mode, health check). What a GPU or a budget would let me do (guide section 12). And the rule I never break: it never says "the path is clear". | Deployment, plus some critical distance from my own work. |

If the network dies: I switch to "No LLM (rules, offline)" with the browser voice. Everything else already runs inside the container.
