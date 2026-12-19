# Copyright (c) 2026 Nosa Peter Inwe. AI and Innovation Workshop, UPEC (Prof. Masoud Navidi).
# Licensed under the GNU Affero General Public License v3.0. See LICENSE.

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK="#1f2933"; MUTED="#52606d"
C={"in":"#e3f0ff","model":"#fff1d6","geo":"#e6f6ea","llm":"#f3e8ff","out":"#ffe4e6","dep":"#f1f5f9","data":"#eef2ff"}
EDGE={"in":"#3b82f6","model":"#d97706","geo":"#16a34a","llm":"#9333ea","out":"#e11d48","dep":"#64748b","data":"#4f46e5"}

def box(ax,x,y,w,h,title,sub,kind,fs=15):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.006,rounding_size=0.012",fc=C[kind],ec=EDGE[kind],lw=2))
    if not sub:
        ax.text(x+w/2,y+h/2,title,ha="center",va="center",fontsize=fs,weight="bold",color=INK); return
    ty=y+h-0.032 if h>0.15 else y+h*0.68
    ax.text(x+w/2,ty,title,ha="center",va="center",fontsize=fs,weight="bold",color=INK)
    ax.text(x+w/2,(ty-0.022+y)/2 if h>0.15 else y+h*0.30,sub,ha="center",va="center",fontsize=fs-4.5,color=MUTED,linespacing=1.35)

def arrow(ax,a,b,label=None,rad=0.0,color=INK,ls="-",lx=0,ly=0.012):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=18,lw=1.8,color=color,ls=ls,connectionstyle=f"arc3,rad={rad}"))
    if label: ax.text((a[0]+b[0])/2+lx,(a[1]+b[1])/2+ly,label,ha="center",fontsize=10.5,color=MUTED,style="italic")

def header(ax,title,sub):
    ax.text(0.03,0.95,title,fontsize=28,weight="bold",color=INK,va="top")
    ax.text(0.03,0.885,sub,fontsize=14,color=MUTED,va="top")
    ax.text(0.97,0.025,"Nosa Peter Inwe · AI and Innovation Workshop, UPEC · Prof. Masoud Navidi",ha="right",fontsize=11,color=MUTED)

def runtime():
    fig=plt.figure(figsize=(19.2,10.8),dpi=100); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
    header(ax,"Be My Eyes: how one photo becomes a spoken description","Two models that never talk to each other, joined by geometry. The LLM is the voice, not the eyes.")
    # deployment frame
    ax.add_patch(FancyBboxPatch((0.17,0.12),0.66,0.70,boxstyle="round,pad=0.004,rounding_size=0.015",fc="none",ec=EDGE["dep"],lw=1.5,ls="--"))
    ax.text(0.18,0.835,"Docker container  ·  FastAPI (app/main.py)  ·  CPU-only PyTorch  ·  models baked in, runs with --network none",fontsize=11.5,color=EDGE["dep"])
    box(ax,0.02,0.44,0.12,0.14,"Photo","phone or webcam\nEXIF-rotated\nmax side 1280 px","in")
    box(ax,0.20,0.62,0.17,0.13,"YOLO11s","boxes, 80 COCO classes\nconf ≥ 0.40, NMS IoU 0.5","model")
    box(ax,0.20,0.445,0.17,0.13,"Depth Anything V2 S","relative inverse depth\nresized back to photo size","model")
    box(ax,0.20,0.27,0.17,0.13,"RapidOCR","signs and labels\nconf ≥ 0.6 (optional)","model")
    box(ax,0.20,0.14,0.17,0.10,"CLIP (zero-shot)","scene type if p ≥ 0.4","model",fs=13)
    box(ax,0.43,0.40,0.17,0.26,"Fusion","depth = median of box centre\nclock sector 10 to 2 o'clock\nband: very close … far\nnear-to-far rank\nocclusion · hazards first","geo")
    box(ax,0.43,0.20,0.17,0.13,"Scene JSON","small, structured,\nthe only thing the LLM sees","geo")
    box(ax,0.66,0.53,0.14,0.14,"LLM","Groq / Gemini / Ollama /\nlocal Qwen / rules\ntemperature 0.2","llm")
    box(ax,0.66,0.30,0.14,0.15,"Guardrail","CHAIR check: object not\ndetected? metres given?\n→ one rewrite","llm")
    box(ax,0.86,0.29,0.12,0.13,"Speech","browser voice · Piper\nedge-tts · EN / FR","out")
    box(ax,0.86,0.10,0.12,0.13,"Page","boxes, depth map,\nJSON, timings, badges","out")
    for y in (0.685,0.51,0.335): arrow(ax,(0.14,0.51),(0.20,y))
    arrow(ax,(0.14,0.48),(0.20,0.19))
    arrow(ax,(0.37,0.685),(0.43,0.60),"boxes"); arrow(ax,(0.37,0.51),(0.43,0.52),"depth map",ly=0.015)
    arrow(ax,(0.37,0.335),(0.43,0.27),"text",ly=0.012); arrow(ax,(0.37,0.19),(0.43,0.235),"scene",ly=-0.03)
    arrow(ax,(0.515,0.40),(0.515,0.33))
    arrow(ax,(0.60,0.265),(0.66,0.58))
    ax.text(0.615,0.36,"JSON\n+ rules",fontsize=10.5,color=MUTED,style="italic",ha="center")
    arrow(ax,(0.73,0.53),(0.73,0.45))
    arrow(ax,(0.80,0.40),(0.80,0.58),rad=0.6,color=EDGE["llm"],ls="--"); ax.text(0.848,0.49,"retry\nonce",fontsize=10,color=EDGE["llm"],ha="center")
    arrow(ax,(0.80,0.355),(0.86,0.355),"pass",ly=0.01)
    arrow(ax,(0.92,0.29),(0.92,0.23))
    ax.text(0.03,0.05,"Measured per stage on CPU (final test set): see RESULTS.md.   Never says \"the path is clear\": a missed object is not proof of empty space.",fontsize=12.5,color=INK)
    fig.savefig("docs/slides/workflow_runtime.png"); plt.close(fig)

def evaluation():
    fig=plt.figure(figsize=(19.2,10.8),dpi=100); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
    header(ax,"How I measured it: every dataset has one job","Choices are made on tuning or validation data. The number I report comes from a test set that played no part in any choice.")
    cols=[("DETECTOR (YOLO11s, COCO)",0.03),("DEPTH (Depth Anything V2)",0.355),("NEW: HAZARD FINE-TUNE (YOLO11n)",0.68)]
    for t,x in cols: ax.text(x+0.145,0.80,t,ha="center",fontsize=15,weight="bold",color=INK)
    rows=[
     [("Training","COCO train2017, done by Ultralytics.\nI never touch it.","data"),
      ("Development · 100 photos","built and debugged the app on these;\nnumbers here are optimistic","dep"),
      ("Tuning · 200 photos","pick conf + NMS IoU only.\nRule: precision ≥ 0.80, max recall","model"),
      ("Final test · 100 photos","looked at once. P 0.82 (CI 0.78-0.86)\nrandom guessing: P 0.002","out")],
     [("Training","Depth Anything V2 authors:\nsynthetic teacher → 62 M pseudo-labels","data"),
      ("COCO (no depth labels)","agreement with MiDaS/DPT,\nground-plane check","dep"),
      ("Nothing tuned on NYU","bands are fixed quartiles,\nnot fitted to NYU","model"),
      ("NYU Depth v2 test · 50 photos","Kinect metres. AbsRel 0.060, δ1 0.959,\nobject order right for 91 % of pairs","out")],
     [("Train · 1,500 photos","ROD sidewalk dataset, 6 classes COCO lacks:\nstairs, pole, manhole, guard rail, crosswalk, cone","data"),
      ("Validation · 300 photos","early stopping (patience 10),\nbest epoch kept; loss watched for overfitting","model"),
      ("Leakage check","near-duplicate photos between\ntrain and test, reported separately","dep"),
      ("Test · 400 photos","looked at once, after training.\nmAP50 per class","out")]]
    ys=[0.63,0.47,0.31,0.15]
    for (t,x),col in zip(cols,rows):
        for (tt,ss,k),y in zip(col,ys):
            box(ax,x,y,0.29,0.12,tt,ss,k,fs=14)
        for y0,y1 in zip(ys[:-1],ys[1:]): arrow(ax,(x+0.145,y0),(x+0.145,y1+0.12))
    ax.text(0.03,0.075,"Validation/tuning metrics are not my result: I used them to choose, so they are biased upwards. Test metrics need labels; inference (the live app) has none, so it can't be scored.",fontsize=12.5,color=INK)
    fig.savefig("docs/slides/workflow_evaluation.png"); plt.close(fig)

runtime(); evaluation()
