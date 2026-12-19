# Copyright (c) 2026 Nosa Peter Inwe. AI and Innovation Workshop, UPEC (Prof. Masoud Navidi).
# Licensed under the GNU Affero General Public License v3.0. See LICENSE.

"""I build a small mobility-hazard dataset from ROD (Real-Time Obstacle Detection), Amirkabir University, MIT licence:
https://huggingface.co/datasets/ashirkhurram07/Obstacle-Detection-Dataset-YOLO  (24,326 sidewalk photos, 25 classes,
made for visually impaired and distracted pedestrians, with its own train / valid / test split).

I keep the 6 classes COCO doesn't have and a blind pedestrian cares about, and only photos containing at least one:
  stairs, pole (electrical pole), manhole, guard rail, crosswalk, traffic cone
Then I sample 1,500 train, 300 validation and 400 test photos (seed 0) to fit a CPU budget. I keep ROD's own split,
so the same photo can never end up in two of my sets.

Leakage check: ROD merges 26 Roboflow collections, which often contain augmented copies of the same photo. I compare
a 16x16 average hash of every val/test photo with every train photo and list those within 10 bits of a train photo
as near-duplicates, so I can report test results with and without them.

Usage: python -m eval.prepare_hazards --out data/hazards
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

REPO = "https://huggingface.co/datasets/ashirkhurram07/Obstacle-Detection-Dataset-YOLO/resolve/main/"
KEEP = {4: 0, 6: 1, 11: 2, 13: 3, 14: 4, 18: 5}  # ROD id -> my id
NAMES = ["stairs", "pole", "manhole", "guard rail", "crosswalk", "traffic cone"]
N = {"train": 1500, "valid": 300, "test": 400}
MINE = {"train": "train", "valid": "val", "test": "test"}


def fetch(url: str) -> bytes:
    # curl respects my proxy settings and retries; plain urllib sometimes doesn't
    return subprocess.run(["curl", "-sfL", "--retry", "5", url], check=True, capture_output=True).stdout


def ahash(img: Image.Image) -> np.ndarray:
    a = np.asarray(img.convert("L").resize((16, 16)), dtype=np.float32)
    return (a > a.mean()).flatten()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/hazards")
    a = ap.parse_args()
    out = Path(a.out)
    manifest = list(csv.DictReader(io.StringIO(fetch(REPO + "images_manifest.csv").decode())))
    # train photos sit in numbered sub-folders; train/metadata.csv has the real paths
    train_paths = {r["file_name"].split("/")[-1]: r for r in csv.DictReader(io.StringIO(fetch(REPO + "train/metadata.csv").decode()))}

    by = defaultdict(list)
    for r in manifest:
        cls = {int(c) for c in r["classes_present"].split(",") if c}
        if cls & KEEP.keys():
            by[r["split"]].append(r)
    rng = random.Random(0)
    jobs = []
    for split, rows in by.items():
        rows.sort(key=lambda r: r["image_filename"])
        rng.shuffle(rows)
        for r in rows[: N[split]]:
            fn = r["image_filename"]
            if split == "train":
                tp = train_paths[fn]
                img_url, lab_url = REPO + "train/" + tp["file_name"], REPO + "train/" + tp["label_file"]
            else:
                img_url, lab_url = REPO + f"{split}/images/{fn}", REPO + f"{split}/labels/{r['label_filename']}"
            jobs.append((MINE[split], fn, img_url, lab_url))

    counts = Counter()

    def one(job):
        sp, fn, iu, lu = job
        (out / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
        ip = out / "images" / sp / fn
        if not ip.exists():
            ip.write_bytes(fetch(iu))
        lines = []
        for line in fetch(lu).decode().splitlines():
            p = line.split()
            # some ROD labels carry a polygon after the box; I keep class + the 4 box numbers only
            if len(p) >= 5 and int(p[0]) in KEEP:
                lines.append(" ".join([str(KEEP[int(p[0])])] + p[1:5]))
        (out / "labels" / sp / (Path(fn).stem + ".txt")).write_text("\n".join(lines) + "\n")
        return sp, [NAMES[int(ln.split()[0])] for ln in lines]

    with ThreadPoolExecutor(6) as ex:
        for sp, labs in ex.map(one, jobs):
            for lab in labs:
                counts[(sp, lab)] += 1

    # near-duplicate check
    hashes = {sp: {p.name: ahash(Image.open(p)) for p in sorted((out / "images" / sp).glob("*.jpg"))} for sp in MINE.values()}
    tr = np.stack(list(hashes["train"].values()))
    dups = {}
    for sp in ("val", "test"):
        dups[sp] = sorted(n for n, h in hashes[sp].items() if (tr != h).sum(1).min() <= 10)
    (out / "near_duplicates.json").write_text(json.dumps(dups, indent=1))
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                   f"names: {dict(enumerate(NAMES))}\n")
    for sp in MINE.values():
        print(sp, {n: counts[(sp, n)] for n in NAMES})
    print({k: len(v) for k, v in dups.items()}, "near-duplicates of a training photo")


if __name__ == "__main__":
    main()
