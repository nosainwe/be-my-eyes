# Copyright (c) 2026 Nosa Peter Inwe. AI and Innovation Workshop, UPEC (Prof. Masoud Navidi).
# Licensed under the GNU Affero General Public License v3.0. See LICENSE.

"""I build a varied, reproducible test set from COCO 2017 *validation* images and their box annotations.

Source: the Hugging Face mirror `detection-datasets/coco` (val split, original COCO images and boxes,
categories already in the 0-79 order YOLO uses). One 400 MB shard holds ~2,500 val images.

Selection (seed 0):
  * 3-15 objects with area >= 1% of the image (things a listener would care about)
  * at least 2 different categories
  * round-robin over the dominant category group (people, vehicles, animals, furniture, food, ...) for variety

Usage: python -m eval.download_coco --n 100 --out data/coco_val_subset            (my held-out TEST set)
       python -m eval.download_coco --n 200 --out data/coco_tune --exclude data/coco_val_subset/annotations.json
                                                                                      (my TUNING set, no overlap)

Why two sets: I pick my thresholds on the tuning set and report numbers only on the test set. If I picked the
threshold on the same photos I report, the number would be the best I happened to get, not what the system does
on photos it has never seen.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "0")

# The 80 COCO classes in YOLO order (index = category id in the mirror)
NAMES = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
         "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
         "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
         "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
         "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
         "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
         "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
         "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
         "scissors", "teddy bear", "hair drier", "toothbrush"]
GROUP = {**{i: "person" for i in [0]}, **{i: "vehicle" for i in range(1, 9)}, **{i: "outdoor" for i in range(9, 14)},
         **{i: "animal" for i in range(14, 24)}, **{i: "accessory" for i in range(24, 29)},
         **{i: "sports" for i in range(29, 39)}, **{i: "kitchen" for i in range(39, 46)},
         **{i: "food" for i in range(46, 56)}, **{i: "furniture" for i in range(56, 62)},
         **{i: "electronic" for i in range(62, 68)}, **{i: "appliance" for i in range(68, 73)},
         **{i: "indoor" for i in range(73, 80)}}
SHARD = "data/val-00000-of-00002-c4f2e391ee4aba11.parquet"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default="data/coco_val_subset")
    ap.add_argument("--exclude", default="", help="annotations.json file(s), comma-separated, whose images I must never reuse")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    path = hf_hub_download("detection-datasets/coco", SHARD, repo_type="dataset", local_dir="data/cache/hf")
    table = pq.read_table(path, columns=["image_id", "width", "height", "objects"]).to_pylist()

    banned = set()
    if a.exclude:
        for f in a.exclude.split(","):  # several sets can be excluded, comma-separated
            banned |= {r["image_id"] for r in json.loads(Path(f).read_text())}
    buckets = defaultdict(list)
    for row in table:
        if row["image_id"] in banned:
            continue
        o, wh = row["objects"], row["width"] * row["height"]
        big = [c for c, ar in zip(o["category"], o["area"]) if ar >= 0.01 * wh]
        if not 3 <= len(big) <= 15 or len(set(big)) < 2:
            continue
        # "person" swamps COCO, so I group by the most common non-person group when there is one
        groups = Counter(GROUP[c] for c in big)
        non_person = [g for g, _ in groups.most_common() if g != "person"]
        buckets[non_person[0] if non_person else "person"].append(row["image_id"])
    rng = random.Random(a.seed)
    for b in buckets.values():
        b.sort()
        rng.shuffle(b)
    chosen, keys = [], sorted(buckets)
    while len(chosen) < a.n and any(buckets.values()):
        for k in keys:
            if buckets[k] and len(chosen) < a.n:
                chosen.append(buckets[k].pop())
    chosen_set = set(chosen)

    records = []
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=64):
        for row in batch.to_pylist():
            if row["image_id"] not in chosen_set:
                continue
            fn = f"{row['image_id']:012d}.jpg"
            (out / "images" / fn).write_bytes(row["image"]["bytes"])
            o = row["objects"]
            records.append({"file": fn, "image_id": row["image_id"], "width": row["width"], "height": row["height"],
                            "objects": [{"label": NAMES[c], "box": [round(v, 2) for v in b], "area": ar}
                                        for c, b, ar in zip(o["category"], o["bbox"], o["area"])]})
    records.sort(key=lambda r: chosen.index(r["image_id"]))
    assert not banned & {r["image_id"] for r in records}, "overlap with the excluded set"
    (out / "annotations.json").write_text(json.dumps(records, indent=0))
    print(f"Saved {len(records)} COCO val2017 images to {out}.")


if __name__ == "__main__":
    main()
