# Copyright (c) 2026 Nosa Peter Inwe. AI and Innovation Workshop, UPEC (Prof. Masoud Navidi).
# Licensed under the GNU Affero General Public License v3.0. See LICENSE.

"""I check whether the gap between the grounded LLM and the free-form VLM is bigger than luck on 50 photos.

Both models describe the same photos, so I bootstrap the per-photo difference (10,000 resamples). A 95 % interval
that contains 0 means this run can't separate them. I also count warnings about photos where my rules flagged no
obstacle, because CHAIR only looks at object names and never sees that mistake.

  python -m eval.llm_comparison results/coco50_groq results/coco50_local
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

from app import grounding
from app.describe import check_caution
from eval.run_eval import COCO_VOCAB


def main(folder: str):
    rows = [json.loads(s) for s in (Path(folder) / "per_image.jsonl").read_text().splitlines()]
    rows = [r for r in rows if not r["error"]]
    print(f"{folder}: {len(rows)} photos, grounded {rows[0]['llm']['model']}")
    pairs = [r for r in rows if r["vlm"] and r["vlm"].get("text")]
    if pairs:
        compare(pairs)
    # The warning check works on saved runs too, so I can score a run from before I wrote the check.
    warn = [check_caution(r["description"], {"objects_near_to_far": [
        {"label": o[0], "possible_obstacle": o[4]} for o in r["objects"]]}) for r in rows]
    flagged = sum(any(o[4] for o in r["objects"]) for r in rows)
    print(f"  obstacle named with a warning in {flagged - sum(w['missed_caution'] for w in warn)} of {flagged} flagged photos, "
          f"false warning in {sum(w['false_caution'] for w in warn)} of {len(rows) - flagged} photos without one")
    clock = sum(bool(re.search("o.clock", r["description"])) for r in rows)
    print(f"  clock directions used in {clock} descriptions, {sum(r['repaired'] for r in rows)} rewritten by the guardrail")


def compare(rows: list[dict]):
    scores = []
    for r in rows:
        gt = {label for label, _ in r["gt"]}
        scores.append([grounding.check(t, gt, only=COCO_VOCAB) for t in (r["description"], r["vlm"]["text"])])
    print(f"  against VLM {rows[0]['vlm']['meta']['model']}")
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(rows), (10_000, len(rows)))
    for key in ("chair_i", "chair_s", "coverage"):
        g, v = (np.array([float(s[j][key]) for s in scores]) for j in (0, 1))
        lo, hi = np.percentile((v - g)[idx].mean(1), [2.5, 97.5])
        print(f"  {key:9s} grounded {g.mean():.3f}  VLM {v.mean():.3f}  difference 95 % CI {lo:+.3f} to {hi:+.3f}")


if __name__ == "__main__":
    for f in sys.argv[1:] or ["results/coco50_groq"]:
        main(f)
