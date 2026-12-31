# Copyright (c) 2026 Nosa Peter Inwe. AI and Innovation Workshop, UPEC (Prof. Masoud Navidi).
# Licensed under the GNU Affero General Public License v3.0. See LICENSE.

"""I check whether the gap between the grounded LLM and the free-form VLM is bigger than luck on 50 photos.

Both models describe the same photos, so I bootstrap the per-photo difference (10,000 resamples). A 95 % interval
that contains 0 means this run can't separate them. I also count "Caution" said about photos where my rules flagged
no obstacle, because CHAIR only looks at object names and never sees that mistake.

  python -m eval.llm_comparison results/coco50_groq results/coco50_local
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

from app import grounding
from eval.run_eval import COCO_VOCAB


def main(folder: str):
    rows = [json.loads(s) for s in (Path(folder) / "per_image.jsonl").read_text().splitlines()]
    rows = [r for r in rows if not r["error"] and r["vlm"] and r["vlm"].get("text")]
    scores = []
    for r in rows:
        gt = {label for label, _ in r["gt"]}
        scores.append([grounding.check(t, gt, only=COCO_VOCAB) for t in (r["description"], r["vlm"]["text"])])
    print(f"{folder}: {len(rows)} photos, grounded {rows[0]['llm']['model']}, VLM {rows[0]['vlm']['meta']['model']}")
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(rows), (10_000, len(rows)))
    for key in ("chair_i", "chair_s", "coverage"):
        g, v = (np.array([float(s[j][key]) for s in scores]) for j in (0, 1))
        lo, hi = np.percentile((v - g)[idx].mean(1), [2.5, 97.5])
        print(f"  {key:9s} grounded {g.mean():.3f}  VLM {v.mean():.3f}  difference 95 % CI {lo:+.3f} to {hi:+.3f}")
    flagged = [any(o[4] for o in r["objects"]) for r in rows]
    said = ["caution" in r["description"].lower() for r in rows]
    print(f"  Caution said: {sum(a and b for a, b in zip(said, flagged))} of {sum(flagged)} photos with a flagged obstacle, "
          f"{sum(a and not b for a, b in zip(said, flagged))} of {len(rows) - sum(flagged)} photos without one")
    clock = sum(bool(re.search("o.clock", r["description"])) for r in rows)
    print(f"  clock directions used in {clock} descriptions")


if __name__ == "__main__":
    for f in sys.argv[1:] or ["results/coco50_groq"]:
        main(f)
