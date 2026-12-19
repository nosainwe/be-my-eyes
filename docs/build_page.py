# Copyright (c) 2026 Nosa Peter Inwe. AI and Innovation Workshop, UPEC (Prof. Masoud Navidi).
# Licensed under the GNU Affero General Public License v3.0. See LICENSE.

"""I build the project page (docs/index.html) and fill the hazard numbers in README.md from my result files,
so the page and the README can never quote a number my results don't contain.

  python docs/build_page.py
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"


def hazard_values() -> dict:
    hz = json.loads((ROOT / "results/hazards/metrics.json").read_text())
    pc = hz["test"]["per_class"]
    order = sorted(pc, key=lambda c: pc[c]["ap50"], reverse=True)
    fmt = lambda cs: ", ".join(f"{c} {pc[c]['ap50']:.2f}" for c in cs)  # noqa: E731
    return {"HZ_CONF": f"{hz['chosen']['conf']:.2f}", "HZ_P": f"{hz['test']['precision']:.2f}",
            "HZ_R": f"{hz['test']['recall']:.2f}", "HZ_MAP50": f"{hz['ultralytics_test']['map50']:.2f}",
            "HZ_MAP5095": f"{hz['ultralytics_test']['map50_95']:.2f}", "HZ_BEST": fmt(order[:3]),
            "HZ_WORST": fmt(order[-2:]), "HZ_EPOCHS": str(hz["epochs_run"]), "HZ_BEST_EPOCH": str(hz["best_epoch"])}


def main():
    vals = hazard_values()
    ex = json.loads((DOCS / "assets/examples/examples.json").read_text())
    names = {23: "street", 20: "living room", 12: "desk", 7: "bench"}
    examples = [{"name": names.get(e["k"], str(e["k"])), "base": f"assets/examples/ex{e['k']}", "text": e["description"],
                 "objects": e["objects"]} for e in ex if e["k"] in names]
    examples.sort(key=lambda e: list(names.values()).index(e["name"]))
    if (DOCS / "assets/examples/hazard.json").exists():
        examples.insert(1, json.loads((DOCS / "assets/examples/hazard.json").read_text()))
    html = (DOCS / "page_template.html").read_text()
    html = html.replace("{{EXAMPLES_JSON}}", json.dumps(examples))
    for k, v in vals.items():
        html = html.replace("{{" + k + "}}", v)
    (DOCS / "index.html").write_text(html)
    # figures the page shows, copied from where my scripts write them
    for src in ["docs/slides/workflow_runtime.png", "docs/slides/workflow_evaluation.png",
                "results/split_protocol/f1_vs_conf.png", "results/split_protocol/pr_tune_vs_test.png",
                "results/hazards/losses.png", "results/hazards/overfit_demo.png", "results/hazards/samples.jpg"]:
        shutil.copy(ROOT / src, DOCS / "assets" / Path(src).name)
    readme = (ROOT / "README.md").read_text()
    for k, v in vals.items():
        readme = readme.replace("{{" + k + "}}", v)
    (ROOT / "README.md").write_text(readme)
    left = [s for s in ("{{",) if s in html or s in readme]
    print("page built" + (" (placeholders left!)" if left else ""))


if __name__ == "__main__":
    main()
