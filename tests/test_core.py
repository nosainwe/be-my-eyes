# Copyright (c) 2026 Nosa Peter Inwe. AI and Innovation Workshop, UPEC.
# Licensed under the GNU Affero General Public License v3.0. See LICENSE.

"""My fast unit tests. They need no model downloads."""
import numpy as np

from app import grounding
from app.describe import template_description
from app.detector import Detection
from app.fusion import fuse, object_depth, scene_payload
from eval import metrics as M


def test_object_depth_ignores_background():
    near = np.zeros((100, 100), np.float32)
    near[30:70, 30:70] = 1.0  # object in the middle, background around
    assert object_depth(near, (10, 10, 90, 90), 0.5) == 1.0  # the whole-box mean would give about 0.25


def test_fuse_positions_order_and_hazard():
    near = np.zeros((100, 200), np.float32)
    near[:, 80:120] = 0.9   # something close, straight ahead
    near[:, 0:30] = 0.1     # far on the left
    dets = [Detection("person", 0.9, (85, 20, 115, 95), 0), Detection("car", 0.8, (2, 20, 28, 60), 2)]
    objs = fuse(dets, near)
    assert [o.label for o in objs] == ["person", "car"]  # near to far
    p, c = objs
    assert p.clock == "12 o'clock" and p.hazard and p.distance_band == "very close"
    assert c.clock == "10 o'clock" and not c.hazard and c.distance_band == "far"


def test_grounding_catches_hallucination_and_metres():
    g = grounding.check("Caution: a person is close at 12 o'clock. A dog sits 2 metres away.", {"person"})
    assert g["hallucinated"] == ["dog"] and g["invented_distance"]
    assert "clock" not in g["mentioned"]  # "12 o'clock" is a direction, not a clock


def test_template_is_grounded():
    near = np.full((100, 100), 0.5, np.float32)
    objs = fuse([Detection("chair", 0.8, (10, 10, 40, 90), 56), Detection("chair", 0.7, (60, 10, 90, 90), 56)], near)
    text = template_description(scene_payload(objs, (100, 100)))
    assert "two chairs" in text.lower()
    assert not grounding.check(text, {"chair"})["hallucinated"]


def test_metrics():
    assert M.iou((0, 0, 2, 2), (1, 1, 3, 3)) == 1 / 7
    m = M.match([("cat", 0.9, (0, 0, 10, 10)), ("cat", 0.8, (0, 0, 10, 10))], [("cat", (0, 0, 10, 10))])
    assert sorted(g is not None for _, g, _ in m) == [False, True]  # duplicate box = false positive
    assert M.average_precision([(0.9, True), (0.8, False)], 1) > 0.99
    assert M.pairwise_order_agreement([3, 2, 1], [3, 2, 1]) == 1.0


def test_groq_fallback_chain(monkeypatch):
    """When the first model is rate-limited, I expect the next model in my chain to answer."""
    import httpx
    from app import describe as D

    calls = []

    def fake_post(base, key, model, messages, max_tokens):
        calls.append(model)
        req = httpx.Request("POST", base)
        if len(calls) == 1:
            return httpx.Response(429, request=req, json={"error": "rate limit"})
        return httpx.Response(200, request=req, json={"choices": [{"message": {"content": "<think>x</think>A chair at 12 o'clock."}}]})

    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(D, "_post", fake_post)
    text, meta = D.chat([{"role": "user", "content": "hi"}], "groq")
    assert text == "A chair at 12 o'clock."
    assert len(calls) == 2 and meta["model"] == calls[1] and meta["skipped_models"]


def test_groq_retired_model_and_reasoning_room(monkeypatch):
    """Groq shut down my first models. A retired one must hand over to the next, and thinking needs extra tokens."""
    import httpx
    from app import describe as D

    sent = []

    def fake(url, headers, json, timeout):
        sent.append(json)
        req = httpx.Request("POST", url)
        if len(sent) == 1:
            return httpx.Response(400, request=req, json={"error": {"code": "model_decommissioned"}})
        return httpx.Response(200, request=req, json={"choices": [{"message": {"content": "A chair."}}]})

    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(D.httpx, "post", fake)
    text, _ = D.chat([{"role": "user", "content": "hi"}], "groq", max_tokens=100)
    assert text == "A chair." and len(sent) == 2
    assert sent[0]["reasoning_effort"] == "low" and sent[0]["max_tokens"] == 1300


def test_caution_follows_my_hazard_rule(monkeypatch):
    """A hot dog is not an obstacle. The guardrail must send a false warning back, and a missing one too."""
    from app import describe as D

    def scene(label, flagged):
        o = {"label": label, "direction": "12 o'clock", "distance": "close"}
        return {"objects_near_to_far": [o | {"possible_obstacle": True} if flagged else o]}

    assert D.check_caution("Caution: a hot dog is close.", scene("hot dog", False))["false_caution"]
    assert D.check_caution("A chair is close.", scene("chair", True))["missed_caution"]
    assert not any(D.check_caution("Caution: a chair is close.", scene("chair", True)).values())
    assert "chair (close, 12 o'clock)" in D._obstacle_rule(scene("chair", True))

    drafts = ["Caution: a hot dog is close.", "A hot dog is close."]
    asked = []
    monkeypatch.setattr(D, "chat", lambda msgs, provider: (asked.append(msgs[-1]["content"]) or drafts[len(asked) - 1],
                                                           {"latency_s": 0.1}))
    out = D.describe(scene("hot dog", False), "groq")
    assert out["repaired"] and out["text"] == "A hot dog is close." and "nothing is flagged" in asked[1]


def test_hazard_vocabulary_and_only():
    """Stairs from my hazard detector are checked like COCO objects, but a COCO ground-truth check ignores them."""
    from app import grounding as G

    g = G.check("Caution: stairs at 12 o'clock, close. A chair at 2 o'clock.", {"chair"})
    assert g["hallucinated"] == ["stairs"]
    g = G.check("Caution: stairs at 12 o'clock, close. A chair at 2 o'clock.", {"chair"}, only={"chair", "person"})
    assert g["hallucinated"] == []


def test_detector_comparison_agrees_with_my_plain_metrics():
    from eval import compare_detectors as C
    rng = np.random.default_rng(0)
    gt, preds = {}, {}
    for i in range(20):
        xy = rng.uniform(0, 80, (6, 2))
        gts = [("cat" if k % 2 else "dog", (x, y, x + 20, y + 20)) for k, (x, y) in enumerate(xy)]
        gt[i] = {"gts": gts, "crowd": [False] * 6, "big": [True] * 6}
        preds[i] = [(lab, float(rng.uniform(.02, 1)), tuple(np.array(b) + rng.normal(0, 3))) for lab, b in gts]
    ids = list(gt)
    m = C.match_all(preds, gt, ids)
    scores, tp, kept = {"cat": [], "dog": []}, 0, 0
    for i in ids:
        for pi, g, _ in M.match(preds[i], gt[i]["gts"]):
            scores[preds[i][pi][0]].append((preds[i][pi][1], g is not None))
        keep = [p for p in preds[i] if p[1] >= 0.4]
        tp += sum(g is not None for _, g, _ in M.match(keep, gt[i]["gts"]))
        kept += len(keep)
    assert abs(C.ap50(m, C.class_counts(gt, ids)) - np.mean([M.average_precision(s, 60) for s in scores.values()])) < 1e-9
    assert abs(C.prf(C.counts(m, 0.4))["precision"] - tp / kept) < 1e-9
