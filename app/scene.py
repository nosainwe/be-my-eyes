# Copyright (c) 2026 Nosa Peter Inwe. AI and Innovation Workshop, UPEC (Prof. Masoud Navidi).
# Licensed under the GNU Affero General Public License v3.0. See LICENSE.

"""Scene type with CLIP, zero-shot: "this looks like a kitchen".

YOLO tells me WHAT objects are there, but a blind user often wants to know WHERE they are first. CLIP
(Radford et al., 2021) was trained on 400 million image-caption pairs to put an image and its caption close
together in one embedding space. That's the same model I used for image search in session 2. Here I turn it
into a classifier without any training: I embed "a photo of a kitchen", "a photo of a street" and so on, embed
the photo, and pick the caption with the highest cosine similarity (softmax over the scores).

I only pass the setting to the LLM when CLIP is fairly sure (probability >= SCENE_MIN_PROB). Below that I say
nothing, because a wrong "you're in a bathroom" is worse than no setting at all.
"""
from __future__ import annotations

import numpy as np

from .config import SETTINGS

SCENES = {
    "kitchen": "kitchen", "living room": "living room", "bedroom": "bedroom", "bathroom": "bathroom",
    "office": "office", "classroom": "classroom", "restaurant or café": "restaurant", "shop": "shop",
    "city street": "street", "pavement next to a road": "pavement", "car park": "car park",
    "park or garden": "park", "field or countryside": "countryside", "beach": "beach",
    "train or bus station": "station", "staircase": "staircase", "corridor": "corridor",
    "sports field": "sports field", "airport": "airport", "inside a vehicle": "inside a vehicle",
}
# Labels in French for when the user listens in French
SCENES_FR = {
    "kitchen": "cuisine", "living room": "salon", "bedroom": "chambre", "bathroom": "salle de bain", "office": "bureau",
    "classroom": "salle de classe", "restaurant": "restaurant", "shop": "magasin", "street": "rue", "pavement": "trottoir",
    "car park": "parking", "park": "parc", "countryside": "campagne", "beach": "plage", "station": "gare",
    "staircase": "escalier", "corridor": "couloir", "sports field": "terrain de sport", "airport": "aéroport",
    "inside a vehicle": "intérieur d'un véhicule",
}


class SceneClassifier:
    def __init__(self, model_id: str | None = None):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.model_id = model_id or SETTINGS.scene_model
        self.processor = CLIPProcessor.from_pretrained(self.model_id)
        self.model = CLIPModel.from_pretrained(self.model_id).eval()
        prompts = [f"a photo of a {k}" for k in SCENES]
        with torch.inference_mode():
            t = self.processor(text=prompts, return_tensors="pt", padding=True)
            e = self.model.get_text_features(**t)
            e = getattr(e, "pooler_output", e)  # newer transformers wrap the features in an output object
        # I embed the captions once at start-up; per photo I only embed the image.
        self.text_emb = e / e.norm(dim=-1, keepdim=True)
        self.names = list(SCENES.values())

    def __call__(self, image_rgb: np.ndarray, top_k: int = 3) -> list[tuple[str, float]]:
        torch = self.torch
        from PIL import Image

        with torch.inference_mode():
            px = self.processor(images=Image.fromarray(image_rgb), return_tensors="pt")
            v = self.model.get_image_features(**px)
            v = getattr(v, "pooler_output", v)
            v = v / v.norm(dim=-1, keepdim=True)
            # cosine similarity times CLIP's learned temperature (about 100), then softmax = probabilities
            probs = (self.model.logit_scale.exp() * v @ self.text_emb.T).softmax(-1)[0].numpy()
        order = np.argsort(-probs)[:top_k]
        return [(self.names[i], float(probs[i])) for i in order]
