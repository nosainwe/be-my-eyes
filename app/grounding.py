# Copyright (c) 2026 Nosa Peter Inwe. AI and Innovation Workshop, UPEC (Prof. Masoud Navidi).
# Licensed under the GNU Affero General Public License v3.0. See LICENSE.

"""My guardrail: I check every generated description against what the detector actually saw.

I use it live (to flag and repair hallucinations) and offline (the CHAIR metric in eval/).
CHAIR comes from Rohrbach et al., "Object Hallucination in Image Captioning", EMNLP 2018.
"""
from __future__ import annotations

import re

# COCO class -> words I count as a mention of that class, in English and French.
SYNONYMS: dict[str, list[str]] = {
    "person": ["person", "people", "man", "men", "woman", "women", "boy", "girl", "child", "children", "kid", "kids",
               "player", "players", "someone", "persons", "guy", "lady", "pedestrian", "pedestrians", "skier", "surfer",
               "personne", "personnes", "homme", "hommes", "femme", "femmes", "enfant", "enfants", "garçon", "fille", "joueur"],
    "bicycle": ["bicycle", "bicycles", "bike", "bikes", "vélo", "vélos", "bicyclette"],
    "car": ["car", "cars", "vehicle", "vehicles", "taxi", "voiture", "voitures", "véhicule"],
    "motorcycle": ["motorcycle", "motorcycles", "motorbike", "scooter", "moto", "motos"],
    "airplane": ["airplane", "airplanes", "plane", "planes", "aircraft", "jet", "avion", "avions"],
    "bus": ["bus", "buses", "autobus"],
    "train": ["train", "trains"],
    "truck": ["truck", "trucks", "lorry", "van", "camion", "camions"],
    "boat": ["boat", "boats", "ship", "bateau", "bateaux"],
    "traffic light": ["traffic light", "traffic lights", "feu de circulation", "feu tricolore", "feux"],
    "fire hydrant": ["fire hydrant", "hydrant", "bouche d'incendie"],
    "stop sign": ["stop sign", "panneau stop"],
    "parking meter": ["parking meter", "parcmètre", "horodateur"],
    "bench": ["bench", "benches", "banc", "bancs"],
    "bird": ["bird", "birds", "oiseau", "oiseaux"],
    "cat": ["cat", "cats", "kitten", "chat", "chats"],
    "dog": ["dog", "dogs", "puppy", "chien", "chiens"],
    "horse": ["horse", "horses", "cheval", "chevaux"],
    "sheep": ["sheep", "lamb", "mouton", "moutons"],
    "cow": ["cow", "cows", "cattle", "vache", "vaches"],
    "elephant": ["elephant", "elephants", "éléphant", "éléphants"],
    "bear": ["bear", "bears", "ours"],
    "zebra": ["zebra", "zebras", "zèbre", "zèbres"],
    "giraffe": ["giraffe", "giraffes", "girafe", "girafes"],
    "backpack": ["backpack", "backpacks", "rucksack", "sac à dos"],
    "umbrella": ["umbrella", "umbrellas", "parapluie", "parasol"],
    "handbag": ["handbag", "handbags", "purse", "bag", "sac à main"],
    "tie": ["tie", "necktie", "cravate"],
    "suitcase": ["suitcase", "suitcases", "luggage", "valise", "valises"],
    "frisbee": ["frisbee"],
    "skis": ["skis", "ski"],
    "snowboard": ["snowboard"],
    "sports ball": ["ball", "balls", "football", "soccer ball", "tennis ball", "balle", "ballon"],
    "kite": ["kite", "kites", "cerf-volant"],
    "baseball bat": ["baseball bat", "bat", "batte"],
    "baseball glove": ["baseball glove", "glove", "mitt", "gant"],
    "skateboard": ["skateboard", "skate"],
    "surfboard": ["surfboard", "surfboards", "planche de surf"],
    "tennis racket": ["tennis racket", "racket", "racquet", "raquette"],
    "bottle": ["bottle", "bottles", "bouteille", "bouteilles"],
    "wine glass": ["wine glass", "wine glasses", "verre à vin", "verre"],
    "cup": ["cup", "cups", "mug", "mugs", "tasse", "tasses"],
    "fork": ["fork", "forks", "fourchette"],
    "knife": ["knife", "knives", "couteau", "couteaux"],
    "spoon": ["spoon", "spoons", "cuillère"],
    "bowl": ["bowl", "bowls", "bol", "bols"],
    "banana": ["banana", "bananas", "banane", "bananes"],
    "apple": ["apple", "apples", "pomme", "pommes"],
    "sandwich": ["sandwich", "sandwiches"],
    "orange": ["orange", "oranges"],
    "broccoli": ["broccoli", "brocoli"],
    "carrot": ["carrot", "carrots", "carotte", "carottes"],
    "hot dog": ["hot dog", "hot dogs", "hotdog"],
    "pizza": ["pizza", "pizzas"],
    "donut": ["donut", "donuts", "doughnut", "beignet"],
    "cake": ["cake", "cakes", "gâteau", "gâteaux"],
    "chair": ["chair", "chairs", "stool", "chaise", "chaises", "tabouret"],
    "couch": ["couch", "couches", "sofa", "sofas", "canapé", "canapés"],
    "potted plant": ["potted plant", "plant", "plants", "houseplant", "plante", "plantes"],
    "bed": ["bed", "beds", "lit", "lits"],
    "dining table": ["table", "tables", "dining table", "desk"],
    "toilet": ["toilet", "toilets", "toilettes", "wc"],
    "tv": ["tv", "television", "screen", "monitor", "télévision", "télé", "écran"],
    "laptop": ["laptop", "laptops", "notebook computer", "ordinateur portable"],
    "mouse": ["mouse", "souris"],
    "remote": ["remote", "remote control", "télécommande"],
    "keyboard": ["keyboard", "clavier"],
    "cell phone": ["phone", "phones", "cell phone", "smartphone", "mobile phone", "téléphone", "portable"],
    "microwave": ["microwave", "micro-ondes"],
    "oven": ["oven", "stove", "four", "cuisinière"],
    "toaster": ["toaster", "grille-pain"],
    "sink": ["sink", "sinks", "évier", "lavabo"],
    "refrigerator": ["refrigerator", "fridge", "réfrigérateur", "frigo"],
    "book": ["book", "books", "livre", "livres"],
    "clock": ["clock", "clocks", "horloge", "pendule"],
    "vase": ["vase", "vases"],
    "scissors": ["scissors", "ciseaux"],
    "teddy bear": ["teddy bear", "teddy", "stuffed animal", "nounours", "ours en peluche"],
    "hair drier": ["hair drier", "hair dryer", "hairdryer", "sèche-cheveux"],
    "toothbrush": ["toothbrush", "brosse à dents"],
}

# The six mobility hazards my second detector knows (models/hazards.pt, fine-tuned on the ROD sidewalk dataset).
# I add them so the guardrail can check claims about stairs or poles too, instead of letting them through unseen.
HAZARD_SYNONYMS: dict[str, list[str]] = {
    "stairs": ["stairs", "staircase", "stairway", "steps", "step", "escalier", "escaliers", "marches"],
    "pole": ["pole", "poles", "lamp post", "lamppost", "post", "poteau", "poteaux", "lampadaire"],
    "manhole": ["manhole", "manholes", "manhole cover", "drain cover", "bouche d'égout", "plaque d'égout"],
    "guard rail": ["guard rail", "guardrail", "railing", "railings", "barrier", "garde-corps", "glissière", "barrière"],
    "crosswalk": ["crosswalk", "pedestrian crossing", "zebra crossing", "passage piéton", "passage pour piétons"],
    "traffic cone": ["traffic cone", "traffic cones", "cone", "cones", "cône", "cônes", "plot"],
}
SYNONYMS.update(HAZARD_SYNONYMS)

# Words I skip because they often mean something else in normal speech ("an orange light", "a bat of the eye")
_SKIP_WORDS = {"orange", "bat", "mouse", "tie", "remote", "glove", "bag", "screen", "four", "lit", "verre", "feux", "portable"}

_WORD2CLASS = {}
for _cls, _words in SYNONYMS.items():
    for _w in _words + [_cls]:
        _WORD2CLASS[_w.lower()] = _cls
        if not _w.endswith("s"):  # plurals: my first eval run counted "teddy bears" as a hallucinated "bear"
            _WORD2CLASS.setdefault(_w.lower() + "s", _cls)
# Longest phrases first, so "traffic light" wins over "light"
_PATTERN = re.compile(
    r"(?<![\w-])(" + "|".join(sorted(map(re.escape, _WORD2CLASS), key=len, reverse=True)) + r")(?![\w-])",
    re.IGNORECASE,
)
# "12 o'clock" contains the word "clock", so I strip directions before matching
_OCLOCK = re.compile(r"\b(\d{1,2})\s*(o['’]\s*clock|heures?|h)\b", re.IGNORECASE)
_METRES = re.compile(r"\b\d+(?:[.,]\d+)?\s*(m|metres?|meters?|mètres?|cm|feet|ft|foot|steps?|pas)\b", re.IGNORECASE)


def mentioned_classes(text: str, strict: bool = False) -> set[str]:
    t = _OCLOCK.sub(" ", text)
    found = set()
    for m in _PATTERN.finditer(t):
        w = m.group(1).lower()
        if not strict and w in _SKIP_WORDS:
            continue
        found.add(_WORD2CLASS[w])
    return found


def check(text: str, detected_labels: set[str], metric_allowed: bool = False, ocr_lines: list[str] | None = None,
          only: set[str] | None = None) -> dict:
    """I compare the classes a description mentions with the classes the detector found.

    Words that come from OCR text read aloud ("the sign says Toilets") aren't object claims, so I drop them.
    `only` limits the check to a vocabulary: against COCO ground truth I can only judge COCO classes, because
    COCO never labels stairs or poles, so a true "stairs" would wrongly count as invented."""
    mentioned = mentioned_classes(text)
    if only is not None:
        mentioned &= only
    from_text = mentioned_classes(" ".join(ocr_lines or []))
    hallucinated = sorted(mentioned - detected_labels - from_text)
    covered = sorted(mentioned & detected_labels)
    return {
        "mentioned": sorted(mentioned),
        "hallucinated": hallucinated,
        "missed": sorted(detected_labels - mentioned),
        "coverage": len(covered) / len(detected_labels) if detected_labels else 1.0,
        "chair_i": len(hallucinated) / len(mentioned) if mentioned else 0.0,
        "chair_s": 1.0 if hallucinated else 0.0,
        "invented_distance": bool(_METRES.search(text)) and not metric_allowed,
    }
