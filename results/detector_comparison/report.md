# YOLO11s against YOLO26s

4,600 COCO val2017 photos with 32,640 boxes. None of them is in my development, tuning or first test set. Brackets hold 95 % intervals, from a bootstrap over whole photos.

## Settings, chosen on my 200 tuning photos

Rule for every model: precision >= 0.8, then the highest recall.

| | YOLO11s | YOLO26s | YOLO26s, NMS-free head |
|---|---|---|---|
| confidence | 0.4 | 0.4 | 0.4 |
| NMS IoU | 0.5 | 0.7 | not used |
| tuning precision | 0.811 | 0.826 | 0.823 |
| tuning recall | 0.465 | 0.485 | 0.455 |

## Scores on the large test

| | YOLO11s | YOLO26s | YOLO26s, NMS-free head |
|---|---|---|---|
| precision | 0.831 (0.824 to 0.838) | 0.828 (0.821 to 0.834) | 0.842 (0.836 to 0.848) |
| recall | 0.513 (0.503 to 0.523) | 0.528 (0.518 to 0.537) | 0.499 (0.489 to 0.508) |
| F1 | 0.634 (0.626 to 0.643) | 0.644 (0.636 to 0.652) | 0.626 (0.618 to 0.634) |
| recall, objects >= 1 % of the photo | 0.744 (0.735 to 0.754) | 0.757 (0.748 to 0.766) | 0.727 (0.717 to 0.737) |
| best recall at precision 0.8 | 0.539 (0.527 to 0.553) | 0.552 (0.538 to 0.563) | 0.534 (0.522 to 0.547) |
| mAP@0.5, my code | 0.613 (0.606 to 0.627) | 0.625 (0.617 to 0.638) | 0.621 (0.612 to 0.633) |
| mAP50-95, COCO evaluator | 0.452 | 0.475 | 0.474 |
| mAP50-95, small / medium / large objects | 0.269 / 0.496 / 0.623 | 0.288 / 0.519 / 0.646 | 0.293 / 0.518 / 0.644 |
| precision / recall with COCO's crowd regions ignored | 0.850 / 0.519 | 0.845 / 0.534 | 0.860 / 0.505 |
| median seconds per photo | 0.060 | 0.059 | 0.060 |

Speed: 100 photos, 4 CPU threads, the models taking turns.

## Difference to YOLO11s on the same photos

| | YOLO11s | YOLO26s | YOLO26s, NMS-free head |
|---|---|---|---|
| precision | 0 | -0.003 (-0.009 to +0.002) | +0.011 (+0.005 to +0.017) |
| recall | 0 | +0.015 (+0.011 to +0.019) | -0.014 (-0.018 to -0.010) |
| F1 | 0 | +0.010 (+0.006 to +0.014) | -0.008 (-0.012 to -0.004) |
| best recall at precision 0.8 | 0 | +0.012 (+0.005 to +0.019) | -0.005 (-0.011 to +0.003) |
| mAP@0.5 | 0 | +0.011 (+0.006 to +0.018) | +0.007 (-0.001 to +0.013) |

An interval that contains 0 means I can't tell the two apart on that metric.

## Check against the published figures

With Ultralytics' default NMS IoU of 0.7 I get mAP50-95 0.457 for YOLO11s and 0.475 for YOLO26s. They publish 0.470 and 0.486 on all 5,000 photos.

![](precision_recall.png)

## Per class, at the chosen settings (classes with 100 boxes or more)

| class | boxes | YOLO11s P | YOLO11s R | YOLO26s P | YOLO26s R |
|---|---|---|---|---|---|
| person | 9805 | 0.90 | 0.63 | 0.89 | 0.65 |
| car | 1818 | 0.82 | 0.51 | 0.82 | 0.55 |
| chair | 1574 | 0.75 | 0.36 | 0.77 | 0.40 |
| book | 979 | 0.61 | 0.08 | 0.67 | 0.10 |
| bottle | 834 | 0.75 | 0.39 | 0.75 | 0.43 |
| cup | 736 | 0.73 | 0.47 | 0.71 | 0.48 |
| dining table | 592 | 0.69 | 0.38 | 0.64 | 0.43 |
| traffic light | 583 | 0.81 | 0.36 | 0.80 | 0.37 |
| bowl | 521 | 0.75 | 0.48 | 0.74 | 0.52 |
| handbag | 445 | 0.69 | 0.18 | 0.65 | 0.17 |
| boat | 420 | 0.82 | 0.33 | 0.80 | 0.34 |
| bird | 415 | 0.80 | 0.39 | 0.82 | 0.40 |
| truck | 393 | 0.68 | 0.41 | 0.71 | 0.41 |
| cow | 364 | 0.86 | 0.67 | 0.88 | 0.65 |
| umbrella | 361 | 0.85 | 0.52 | 0.81 | 0.51 |
| motorcycle | 349 | 0.90 | 0.55 | 0.89 | 0.58 |
| sheep | 339 | 0.83 | 0.68 | 0.82 | 0.68 |
| bench | 337 | 0.68 | 0.32 | 0.75 | 0.37 |
| banana | 335 | 0.70 | 0.27 | 0.68 | 0.24 |
| donut | 320 | 0.72 | 0.46 | 0.74 | 0.47 |
| carrot | 312 | 0.60 | 0.24 | 0.54 | 0.20 |
| potted plant | 311 | 0.64 | 0.33 | 0.63 | 0.35 |
| wine glass | 302 | 0.84 | 0.41 | 0.78 | 0.44 |
| backpack | 296 | 0.62 | 0.18 | 0.75 | 0.21 |
| kite | 294 | 0.74 | 0.51 | 0.75 | 0.49 |
| bicycle | 281 | 0.87 | 0.42 | 0.89 | 0.40 |
| bus | 275 | 0.92 | 0.75 | 0.88 | 0.76 |
| suitcase | 275 | 0.80 | 0.48 | 0.78 | 0.48 |
| knife | 270 | 0.68 | 0.18 | 0.69 | 0.19 |
| cake | 270 | 0.76 | 0.50 | 0.78 | 0.45 |
| broccoli | 269 | 0.65 | 0.26 | 0.65 | 0.27 |
| zebra | 268 | 0.95 | 0.80 | 0.94 | 0.81 |
| vase | 258 | 0.74 | 0.48 | 0.73 | 0.47 |
| horse | 253 | 0.89 | 0.73 | 0.91 | 0.75 |
| sports ball | 252 | 0.85 | 0.56 | 0.81 | 0.54 |
| remote | 249 | 0.75 | 0.33 | 0.76 | 0.36 |
| clock | 248 | 0.87 | 0.65 | 0.85 | 0.65 |
| pizza | 247 | 0.85 | 0.66 | 0.85 | 0.66 |
| surfboard | 245 | 0.91 | 0.51 | 0.85 | 0.54 |
| orange | 243 | 0.51 | 0.28 | 0.50 | 0.24 |
| tv | 238 | 0.86 | 0.69 | 0.82 | 0.74 |
| couch | 237 | 0.77 | 0.55 | 0.76 | 0.57 |
| skis | 236 | 0.80 | 0.35 | 0.79 | 0.36 |
| elephant | 233 | 0.82 | 0.85 | 0.85 | 0.84 |
| tie | 229 | 0.88 | 0.38 | 0.85 | 0.40 |
| giraffe | 226 | 0.94 | 0.85 | 0.92 | 0.87 |
| cell phone | 224 | 0.79 | 0.42 | 0.77 | 0.47 |
| apple | 214 | 0.63 | 0.24 | 0.65 | 0.21 |
| spoon | 210 | 0.62 | 0.22 | 0.64 | 0.22 |
| sink | 201 | 0.76 | 0.51 | 0.78 | 0.54 |
| dog | 197 | 0.89 | 0.78 | 0.86 | 0.80 |
| tennis racket | 195 | 0.93 | 0.71 | 0.91 | 0.71 |
| laptop | 195 | 0.80 | 0.69 | 0.86 | 0.72 |
| train | 185 | 0.95 | 0.84 | 0.96 | 0.82 |
| fork | 182 | 0.79 | 0.42 | 0.81 | 0.40 |
| cat | 181 | 0.89 | 0.83 | 0.90 | 0.83 |
| toilet | 174 | 0.83 | 0.78 | 0.82 | 0.75 |
| skateboard | 165 | 0.85 | 0.74 | 0.88 | 0.74 |
| bed | 154 | 0.82 | 0.56 | 0.76 | 0.64 |
| teddy bear | 149 | 0.78 | 0.54 | 0.77 | 0.58 |
| sandwich | 145 | 0.66 | 0.49 | 0.67 | 0.48 |
| airplane | 142 | 0.92 | 0.80 | 0.91 | 0.82 |
| baseball glove | 136 | 0.88 | 0.56 | 0.87 | 0.62 |
| baseball bat | 131 | 0.86 | 0.52 | 0.85 | 0.56 |
| hot dog | 114 | 0.79 | 0.39 | 0.88 | 0.37 |
| frisbee | 109 | 0.89 | 0.78 | 0.88 | 0.77 |
| oven | 108 | 0.76 | 0.53 | 0.76 | 0.52 |
| keyboard | 108 | 0.78 | 0.57 | 0.77 | 0.53 |
| refrigerator | 101 | 0.88 | 0.71 | 0.88 | 0.73 |
