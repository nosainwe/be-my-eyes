#!/usr/bin/env bash
# My hazard fine-tune: YOLO11n (COCO-pretrained) adapted to 6 mobility hazards. One experiment, on a CPU.
#   python -m eval.prepare_hazards --out data/hazards
#   bash eval/train_hazards.sh
#   python -m eval.hazard_report
#
# Why these settings (more in docs/QA_PREP.md, section 3):
#   epochs=40 patience=10  my CPU budget (3-5 min an epoch); early stopping ends sooner if validation mAP stalls
#   imgsz=512              35 % faster than 640 on a CPU; the hazards are mostly large in the frame
#   batch=16               fits in 16 GB of RAM; 94 steps per epoch on 1,500 photos
#   AdamW lr0=0.001 cos    small, decaying learning rate: I'm adjusting pretrained weights, not learning from zero
#   seed=0 deterministic   so the run can be repeated
set -e
yolo detect train model=yolo11n.pt data=data/hazards/data.yaml epochs=40 patience=10 imgsz=512 batch=16 workers=3 \
  device=cpu optimizer=AdamW lr0=0.001 cos_lr=True seed=0 deterministic=True project=runs name=hazard_main exist_ok=True

# The overfitting demonstration: same model, only 100 training photos, every augmentation off, 60 epochs, no early
# stopping. Training loss keeps falling; validation loss stops following it. That gap is overfitting.
mkdir -p data/hazards/images/train_tiny data/hazards/labels/train_tiny
for f in $(ls data/hazards/images/train | head -100); do
  cp data/hazards/images/train/$f data/hazards/images/train_tiny/
  cp data/hazards/labels/train/${f%.jpg}.txt data/hazards/labels/train_tiny/
done
sed 's|train: images/train$|train: images/train_tiny|' data/hazards/data.yaml > data/hazards/data_tiny.yaml
yolo detect train model=yolo11n.pt data=data/hazards/data_tiny.yaml epochs=60 patience=0 imgsz=512 batch=16 workers=3 \
  device=cpu optimizer=AdamW lr0=0.002 seed=0 mosaic=0 fliplr=0 hsv_h=0 hsv_s=0 hsv_v=0 translate=0 scale=0 erasing=0 \
  auto_augment=None project=runs name=overfit_tiny exist_ok=True
