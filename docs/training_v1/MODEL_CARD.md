# YOLO26n Proctor Detector v1

## Trained on
- Dataset 1: 'exam cheating' (1k mobilephone) - workspace object-detection-0quxi
- Dataset 2: 'exam-cheating-v2' - workspace basit-mirza

## Classes (3)
0: phone
1: person
2: book

## Training config
- Epochs: 50 (patience 25)
- Image size: 640
- Batch: 16
- Optimizer: cosine LR schedule
- Dropout: 0.15
- Augmentation: HSV jitter, mosaic, mixup 0.1, close_mosaic last 10 epochs
- Book class targeted augmentation: crop-paste synthetic (193 -> 751 boxes)

## Final validation metrics (mAP50)
- all:    0.869
- phone:  0.790
- person: 0.964
- book:   0.854

## Overall
- Precision: 0.796
- Recall: 0.845
- mAP50-95: 0.452

## Test set
Reserved but not evaluated in this training run.
Evaluate separately for held-out reporting.
