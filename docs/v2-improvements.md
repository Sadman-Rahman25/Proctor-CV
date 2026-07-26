# Proctor-CV v2 improvement roadmap

The v1 detection pipeline (fine-tuned proctor model + COCO fallback + YOLO-World open-vocab) achieves 0.905 mAP50 on the training-distribution test set but exhibits domain-shift limitations when tested on close-up webcam framing (see docs/known-limitations.md).

Three targeted data collection efforts would close these gaps:

## Priority 1: Custom close-up webcam dataset
- 500-1000 images captured from webcam distance (30-100cm)
- Varied lighting (bright, dim, backlit against windows)
- Varied framing (face-only through face+shoulders+hands+desk)
- Objects: phones, books, notes, calculators, tablets
- Multiple people to reduce dataset bias
- Expected impact: closes the primary domain-shift gap. Person/phone detection at webcam distance becomes reliable.

## Priority 2: Book variety dataset
- ~300 images with a much wider book taxonomy: open books, closed books (front and back covers), books at angles, spiral notebooks, small paper booklets, textbooks
- Photographed in realistic study contexts on desks
- Expected impact: book mAP50 from ~0.85 to ~0.90+, catches the closed-book failure mode observed in v1 testing.

## Priority 3: Fine-tune YOLO-World on proctoring long-tail
- Instead of using YOLO-World zero-shot, fine-tune on ~200 images per class for smartwatch, wireless earbud, hidden earpiece, small mirror
- Expected impact: open-vocab confidence rises from ~0.15-0.25 to ~0.5+, making the long-tail detections actually reliable rather than advisory

## Effort estimate
Priority 1: 7-11 hours (data collection dominant)
Priority 2: 5-7 hours
Priority 3: ~10 hours across all classes

Total: 22-28 hours for full v2 quality.

## Why deferred from v1
v1 ships with documented limitations rather than blocking on data collection. The dual-detector architecture (fine-tune + COCO + YOLO-World) provides adequate coverage for demonstration and for the pipeline architecture, which was the goal of Day 5. The data collection effort belongs to a v2 iteration once the full pipeline (Days 6-14) is validated end-to-end.

## Fairness note
The custom close-up webcam dataset (Priority 1) should include intentional demographic diversity: skin tones, ages, glasses/no glasses, head coverings. This ties directly to the Day 10 fairness audit findings and should be prioritized for any dataset improvements that hope to reduce bias-audit disparities.
