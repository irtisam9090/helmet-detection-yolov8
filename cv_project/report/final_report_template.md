# Safety Helmet Detection System Using YOLOv8
**AIRI Team PITB - AI Internship Task 1** | Irtisam Bashir | Submitted to: Omar Farooq

## 1. Problem Definition
**Objects detected:** helmet, no_helmet, person.

**Why useful:** Not wearing a helmet is a leading cause of serious injury on construction sites, in factories and on motorbikes. Automatic detection can support safety monitoring without a person watching every camera.

**Applications:** construction-site monitoring, factory safety checks, road-safety / traffic enforcement support.

**Target classes:** 0 = helmet, 1 = no_helmet, 2 = person.

**Final output:** an image/video with bounding boxes, class labels and confidence scores.

## 2. Dataset
- Total images: [FILL]
- Sources (with links/credit): [FILL]
- Manually annotated images: [FILL] (tool: [FILL])
- Cleaning: removed duplicates, avoided consecutive frames, kept easy and difficult examples (blur, small, partial, low light).
- Split: train [FILL] / val [FILL] / test [FILL]

| Class | Boxes (train) | Boxes (val) | Boxes (test) |
|-------|---------------|-------------|--------------|
| helmet | [FILL] | [FILL] | [FILL] |
| no_helmet | [FILL] | [FILL] | [FILL] |
| person | [FILL] | [FILL] | [FILL] |

(Use the output of `python scripts/validate_dataset.py` for these counts.)

## 3. data.yaml Explained
- path: root folder of the dataset
- train: training images (70%)
- val: validation images (20%), used each epoch and for choosing best.pt
- test: held-out images (10%), final evaluation
- names: class id to class name mapping

## 4. Training Configuration
| Item | Value |
|------|-------|
| Model | YOLOv8n pretrained |
| Epochs | 30 |
| Image size | 640 |
| Batch | 8 |
| Platform | Google Colab |
| GPU | [FILL] |
| Training time | [FILL] |

## 5. Evaluation
| Metric | Validation | Test |
|--------|-----------|------|
| Precision | [FILL] | [FILL] |
| Recall | [FILL] | [FILL] |
| mAP@0.5 | [FILL] | [FILL] |
| mAP@0.5:0.95 | [FILL] | [FILL] |

| Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|-------|-----------|--------|---------|--------------|
| helmet | [FILL] | [FILL] | [FILL] | [FILL] |
| no_helmet | [FILL] | [FILL] | [FILL] | [FILL] |
| person | [FILL] | [FILL] | [FILL] | [FILL] |

**Precision** is the share of predicted boxes that are correct. **Recall** is the share of real objects that were found. **mAP** is the mean Average Precision over classes; mAP@0.5 uses an IoU threshold of 0.5 and mAP@0.5:0.95 averages over thresholds from 0.5 to 0.95, so it rewards tighter boxes.

Best class: [FILL] because [FILL]. Weakest class: [FILL] because [FILL].

[INSERT: confusion matrix image, results.png loss curves]

## 6. Inference Results
[INSERT 15+ prediction images with boxes, labels and confidence scores]

Comments on detection quality: [FILL]. Video inference: [FILL or "not performed"].

## 7. Error Analysis
| Image | Actual Object | Model Prediction | Error Type | Possible Reason |
|-------|---------------|------------------|------------|-----------------|
| [FILL] | [FILL] | [FILL] | [FILL] | [FILL] |

(Minimum 10 rows. Start from `outputs/error_analysis/error_analysis_table.csv`.)

Summary of issues found: false positives [FILL], false negatives [FILL], wrong class [FILL], poor boxes [FILL], small objects [FILL], poor lighting [FILL], annotation mistakes [FILL].

**Improvements (at least 3):**
1. [FILL]
2. [FILL]
3. [FILL]

## 8. Conclusion
[FILL: 3-4 lines - what worked, what did not, what you learned]

## 9. References
[FILL: dataset links, Ultralytics docs https://docs.ultralytics.com]
