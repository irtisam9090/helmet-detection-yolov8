# Safety Helmet Detection System Using YOLOv8

**AIRI Team PITB - AI Internship Task 1** | Author: Irtisam Bashir

An end-to-end Computer Vision project: data collection -> manual annotation -> YOLO dataset -> YOLOv8 training on Google Colab -> evaluation -> inference -> error analysis -> demo.

## 1. Problem
The system detects **helmet**, **no_helmet** and **person** in workplace / road-safety images and draws bounding boxes with confidence scores. It can support basic safety monitoring by flagging people who are not wearing helmets (construction sites, factories, motorbike riders).

| ID | Class |
|----|-------|
| 0 | helmet |
| 1 | no_helmet |
| 2 | person |

## 2. Dataset
- Total images: **[FILL: e.g. 250]**
- Sources: **[FILL: Roboflow Universe dataset names/links, Kaggle links, self-captured, video frames - credit every source]**
- Annotation tool: **[FILL: Roboflow Annotate / CVAT / LabelImg]**, manually annotated images: **[FILL: >= 100]**
- Split: 70% train / 20% val / 10% test -> **[FILL: n_train / n_val / n_test]**
- Format: YOLO (`<class_id> <x_center> <y_center> <width> <height>`, normalized 0-1)

## 3. Project structure
```
cv_project/
├── dataset/
│   ├── images/{train,val,test}/
│   ├── labels/{train,val,test}/
│   └── data.yaml
├── notebooks/training_notebook.ipynb
├── outputs/{training_results,predictions,demo_results}/
├── models/best.pt
├── report/final_report.pdf
├── scripts/                # helper scripts (see below)
├── README.md
└── requirements.txt
```

## 4. How to run
**Google Colab (main path)**
1. Upload the whole `cv_project/` folder to `MyDrive/cv_project/` in Google Drive.
2. Open `notebooks/training_notebook.ipynb` in Colab, set Runtime -> **T4 GPU**.
3. Runtime -> Run all. Everything (training, metrics, predictions, error table) is saved back to Drive.

**Local helper scripts**
```bash
pip install -r requirements.txt
python scripts/extract_frames.py --video clip.mp4 --out raw_images --every-sec 2   # frames from video
python scripts/prepare_dataset.py --src raw_export --dst dataset                    # dedupe + 70/20/10 split
python scripts/validate_dataset.py --dataset dataset                                # check YOLO format
python scripts/error_analysis.py --model models/best.pt --dataset dataset --split test
python scripts/predict_video.py --model models/best.pt --video input.mp4
streamlit run scripts/app.py                                                        # web demo
```

## 5. Training configuration
| Item | Value |
|------|-------|
| Model | YOLOv8n (pretrained `yolov8n.pt`) |
| Epochs | 30 |
| Image size | 640 |
| Batch size | 8 |
| Platform / GPU | Google Colab / **[FILL: e.g. Tesla T4]** |
| Training time | **[FILL: minutes]** |

## 6. Results
| Metric | Validation | Test |
|--------|-----------|------|
| Precision | [FILL] | [FILL] |
| Recall | [FILL] | [FILL] |
| mAP@0.5 | [FILL] | [FILL] |
| mAP@0.5:0.95 | [FILL] | [FILL] |

Best class: **[FILL]** | Weakest class: **[FILL]**

Confusion matrix, loss curves and 15+ prediction images are in `outputs/`.

## 7. Error analysis (summary)
**[FILL: 3-4 lines - main failure types, e.g. small helmets far from camera, low light, no_helmet vs helmet confusion, occlusion]**. Full table in `report/final_report.pdf`.

## 8. Future improvements
- Add more images for the weak class and more low-light / small-object examples
- Train YOLOv8s/m and compare
- Balance classes, fix annotation mistakes
- Deploy on Hugging Face Spaces / test on live CCTV video

## 9. Credits
Datasets and images: **[FILL: list sources with links]**. Built with Ultralytics YOLOv8, OpenCV, Roboflow/CVAT, Streamlit.
