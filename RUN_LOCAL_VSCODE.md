# Project VS Code mein chalane ka tareeqa (Windows)

Sab commands `cv_project` folder ke andar VS Code terminal mein chalayein.

## 0. Setup (ek baar)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt roboflow labelImg
```
GPU nahi hai to training CPU par bohat slow hogi: training Colab notebook se karein (zip mein hai), `best.pt` ko `models/` mein rakh dein, baqi sab local chalega.

## 1. Images jama karna (ye kaam main yahan se nahi kar saka: mere paas internet nahi)
**A. Roboflow Universe se (sab se tez, ~10 min):**
1. roboflow.com par free account banayein, universe.roboflow.com par "helmet detection" search karein.
2. 2-3 datasets chunein (jin mein helmet / no helmet / person hon). Har ek ka **naam, link, licence** ek file mein note karein.
3. Har dataset par: Download Dataset -> YOLOv8 -> "show download code" (workspace, project, version, API key milti hai):
```
python scripts/download_roboflow.py --api-key KEY --workspace WS --project PROJ --version 1 --out downloads/ds1
```
4. Alag datasets ke class names alag hote hain. Script pehle class names print karti hai, phir mapping karein:
```
python scripts/convert_export.py --src downloads/ds1 --out raw_export --map "helmet:0,hardhat:0,with_helmet:0,no_helmet:1,no_hardhat:1,without_helmet:1,person:2"
python scripts/convert_export.py --src downloads/ds2 --out raw_export --map "..."
```
**B. Kaggle:** dataset zip download karke extract karein, phir wohi `convert_export.py` (zaroori: us mein `data.yaml` ho; warna `names` aap khud ek `data.yaml` mein likh dein).

**C. Khud ki images/videos (annotation ke liye best):**
```
python scripts/extract_frames.py --video clip.mp4 --out my_images --every-sec 2
```

## 2. Annotation (kam az kam 100 images AAP ki apni)
- Apni 100+ images (C) ko annotate karein. Draft labels se kaam tez hoga:
```
python scripts/prelabel.py --images my_images --out my_images_draft
labelImg my_images_draft my_images_draft\classes.txt
```
LabelImg mein format **YOLO** select karein, har image kholen, galat boxes theek karein, helmet/no_helmet label lagayein, missing objects add karein.
(Draft sirf person pehchanta hai; helmet/no_helmet aap lagayenge. Draft ko bina dekhe use karna "manual annotation" nahi hoga aur marks isi par hain.)
- Ye images bhi `raw_export/` mein daal dein (image + same naam ki .txt).
- Public datasets ki images ko bhi sarsari dekh lein: galat labels hatayein ya theek karein.

## 3. Dataset tayyar karna
```
python scripts/prepare_dataset.py --src raw_export --dst dataset
python scripts/validate_dataset.py --dataset dataset
```
Target: 150-300 images (zyada ho to chhant lein ya 400+ rakhein agar stronger submission chahiye), 70/20/10 split, "OK - no problems found".

## 4. Training aur evaluation
```
python scripts/train.py
python scripts/evaluate.py
python scripts/predict.py
python scripts/error_analysis.py --model models/best.pt --dataset dataset --split test
```
Results: `outputs/training_results/yolov8n_baseline/` (results.png = loss curves, confusion_matrix.png, training_info.txt = GPU + time + config), `outputs/training_results/per_class_metrics.csv`, `outputs/predictions/test_predictions/`, `outputs/error_analysis/`.
Task ko "Colab notebook with visible outputs" bhi chahiye: wohi `notebooks/training_notebook.ipynb` Colab par ek baar run karke outputs ke saath save karein.

## 5. Demo (optional, extra marks)
```
streamlit run scripts/app.py
python scripts/predict_video.py --video input.mp4
```

## 6. Report
`report/final_report_template.md` bharein, phir `python scripts/build_report_pdf.py` se `final_report.pdf` banayein.
