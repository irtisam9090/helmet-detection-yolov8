# START HERE - Helmet Detection Project (7-din ka plan)

Is kit mein **code, notebook, scripts, README aur report templates** tayyar hain. Jo kaam sirf aap kar sakte hain
(images jama karna, annotate karna, Colab GPU par train karna) uska poora tareeqa neeche hai.

## Project choice (approval zaroori hai)
Maine **Option B: Safety Helmet Detection** rakha hai (classes: `helmet`, `no_helmet`, `person`).
Option B PDF ki list mein hai, is liye alag approval ki zaroorat nahi, lekin Omar Farooq ko ek line message kar dein:
"Sir, main Option B (Helmet Detection) par kaam kar raha hoon."

## Kit ke andar kya hai
- `cv_project/` - PDF wala exact folder structure
- `notebooks/training_notebook.ipynb` - Colab notebook (setup, GPU check, training, metrics, predictions, error analysis)
- `dataset/data.yaml` - classes aur paths (explanation comments ke saath)
- `scripts/` - frames nikalna, duplicate hatana + 70/20/10 split, dataset check, error table, video inference, Streamlit demo, report PDF banana
- `README.md`, `report/final_report_template.md`, `report/linkedin_post.md`

## Day-by-day

**Day 1-2: Images jama karein (target 250-300)**
1. Roboflow Universe (universe.roboflow.com) par search karein: "helmet detection", "no helmet", "safety helmet", "motorcycle helmet".
   Dataset ka naam/link note karein (report mein credit dena zaroori hai).
2. Kaggle par "helmet detection" datasets. Licence check karein.
3. Khud ki photos / short videos: `python scripts/extract_frames.py --video clip.mp4 --every-sec 2`.
4. Variety rakhein: chhote/bade, blur, raat/andhera, aadhe nazar aate log, alag angles.
   Teeno classes ki images honi chahiye. Duplicate nahi.
5. Kam az kam **100 images khud annotate** karni hain, baqi pre-annotated dataset se aa sakti hain
   lekin unhein review aur theek karein (marks annotation quality par hain: 20).

**Day 3: Annotation (Roboflow Annotate sab se asaan)**
1. Roboflow par new project -> Object Detection -> images upload.
2. Classes EXACT yeh banayein, isi order mein: `helmet`, `no_helmet`, `person`.
3. Tight box, har visible object par, ek box mein do log nahi, dhundle objects par random label nahi.
4. Bounding box tabhi jab class saaf ho (aadha helmet/sir nazar aaye to bhi theek agar class clear hai).

**Day 4: Export aur split**
1. Roboflow se **YOLOv8 format** mein export karein (zip). Agar Roboflow ne khud split kiya hai to usi ko 70/20/10 rakhein.
   Warna sab images+labels ek folder `raw_export/` mein rakhein aur:
   ```
   python scripts/prepare_dataset.py --src raw_export --dst cv_project/dataset
   ```
2. Check: `python scripts/validate_dataset.py --dataset cv_project/dataset`
   Result "OK - no problems found" aana chahiye. Class IDs `data.yaml` se match honi chahiye
   (agar Roboflow export ka order alag ho to `data.yaml` ke `names` ko export wale `data.yaml` ke mutabiq kar lein).

**Day 5: Training (Colab)**
1. Poora `cv_project/` folder Google Drive mein `MyDrive/cv_project/` par upload karein.
2. Notebook Colab mein kholein -> Runtime -> Change runtime type -> **T4 GPU**.
3. **Run all**. GPU output (`nvidia-smi`) visible rehna chahiye. Training time aur GPU report ke liye note karein.
4. `best.pt` khud `models/` mein copy ho jayega.

**Day 6: Evaluation + inference + error analysis**
1. Notebook ke metrics cells se Precision/Recall/mAP, confusion matrix, loss curves, per-class table milte hain.
2. 15+ prediction images notebook mein dikh jati hain (`outputs/predictions/`).
3. Error analysis cell table bana deta hai. **Aap ko kam az kam 10 images khud dekh kar "Possible Reason" likhna hai**
   (small object, occlusion, low light, blur, similar appearance, annotation mistake) aur 3 improvements likhni hain.
4. Optional: video demo, `streamlit run scripts/app.py`.

**Day 7: Report aur submission**
1. `report/final_report_template.md` ko apne numbers/alfaz mein bharein. Images ke liye line likhein: `IMG: outputs/training_results/yolov8n_baseline/confusion_matrix.png`
2. PDF: `python scripts/build_report_pdf.py --md report/final_report_template.md --out report/final_report.pdf`
   (ya Word/Docs mein bana kar PDF export karein).
3. `README.md` ke `[FILL]` bharein, GitHub par push karein ya Drive link share karein (link ko "Anyone with the link" karein).
4. `report/linkedin_post.md` apne alfaz mein theek karke post karein.

## Final checklist (marking ke hisaab se)
- [ ] 150-300 images, 3 classes, har class represented, sources report mein
- [ ] 100+ images khud annotate, tight boxes, consistent class names (20 marks)
- [ ] Folder structure + YOLO format sahi, `validate_dataset.py` OK (10)
- [ ] YOLOv8n, 30+ epochs, imgsz 640, best.pt, GPU + time note (15)
- [ ] Precision/Recall/mAP, confusion matrix, loss curves, best/worst class ki wajah (15)
- [ ] 15+ prediction images (boxes + labels + confidence) (10)
- [ ] 10+ errors ka table + 3 improvements (5)
- [ ] README + final_report.pdf + Drive/GitHub link + LinkedIn section (5)
- [ ] Notebook mein saare outputs visible

## Tips
- Agar val mAP bohat kam aye: images/annotation quality aur class balance dekhein, epochs 50 karein, YOLOv8s ka dusra experiment chalayen (zyada marks).
- Report mein sirf wo likhein jo aap ne kiya; sources ka credit zaroor dein.
- Notebook mein `PROJECT` path alag ho to us ek variable ko aur `data.yaml` ke `path` ko badal dein.
