"""Streamlit demo: upload an image -> get helmet / no_helmet / person detections.

Run:
    streamlit run scripts/app.py
"""
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Helmet Detection - YOLOv8", page_icon="⛑️")
st.title("⛑️ Safety Helmet Detection (YOLOv8)")
st.caption("Detects: helmet, no_helmet, person")


@st.cache_resource
def load_model(path):
    return YOLO(path)


weights = st.sidebar.text_input("Model path", "models/best.pt")
conf = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.35, 0.05)
model = load_model(weights)

file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
if file:
    img = Image.open(file).convert("RGB")
    res = model.predict(np.array(img), conf=conf, verbose=False)[0]
    st.image(res.plot()[:, :, ::-1], caption="Detections", use_container_width=True)
    if len(res.boxes):
        st.subheader("Detected objects")
        for b in res.boxes:
            st.write(f"**{model.names[int(b.cls)]}** - confidence {float(b.conf):.2f}")
    else:
        st.info("No objects detected at this threshold.")
