import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib.pyplot as plt
import cv2
from tensorflow.keras.applications.efficientnet import preprocess_input

# CONFIG
MODEL_PATH = "plant_disease_efficientnet.keras"
IMG_SIZE = (224, 224)

CLASS_NAMES = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato__Target_Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Tomato__Tomato_mosaic_virus",
    "Tomato_healthy"
]

DISEASE_INFO = {
    "Potato___Early_blight": "Caused by Alternaria solani. Control using fungicides and crop rotation.",
    "Potato___Late_blight": "Caused by Phytophthora infestans. Same disease that caused the Irish famine.",
    "Tomato_Early_blight": "Fungal disease causing brown spots with concentric rings.",
    "Tomato_Late_blight": "Severe disease causing greasy lesions. Needs immediate fungicide treatment.",
    "Tomato_Leaf_Mold": "Mostly appears in humid environments. Reduce moisture and improve ventilation.",
    "Pepper__bell___Bacterial_spot": "Bacterial infection. Avoid overhead irrigation and use copper sprays."
}

# LOAD MODEL
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    return model

model = load_model()
st.write("Model output shape:", model.output_shape)

# STREAMLIT UI
st.set_page_config(page_title="Plant Disease Detection", layout="wide")

st.sidebar.title(" Plant Disease Detector")
st.sidebar.info("Upload a leaf image to detect the disease using EfficientNetB0.")

st.title(" Plant Disease Classification")
uploaded_image = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])

if uploaded_image is not None:
    img = Image.open(uploaded_image).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(img, caption="Uploaded Image", use_column_width=True)

    # PREPROCESSING
    img_resized = img.resize(IMG_SIZE)
    img_array = np.array(img_resized, dtype=np.float32)

    # Use EfficientNet preprocessing
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)

    # PREDICTION
    preds = model.predict(img_array)[0]
    class_idx = np.argmax(preds)
    pred_class = CLASS_NAMES[class_idx]

    with col2:
        st.success(f"### Prediction: **{pred_class}**")
        st.write(f"**Confidence:** {preds[class_idx] * 100:.2f}%")

        if pred_class in DISEASE_INFO:
            st.info(f"**About This Disease:**\n{DISEASE_INFO[pred_class]}")

    # CONFIDENCE BAR CHART
    st.subheader("Prediction Confidence Breakdown")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(CLASS_NAMES, preds)
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
    st.pyplot(fig)