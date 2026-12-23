"""House price demo. Run with: streamlit run app.py"""
import json
from pathlib import Path

import cv2
import keras
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent


@st.cache_resource
def load_model():
    return keras.models.load_model(HERE / "multimodal_house_model.keras", compile=False)


def prepare_photo(file):
    """Prepares the photo exactly like the notebook: RGB, 64x64 pixels, values from 0 to 1."""
    photo = np.asarray(ImageOps.exif_transpose(Image.open(file)).convert("RGB"))
    return cv2.resize(photo, (64, 64))[None].astype("float32") / 255.0


def predict_price(model, bedrooms, bathrooms, area, photo):
    scaling = json.loads((HERE / "scaling.json").read_text())
    low, high = np.array(scaling["feature_min"]), np.array(scaling["feature_max"])
    numbers = ((np.array([[bedrooms, bathrooms, area]]) - low) / (high - low)).astype("float32")
    scaled = float(model.predict([numbers, photo], verbose=0)[0][0])
    price = scaled * (scaling["price_max"] - scaling["price_min"]) + scaling["price_min"]
    return max(price, scaling["price_min"])


def main():
    st.set_page_config(page_title="House Price Estimate", page_icon="🏠")
    st.title("🏠 House Price Estimate")
    st.write("Enter the details of a house and add a photo of its front.")
    st.info("This is a learning project trained on about 400 houses. Its estimates are often far off.")

    bedrooms = st.sidebar.slider("Bedrooms", 1, 10, 3)
    bathrooms = st.sidebar.slider("Bathrooms", 1.0, 7.0, 2.0, step=0.5)
    area = st.sidebar.number_input("Area (sq ft)", min_value=500, max_value=10000, value=2000, step=100)
    file = st.file_uploader("Front photo", type=["jpg", "jpeg", "png"])
    if file is None:
        return

    try:
        photo = prepare_photo(file)
    except (OSError, ValueError):
        st.error("This photo could not be read. Please try another one.")
        return
    st.image(file, width=400)
    if st.button("Estimate the price"):
        price = predict_price(load_model(), bedrooms, bathrooms, area, photo)
        st.success(f"Estimated price: \\${price:,.0f}")


if __name__ == "__main__":
    main()
