import pickle
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError
import tensorflow as tf


st.set_page_config(page_title="COVID-19 Detection from Chest X-rays using CNN", page_icon="🧠", layout="wide")


MODEL_PATH = Path("best_model_vgg16.keras")
LABEL_ENCODER_PATH = Path("label_encoder.pkl")
DEFAULT_CLASS_LABELS = [
    "COVID-19","Normal",
    "Viral Pneumonia"
    
]


@st.cache_resource(show_spinner=False)
def load_cnn_model(model_path: str):
    """Load the trained CNN model from the selected Keras file."""
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = tf.keras.models.load_model(model_path)
    return model


@st.cache_resource(show_spinner=False)
def load_label_encoder(label_encoder_path: str):
    """Load the saved sklearn LabelEncoder used to map class indices to labels."""
    if not Path(label_encoder_path).exists():
        raise FileNotFoundError(f"Label encoder file not found: {label_encoder_path}")

    with open(label_encoder_path, "rb") as f:
        label_encoder = pickle.load(f)
    return label_encoder


def load_class_labels(label_path: str):
    """Try to read class labels from class_labels.txt if present."""
    labels = []
    if Path(label_path).exists():
        with open(label_path, "r", encoding="utf-8") as f:
            labels = [line.strip() for line in f if line.strip()]
    return labels


def preprocess_image(image: Image.Image, target_size=(224, 224)):
    """Convert uploaded image into the form expected by the CNN model."""
    image = image.convert("RGB")
    image = image.resize(target_size)
    image_array = np.asarray(image, dtype=np.float32)
    image_array = image_array / 255.0
    image_array = np.expand_dims(image_array, axis=0)
    return image_array


def predict_image(model, image_array, labels):
    """Run inference and return top prediction details."""
    predictions = model.predict(image_array, verbose=0)[0]
    pred_idx = int(np.argmax(predictions))
    pred_conf = float(predictions[pred_idx])

    if labels and len(labels) > pred_idx:
        pred_label = labels[pred_idx]
    else:
        pred_label = f"Class {pred_idx}"

    return pred_label, pred_conf, predictions


st.title("COVID-19 Detection from Chest X-rays using CNN")


with st.sidebar:
    st.header("Model Settings")
    model_path = st.text_input("Model file path", value=str(MODEL_PATH), help="Use the full path or relative path to your .keras model file.")
    label_encoder_path = st.text_input("Label encoder file", value=str(LABEL_ENCODER_PATH), help="Optional path to the saved label_encoder.pkl file.")
    label_path = st.text_input("Class labels file", value="class_labels.txt", help="Optional labels file, one class per line.")

    st.markdown("---")
    st.write("This UI expects a trained CNN model saved as a .keras file.")


try:
    model = load_cnn_model(model_path)
    st.success("Model is ready to predict the result , please upload the image for prediction.")
except Exception as e:
    st.error(f"Failed to load model: {e}")
    st.stop()

try:
    label_encoder = load_label_encoder(label_encoder_path)
except Exception:
    label_encoder = None

labels = load_class_labels(label_path)
if label_encoder is not None and not labels:
    labels = [str(label) for label in label_encoder.classes_]
if not labels:
    labels = DEFAULT_CLASS_LABELS.copy()

uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)

        if st.button("Classify Image"):
            with st.spinner("Running prediction..."):
                image_array = preprocess_image(image)
                pred_label, pred_conf, predictions = predict_image(model, image_array, labels)

            st.subheader("Prediction Result")
            st.metric("Predicted Class", pred_label)
            st.metric("Confidence", f"{pred_conf * 100:.2f}%")

            if labels:
                st.write("Class probabilities:")
                prob_df = []
                for i, score in enumerate(predictions):
                    prob_df.append({"Class": labels[i] if i < len(labels) else f"Class {i}", "Probability": float(score)})

                st.dataframe(prob_df, use_container_width=True)
            else:
                st.write("No class labels file was found. Showing probability values only with class indices.")
                top_indices = np.argsort(predictions)[::-1][:5]
                top_predictions = [
                    {"Class": f"Class {int(idx)}", "Probability": float(predictions[int(idx)])}
                    for idx in top_indices
                ]
                st.dataframe(top_predictions, use_container_width=True)
    except UnidentifiedImageError:
        st.error("Uploaded file is not a valid image.")
else:
    st.info("Please upload an image to classify.")
