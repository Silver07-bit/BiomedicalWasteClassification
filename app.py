import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import json
import os

# Page Configuration
st.set_page_config(
    page_title="Biomedical Waste Classifier",
    page_icon="⚕️",
    layout="wide"
)

# Custom Aesthetic CSS (Fixed layout conflict)
st.markdown("""
    <style>
    .metric-card {
        background-color: #ffffff;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.08);
        border: 1px solid #e9ecef;
        margin-bottom: 15px;
    }
    .prediction-header {
        font-size: 20px;
        font-weight: 700;
        color: #1e293b;
    }
    .confidence-text {
        font-size: 16px;
        color: #475569;
    }
    </style>
""", unsafe_allow_html=True)

MODEL_PATH = "best_model.pth"
CLASSES_PATH = "class_names.json"


@st.cache_resource
def load_model_and_classes():
    if not os.path.exists(CLASSES_PATH) or not os.path.exists(MODEL_PATH):
        return None, None

    with open(CLASSES_PATH, "r") as f:
        class_names = json.load(f)

    model = models.mobilenet_v2()
    model.classifier[1] = nn.Linear(model.last_channel, len(class_names))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
    model.eval()

    return model, class_names


def predict(image, model, class_names):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    img_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        confidence, predicted_idx = torch.max(probabilities, 0)

    return class_names[predicted_idx.item()], confidence.item(), probabilities


# Sidebar Navigation
st.sidebar.title("Navigation")
mode = st.sidebar.radio(
    "Select Input Mode:",
    ["📤 File Upload", "📷 Live Webcam"]
)

st.sidebar.markdown("---")
st.sidebar.info("💡 **Tip:** Ensure the waste item is clearly visible and well-lit for maximum accuracy.")

# Main Header
st.title("🏥 Biomedical Waste Classifier")
st.caption("AI-powered automated sorting system for pharmaceutical and biomedical waste materials.")
st.markdown("---")

model, class_names = load_model_and_classes()

if model is None:
    st.error(
        "⚠️ Model files not found! Ensure `best_model.pth` and `class_names.json` exist by letting `train.py` complete first.")
else:
    image_source = None

    # Layout Split
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("Input Source")
        if mode == "📤 File Upload":
            uploaded_file = st.file_uploader(
                "Drag and drop or browse waste image...",
                type=["jpg", "jpeg", "png", "webp"]
            )
            if uploaded_file is not None:
                image_source = Image.open(uploaded_file).convert("RGB")
                st.image(image_source, caption="Uploaded Image Preview", use_column_width=True)

        elif mode == "📷 Live Webcam":
            camera_file = st.camera_input("Capture item using camera")
            if camera_file is not None:
                image_source = Image.open(camera_file).convert("RGB")

    with col2:
        st.subheader("Classification Analysis")
        if image_source is not None:
            # Perform Prediction
            label, confidence, all_probs = predict(image_source, model, class_names)
            conf_percentage = confidence * 100

            # Card Display
            st.markdown(f"""
                <div class="metric-card">
                    <div class="prediction-header">Category Result:</div>
                    <h2 style="color: #2563eb; margin-top: 5px;">{label}</h2>
                    <div class="confidence-text">Confidence: <b>{conf_percentage:.2f}%</b></div>
                </div>
            """, unsafe_allow_html=True)

            # Confidence Bar
            st.progress(confidence)

            # Top Categories Breakdown
            st.write("---")
            st.markdown("##### Probabilities Breakdown")

            topk_probs, topk_indices = torch.topk(all_probs, min(3, len(class_names)))
            for prob, idx in zip(topk_probs, topk_indices):
                cls_name = class_names[idx.item()]
                st.write(f"**{cls_name}**: `{prob.item() * 100:.2f}%`")
                st.progress(prob.item())
        else:
            st.info("👈 Provide an input image on the left side to generate real-time classification results.")