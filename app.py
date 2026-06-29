import streamlit as st
import torch
import timm
import json
import numpy as np
from PIL import Image
from torchvision import transforms

# --- Config ---
st.set_page_config(
    page_title="Plant Disease Detector",
    page_icon="🌿",
    layout="centered"
)

# --- Load model ---
@st.cache_resource
def load_model():
    with open('classes.json') as f:
        classes = json.load(f)
    model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=len(classes))
    model.load_state_dict(torch.load('best_plant_model.pth', map_location='cpu'))
    model.eval()
    return model, classes

model, classes = load_model()

# --- Transform ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# --- UI ---
st.title("🌿 Plant Disease Detector")
st.markdown("Upload a leaf image to detect the disease using AI.")

uploaded = st.file_uploader("Upload leaf image", type=["jpg", "jpeg", "png"])

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Uploaded Image", width=300)

    with st.spinner("Analyzing..."):
        tensor = transform(img).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=1)[0]
        confidence, pred_idx = probs.max(0)
        pred_class = classes[pred_idx.item()]

    # --- Clean up class name ---
    display_name = pred_class.replace("_", " ").replace("  ", " ")
    is_healthy = "healthy" in pred_class.lower()

    # --- Result ---
    if is_healthy:
        st.success(f"✅ **{display_name}**")
        st.info(f"Confidence: {confidence.item()*100:.1f}%")
    else:
        st.error(f"⚠️ **{display_name}**")
        st.info(f"Confidence: {confidence.item()*100:.1f}%")

    # --- Top 3 predictions ---
    st.markdown("### Top 3 Predictions")
    top3 = probs.topk(3)
    for prob, idx in zip(top3.values, top3.indices):
        name = classes[idx.item()].replace("_", " ")
        st.progress(float(prob), text=f"{name} — {prob*100:.1f}%")