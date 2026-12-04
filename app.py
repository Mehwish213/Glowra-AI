import streamlit as st
import torch
from torchvision import transforms
from PIL import Image
import os

st.set_page_config(page_title="Face Skin Detector - 3 Models", layout="centered")
st.title("🧴 Face Skin Detector")
st.write("Apni face ki photo upload karo, 3 models check karenge.")

# ---------- 1. Model Load - TorchScript se ----------
@st.cache_resource
def load_model(filename):
    path = os.path.join(os.path.dirname(__file__), filename)
    if not os.path.exists(path):
        st.error(f"❌ Model nahi mila: {filename}")
        st.stop()
    # TorchScript model hai, is liye torch.jit.load use hoga
    model = torch.jit.load(path, map_location="cpu")
    model.eval()
    return model

with st.spinner("3 Models load ho rahe hain..."):
    acne_model = load_model("acne_model.pt")
    pigmentation_model = load_model("pigmentation_model.pt")
    fatigue_model = load_model("fatigue_model.pt")

st.success("✅ Teenon Models Ready Hain! (EfficientNet)")

# ---------- 2. Image ki Tayyari ----------
# EfficientNet ke liye 224 hi sahi hai
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def predict(model, image):
    img_tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        outputs = model(img_tensor)
        # Output kabhi tensor, kabhi tuple hota hai - dono handle kar liya
        if isinstance(outputs, (list, tuple)):
            outputs = outputs[0]
        # Agar 2 outputs hain [Normal, Disease]
        if outputs.shape[1] == 2:
            probs = torch.softmax(outputs, dim=1)
            confidence = probs[0][1].item() * 100
        # Agar 1 output hai (sigmoid wala)
        elif outputs.shape[1] == 1:
            confidence = torch.sigmoid(outputs)[0][0].item() * 100
        else:
            probs = torch.softmax(outputs, dim=1)
            confidence = probs[0].max().item() * 100
    return confidence

# ---------- 3. File Upload ----------
uploaded_file = st.file_uploader("Face ki photo yahan dalo", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Tumhari Upload ki hui Photo", use_container_width=True)

    if st.button("🔍 Check Karo - 3 Models Se"):
        with st.spinner("Teenon models check kar rahe hain..."):
            acne_conf = predict(acne_model, image)
            pig_conf = predict(pigmentation_model, image)
            fatigue_conf = predict(fatigue_model, image)

        results = [
            {"Disease": "Acne (Daanay)", "Confidence": acne_conf, "Model": "acne_model.pt"},
            {"Disease": "Pigmentation (Daagh)", "Confidence": pig_conf, "Model": "pigmentation_model.pt"},
            {"Disease": "Fatigue (Thakan / Dark Circles)", "Confidence": fatigue_conf, "Model": "fatigue_model.pt"},
        ]

        results_sorted = sorted(results, key=lambda x: x["Confidence"], reverse=True)
        top_result = results_sorted[0]

        st.markdown("---")
        st.subheader("🏆 Sab Se Zyada Detect Hua:")
        st.success(f"**{top_result['Disease']}**")
        st.metric(label="Confidence", value=f"{top_result['Confidence']:.2f}%")
        st.write(f"Model Used: `{top_result['Model']}`")

        st.markdown("---")
        st.subheader("📊 Teenon Models ka Confidence:")
        for r in results_sorted:
            st.write(f"**{r['Disease']}** - {r['Confidence']:.2f}%")
            st.progress(int(r['Confidence']))
            st.caption(f"Model: {r['Model']}")