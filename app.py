import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import timm


# -------------------------------
# Custom Model Architecture
# -------------------------------
class LeukemiaModel(nn.Module):
    def __init__(self):
        super(LeukemiaModel, self).__init__()
        # Use timm MobileNetV2
        self.base_model = timm.create_model("mobilenetv2_100", pretrained=False)

        in_features = self.base_model.classifier.in_features

        # Replace classifier head (same as in training notebook)
        self.base_model.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2),   # 2 classes: ALL, HEM
            nn.Softmax(dim=1)    # Probability distribution
        )

    def forward(self, x):
        return self.base_model(x)


# -------------------------------
# Load Model (with caching)
# -------------------------------
@st.cache_resource
def load_leukemia_model():
    model = LeukemiaModel()
    
    try:
        state_dict = torch.load("MNLC.pth", map_location=torch.device("cpu"))
        model.load_state_dict(state_dict, strict=True)
        st.success("✅ Model loaded successfully!")
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
    
    model.eval()
    return model


# -------------------------------
# Preprocessing
# -------------------------------
def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5],
                             std=[0.5, 0.5, 0.5])
    ])


# -------------------------------
# Prediction Function
# -------------------------------
def predict_image(model, image, transform):
    img = image.convert("RGB")
    img_tensor = transform(img).unsqueeze(0)

    with torch.no_grad():
        output = model(img_tensor)  # shape (1, 2)
        probs = output.squeeze().tolist()  # [p_all, p_hem]

    return probs


# -------------------------------
# Streamlit App
# -------------------------------
def main():
    st.set_page_config(
        page_title="Leukemia Detection",
        page_icon="🔬",
        layout="centered"
    )

    st.title("🔬 Leukemia Detection System")
    st.write("Upload a blood cell image for leukemia detection using MobileNetV2")

    # Load model + transforms
    model = load_leukemia_model()
    transform = get_transform()

    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an image...",
        type=["png", "jpg", "jpeg", "bmp"],
        help="Upload a blood cell image in PNG, JPG, JPEG, or BMP format"
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Uploaded Image")
            st.image(image, caption="Uploaded Sample", use_column_width=True)

        with col2:
            st.subheader("Prediction Result")

            if st.button("🔍 Analyze Image", type="primary"):
                with st.spinner("Analyzing image..."):
                    probs = predict_image(model, image, transform)
                    all_prob, hem_prob = probs  # [ALL, HEM]

                    if all_prob > hem_prob:
                        st.error("⚠️ **Leukemia Detected (ALL)**")
                        st.metric("Confidence", f"{all_prob:.2%}")
                        st.warning("⚕️ Please consult a medical professional.")
                        st.progress(all_prob)
                    else:
                        st.success("✅ **Normal (HEM)**")
                        st.metric("Confidence", f"{hem_prob:.2%}")
                        st.info("No signs of leukemia detected.")
                        st.progress(hem_prob)

    else:
        st.info("👆 Please upload an image to begin analysis")

    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: gray;'>
        <small>This is a diagnostic support tool. Always consult healthcare professionals for medical decisions.</small>
        </div>
        """,
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
