
import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
import cv2

from PIL import Image
from pathlib import Path
from io import BytesIO
import sys


# =====================================================
# PROJECT SETTINGS
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parent
SRC_DIR = PROJECT_DIR / "src"

MODEL_PATH = (
    PROJECT_DIR
    / "outputs"
    / "models"
    / "deeptamper_spatial_best.pth"
)

sys.path.insert(0, str(SRC_DIR))

from models.deeptamper_spatial import DeepTamperSpatial


IMAGE_SIZE = 224
THRESHOLD = 0.15
DEVICE = torch.device("cpu")


# =====================================================
# STREAMLIT PAGE
# =====================================================

st.set_page_config(
    page_title="DeepTamper",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 DeepTamper")

st.subheader(
    "AI-Based Image Tampering Detection & Localization"
)

st.write(
    "Upload an image to analyze whether it may be "
    "authentic or manipulated and visualize suspicious regions."
)

st.info(
    "Research Prototype: Predictions may be inaccurate. "
    "Localization threshold is experimental."
)


# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found:\n{MODEL_PATH}"
        )

    model = DeepTamperSpatial()

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]

        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]

        elif "model" in checkpoint:
            state_dict = checkpoint["model"]

        else:
            state_dict = checkpoint

    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    return model


# =====================================================
# IMAGE PREPROCESSING
# =====================================================

def preprocess_image(image):

    image = image.convert("RGB")

    original_image = np.array(image)

    resized_image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR
    )

    image_array = np.array(
        resized_image
    ).astype(np.float32)

    image_array = image_array / 255.0

    # HWC to CHW
    image_array = np.transpose(
        image_array,
        (2, 0, 1)
    )

    image_tensor = torch.from_numpy(
        image_array
    ).float()

    image_tensor = image_tensor.unsqueeze(0)

    return original_image, image_tensor


# =====================================================
# MODEL PREDICTION
# =====================================================

def predict_image(model, image_tensor):

    image_tensor = image_tensor.to(DEVICE)

    with torch.no_grad():

        outputs = model(image_tensor)

        if isinstance(outputs, (tuple, list)):

            classification_output = outputs[0]
            localization_output = outputs[1]

        elif isinstance(outputs, dict):

            classification_output = outputs[
                "classification"
            ]

            localization_output = outputs[
                "localization"
            ]

        else:
            raise ValueError(
                "Unexpected model output format."
            )

        # Classification
        class_probabilities = torch.softmax(
            classification_output,
            dim=1
        )

        predicted_class = torch.argmax(
            class_probabilities,
            dim=1
        ).item()

        confidence = class_probabilities[
            0, predicted_class
        ].item()

        # Localization probability
        localization_probability = torch.sigmoid(
            localization_output
        )

        localization_probability = F.interpolate(
            localization_probability,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False
        )

        probability_map = (
            localization_probability[0, 0]
            .cpu()
            .numpy()
        )

    return predicted_class, confidence, probability_map


# =====================================================
# CREATE OVERLAY AND HEATMAP
# =====================================================

def create_overlay(
    original_image,
    probability_map
):

    height, width = original_image.shape[:2]

    probability_map = cv2.resize(
        probability_map,
        (width, height),
        interpolation=cv2.INTER_LINEAR
    )

    # Experimental threshold
    predicted_mask = (
        probability_map >= THRESHOLD
    )

    overlay = original_image.copy()

    # Red color
    red_color = np.array(
        [255, 0, 0],
        dtype=np.float32
    )

    overlay[predicted_mask] = (
        0.55 * overlay[predicted_mask]
        + 0.45 * red_color
    ).astype(np.uint8)

    # Probability heatmap
    heatmap = (
        probability_map * 255
    ).clip(0, 255).astype(np.uint8)

    heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    heatmap = cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB
    )

    return overlay, heatmap, predicted_mask


# =====================================================
# IMAGE UPLOAD
# =====================================================

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png", "bmp", "webp"]
)


# =====================================================
# ANALYSIS
# =====================================================

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file)

        original_image, image_tensor = preprocess_image(
            image
        )

        st.subheader("Original Image")

        st.image(
            original_image,
            use_container_width=True
        )

        if st.button(
            "Analyze Image",
            type="primary"
        ):

            with st.spinner("Analyzing image..."):

                model = load_model()

                (
                    predicted_class,
                    confidence,
                    probability_map
                ) = predict_image(
                    model,
                    image_tensor
                )

                (
                    overlay,
                    heatmap,
                    predicted_mask
                ) = create_overlay(
                    original_image,
                    probability_map
                )

            # Classification result
            st.subheader("Classification Result")

            if predicted_class == 1:

                st.error("Prediction: Tampered Image")

            else:

                st.success("Prediction: Real Image")

            st.metric(
                "Classification Confidence",
                f"{confidence * 100:.2f}%"
            )

            st.caption(
                "Confidence is the model's predicted class "
                "probability, not a guarantee."
            )

            # Localization
            st.subheader("Predicted Tampered Region")

            col1, col2 = st.columns(2)

            with col1:

                st.image(
                    overlay,
                    caption="Predicted Tampered Region",
                    use_container_width=True
                )

            with col2:

                st.image(
                    heatmap,
                    caption="Model Localization Probability",
                    use_container_width=True
                )

            st.write(
                f"Localization threshold: {THRESHOLD}"
            )

            st.write(
                f"Highlighted pixels: {np.sum(predicted_mask):,}"
            )

            st.write(
                f"Total pixels: {predicted_mask.size:,}"
            )

            st.caption(
                "Red regions indicate pixels selected by "
                "the model. They are not guaranteed to "
                "be tampered."
            )

            # Download overlay as PNG
            overlay_image = Image.fromarray(overlay)

            buffer = BytesIO()

            overlay_image.save(
                buffer,
                format="PNG"
            )

            st.download_button(
                label="Download Predicted Overlay",
                data=buffer.getvalue(),
                file_name="deeptamper_overlay.png",
                mime="image/png"
            )

    except Exception as error:

        st.error(f"Error: {error}")

        st.exception(error)
        if predicted_class == 0:
         st.warning(
        "The model classified this image as Real. "
        "The red localization map may contain false "
        "highlights and should not be treated as "
        "confirmed tampering."
    )
