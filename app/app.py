import os

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(page_title="Food & Crop Health Analyser", page_icon="🌿", layout="centered")

# ---------------------------------------------------------------
# Paths (work locally and on Streamlit Cloud)
# ---------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Edit these names if the files in your models/ folder are named differently
FILES = {
    "router": ("router_model.keras", "router_labels.txt"),
    "crop": ("crop_model.keras", "crop_labels.txt"),
    "food": ("food_model.keras", "food_labels.txt"),
}

# ---------------------------------------------------------------
# Imports that can fail: show the real error instead of a redacted one
# ---------------------------------------------------------------
try:
    from tensorflow import keras
    from knowledge import DISEASE_INFO, FRUIT_TIPS, NOTE, ROTTEN_NOTE, lookup_info, pretty
except Exception as e:
    st.error(f"Import problem: {type(e).__name__}: {e}")
    st.info("Check that app/knowledge.py exists and that requirements.txt installs tensorflow.")
    st.stop()

# ---------------------------------------------------------------
# Check files exist
# ---------------------------------------------------------------
missing = [
    f for pair in FILES.values() for f in pair if not os.path.exists(os.path.join(MODEL_DIR, f))
]
if missing:
    st.error("These files are missing from the models/ folder: " + ", ".join(missing))
    st.write("Files found in models/:", sorted(os.listdir(MODEL_DIR)) if os.path.isdir(MODEL_DIR) else "folder not found")
    st.stop()


# ---------------------------------------------------------------
# Model loading and prediction (same logic as the training notebook)
# ---------------------------------------------------------------
@st.cache_resource
def load(name):
    model_file, label_file = FILES[name]
    model = keras.models.load_model(os.path.join(MODEL_DIR, model_file))
    with open(os.path.join(MODEL_DIR, label_file)) as f:
        labels = [line.strip() for line in f.read().splitlines() if line.strip()]
    return model, labels


def predict_probs(name, img):
    model, labels = load(name)
    x = np.array(img, dtype="float32")  # raw 0-255; the model rescales internally
    batch = np.stack([x, x[:, ::-1, :]])  # original + mirrored image
    p = model(batch, training=False).numpy().mean(axis=0)
    return p, labels


def decide(p, labels, min_conf, min_margin):
    order = np.argsort(p)[::-1]
    conf = float(p[order[0]])
    margin = float(p[order[0]] - p[order[1]])
    return labels[order[0]], conf, (conf >= min_conf and margin >= min_margin)


def predict_label(img):
    """Returns (label, confidence, stage). label can be 'other' or 'unsure'."""
    p, labels = predict_probs("router", img)
    kind, conf, ok = decide(p, labels, 0.70, 0.30)
    if not ok:
        return "unsure", conf, "router"
    if kind == "other":
        return "other", conf, "router"
    stage = "crop" if kind == "leaf" else "food"
    p2, labels2 = predict_probs(stage, img)
    lab, conf2, ok2 = decide(p2, labels2, 0.80, 0.25)
    if not ok2:
        return "unsure", conf2, stage
    if lab.startswith("other"):
        return "other", conf2, stage
    return lab, conf2, stage


def show_result(pil_img):
    img = ImageOps.exif_transpose(pil_img).convert("RGB")
    st.image(img, caption="Your photo", use_container_width=True)
    img224 = img.resize((224, 224), Image.BILINEAR)

    with st.spinner("Analysing..."):
        try:
            label, conf, stage = predict_label(img224)
        except Exception as e:
            st.error(f"Prediction failed: {type(e).__name__}: {e}")
            return

    if label == "unsure":
        st.warning("Not sure. Retake the photo: one leaf or fruit, good light, plain background.")
    elif label == "other":
        st.info(
            "Not a supported leaf or fruit. Supported crops: Potato, Tomato, Mango. "
            "Fruits: Apple, Banana, Orange, Tomato."
        )
    else:
        st.success(f"Result: {pretty(label)} ({conf * 100:.0f}% confident)")
        if stage == "crop":
            info = DISEASE_INFO.get(label) or lookup_info(label)
            if info:
                st.markdown("**About:** " + info["about"])
                st.markdown("**Basic care / treatment:**")
                for step in info["treatment"]:
                    st.markdown("- " + step)
                st.caption(NOTE)
        else:
            state, fruit = label.split("_", 1)
            st.markdown("**Tip:** " + FRUIT_TIPS.get(fruit, ""))
            if state == "rotten":
                st.warning(ROTTEN_NOTE)


# ---------------------------------------------------------------
# UI
# ---------------------------------------------------------------
st.title("🌿 Food & Crop Health Analyser")
st.caption(
    "Leaves: Potato, Tomato, Mango. Fruits (fresh or rotten): Apple, Banana, Orange, Tomato. "
    "Learning tool, not a professional diagnosis."
)

tab_upload, tab_camera = st.tabs(["📁 Upload photo", "📷 Use camera"])

with tab_upload:
    uploaded = st.file_uploader("Upload a leaf or fruit photo", type=["jpg", "jpeg", "png"])
    if uploaded:
        show_result(Image.open(uploaded))

with tab_camera:
    shot = st.camera_input("Take a photo")
    if shot:
        show_result(Image.open(shot))
