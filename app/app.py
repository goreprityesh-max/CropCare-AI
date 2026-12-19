from explain import (
    make_gradcam,
    make_lime_heatmap,
    make_shap_heatmap,
    overlay_heatmap,
)
import hashlib
import html
import json

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Food and Crop Health Analyser", page_icon="🌿", layout="centered")

# ---------- Styling ----------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;700;800&family=Source+Sans+3:wght@400;600&display=swap');

:root {
  --bg: #0e2318;
  --bg2: #17392a;
  --text: #e8f3dc;
  --muted: #9fbf9a;
  --lime: #b8f05a;
  --sun: #ffd66b;
  --ok: #7be0a0;
  --bad: #ff8a6b;
  --warn: #ffd66b;
  --glass: rgba(255,255,255,.06);
  --edge: rgba(255,255,255,.14);
}

html, body, [class*="css"], .stApp { font-family: 'Source Sans 3', sans-serif; }
.stApp {
  color: var(--text);
  background:
    radial-gradient(900px 500px at 85% -10%, rgba(184,240,90,.18), transparent 60%),
    radial-gradient(700px 500px at -10% 30%, rgba(255,214,107,.10), transparent 60%),
    var(--bg);
}
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem; max-width: 760px; }

.stApp p, .stApp li, .stApp label,
[data-testid="stMarkdownContainer"] p, [data-testid="stCaptionContainer"] { color: var(--text); }
[data-testid="stCaptionContainer"] { color: var(--muted) !important; }

h1, h2, h3, h4 { font-family: 'Bricolage Grotesque', sans-serif !important; color: var(--text) !important; }
h3 { background: linear-gradient(90deg, var(--lime), var(--sun)); -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; }

/* Hero */
.hero { text-align: center; padding: 1.4rem 0 .6rem 0; }
.leaf {
  font-size: 3rem; display: inline-block;
  filter: drop-shadow(0 6px 18px rgba(184,240,90,.45));
  animation: sway 4s ease-in-out infinite; transform-origin: 50% 90%;
}
@keyframes sway { 0%,100% { transform: rotate(-6deg); } 50% { transform: rotate(6deg); } }
@media (prefers-reduced-motion: reduce) { .leaf { animation: none; } }
.hero h1 {
  font-weight: 800; font-size: 2.4rem; line-height: 1.1; margin: .2rem 0 .5rem 0; padding: 0;
  background: linear-gradient(90deg, var(--lime) 10%, var(--sun) 90%);
  -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent;
}
.hero p { color: var(--muted); font-size: 1.1rem; margin: 0 auto; max-width: 34ch; }

.steps { display: flex; gap: .6rem; margin: 1.1rem 0 1.3rem 0; }
.step {
  flex: 1; background: var(--glass); border: 1px solid var(--edge);
  border-radius: 16px; padding: .7rem .5rem; text-align: center; color: var(--text); font-size: .95rem;
}
.step b { display: block; font-family: 'Bricolage Grotesque', sans-serif; color: var(--lime); font-size: 1.05rem; }

/* Inputs */
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] {
  background: var(--glass); border-radius: 999px; padding: .4rem 1.2rem;
  border: 1px solid var(--edge); height: auto; color: var(--muted);
}
.stTabs [aria-selected="true"] { background: var(--lime); color: #0e2318 !important; border-color: var(--lime); font-weight: 600; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
[data-testid="stFileUploader"] section { background: var(--glass); border: 2px dashed var(--lime); border-radius: 18px; }
[data-testid="stFileUploader"] section * { color: var(--text) !important; }
[data-testid="stFileUploader"] button, [data-testid="stCameraInput"] button {
  background: var(--lime); color: #0e2318 !important; border: 0; border-radius: 999px; font-weight: 600;
}
[data-testid="stCameraInput"] { border-radius: 18px; overflow: hidden; }
[data-testid="stExpander"] { background: var(--glass); border: 1px solid var(--edge); border-radius: 16px; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: var(--sun) !important; }
[data-testid="stAlert"] { background: var(--glass); border: 1px solid var(--edge); border-radius: 16px; }

/* Result */
.card {
  background: var(--glass); border: 1px solid var(--edge);
  border-radius: 20px; padding: 1.2rem 1.3rem; margin-bottom: .9rem;
  backdrop-filter: blur(6px);
}
.status { display: flex; align-items: center; gap: 1.1rem; box-shadow: 0 0 40px -12px var(--ok); }
.status.bad { box-shadow: 0 0 40px -12px var(--bad); }
.status.warn { box-shadow: 0 0 40px -12px var(--warn); }
.ring { position: relative; width: 96px; height: 96px; flex: 0 0 96px; }
.ring svg { transform: rotate(-90deg); }
.ring .pct {
  position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center;
  font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 1.25rem; color: var(--text); line-height: 1;
}
.ring .pct small { font-family: 'Source Sans 3', sans-serif; font-weight: 400; font-size: .7rem; color: var(--muted); margin-top: 2px; }
.crop { color: var(--sun); font-size: .95rem; margin: 0; }
.name {
  font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800;
  font-size: 1.6rem; color: #fff; line-height: 1.15; margin: .1rem 0 .55rem 0;
}
.badge {
  display: inline-block; padding: .2rem .8rem; border-radius: 999px;
  font-weight: 600; font-size: .85rem; color: #0e2318; background: var(--ok);
}
.badge.bad { background: var(--bad); }
.badge.warn { background: var(--warn); }

.advice h4 { margin: 0 0 .35rem 0; font-size: 1.1rem; background: none; }
.advice p { margin: 0; color: var(--text); line-height: 1.6; }
.advice.about h4 { color: var(--lime) !important; }
.advice.todo { border-left: 5px solid var(--lime); }
.advice.todo h4 { color: var(--lime) !important; }
.advice.expert { border-left: 5px solid var(--sun); background: rgba(255,214,107,.09); }
.advice.expert h4 { color: var(--sun) !important; }

.alt { display: flex; align-items: center; gap: .6rem; margin: .4rem 0; font-size: .92rem; }
.alt .n { flex: 0 0 48%; color: var(--text); }
.alt .b { flex: 1; background: rgba(255,255,255,.1); border-radius: 999px; height: 8px; overflow: hidden; }
.alt .b > span { display: block; height: 100%; background: linear-gradient(90deg, var(--lime), var(--sun)); }
.alt .p { width: 3.2rem; text-align: right; color: var(--muted); }
.tips li { margin-bottom: .25rem; color: var(--text); }

/* Supported list */
.supported {
  background: var(--glass); border: 1px solid var(--edge); border-radius: 20px;
  padding: .9rem 1rem; margin: 1rem 0 .2rem 0;
}
.sup-row { display: flex; align-items: center; gap: .7rem; flex-wrap: wrap; padding: .35rem 0; }
.sup-row + .sup-row { border-top: 1px dashed var(--edge); }
.sup-title {
  flex: 0 0 5.2rem; font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700;
  font-size: 1rem; text-align: left;
}
.sup-row.crops .sup-title { color: var(--lime); }
.sup-row.fruits .sup-title { color: var(--sun); }
.sup-chips { display: flex; flex-wrap: wrap; gap: .4rem; }
.sup-chip {
  display: inline-flex; align-items: center; gap: .35rem;
  padding: .28rem .8rem; border-radius: 999px; font-size: .92rem; color: var(--text);
  background: rgba(255,255,255,.06); border: 1px solid var(--edge);
}
.crops .sup-chip { border-color: rgba(184,240,90,.55); background: rgba(184,240,90,.10); }
.fruits .sup-chip { border-color: rgba(255,214,107,.55); background: rgba(255,214,107,.10); }

/* 3D buttons */
[data-testid="stFileUploader"] button,
[data-testid="stCameraInput"] button,
.stButton > button,
.stTabs [data-baseweb="tab"] {
  position: relative;
  transition: transform .09s ease, box-shadow .09s ease, filter .15s ease;
  transform: translateY(0);
}
[data-testid="stFileUploader"] button,
[data-testid="stCameraInput"] button,
.stButton > button,
.stTabs [aria-selected="true"] {
  background: linear-gradient(180deg, #d9ff85 0%, #b8f05a 55%, #9dd23f 100%) !important;
  color: #0e2318 !important;
  border: 0 !important;
  border-radius: 999px !important;
  font-weight: 700;
  box-shadow:
    0 6px 0 #5f8a1c,
    0 12px 18px rgba(0,0,0,.40),
    inset 0 2px 0 rgba(255,255,255,.65),
    inset 0 -2px 0 rgba(0,0,0,.08);
}
.stTabs [data-baseweb="tab"] { margin-bottom: 8px; }
.stTabs [data-baseweb="tab"]:not([aria-selected="true"]) {
  background: linear-gradient(180deg, rgba(255,255,255,.14), rgba(255,255,255,.05));
  box-shadow:
    0 5px 0 rgba(0,0,0,.45),
    0 10px 14px rgba(0,0,0,.30),
    inset 0 1px 0 rgba(255,255,255,.25);
}
[data-testid="stFileUploader"] button:hover,
[data-testid="stCameraInput"] button:hover,
.stButton > button:hover,
.stTabs [data-baseweb="tab"]:hover {
  transform: translateY(-2px);
  filter: brightness(1.06);
}
[data-testid="stFileUploader"] button:active,
[data-testid="stCameraInput"] button:active,
.stButton > button:active,
.stTabs [data-baseweb="tab"]:active {
  transform: translateY(5px);
  box-shadow: 0 1px 0 #5f8a1c, 0 3px 6px rgba(0,0,0,.35), inset 0 2px 4px rgba(0,0,0,.18) !important;
}
@media (prefers-reduced-motion: reduce) {
  [data-testid="stFileUploader"] button, [data-testid="stCameraInput"] button,
  .stButton > button, .stTabs [data-baseweb="tab"] { transition: none; }
}
</style>
""",
    unsafe_allow_html=True,
)

# ---------- Mode ----------
# NEW = router -> leaf (crop model) / produce (food model) / other (rejected)
# CLASSIC = the old single model (crop_model_v2.keras)
CLASSIC = "Classic model"
NEW = "New model (leaf / produce)"
mode = NEW

# Pixel scaling for the NEW models: "raw" (0-255), "zero_one" (0-1) or "minus_one_one" (-1 to 1)
# If the new models give confident but wrong answers, try the other two values.
NEW_SCALING = "raw"

# Shows the router's probabilities on the page. Set to False once everything works.
DEBUG = False


# ---------- Model & data ----------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("models/crop_model_v2.keras")


@st.cache_data
def load_labels_and_advice():
    with open("models/labels_v2.txt") as f:
        labels = f.read().splitlines()
    with open("app/advice.json") as f:
        advice = json.load(f)
    return labels, advice


@st.cache_resource
def load_v3():
    out = {}
    for n in ["router", "crop", "food"]:
        m = tf.keras.models.load_model(f"models/v3/{n}_model.keras")
        with open(f"models/v3/{n}_labels.txt") as f:
            lab = [x.strip() for x in f.read().splitlines() if x.strip()]
        out[n] = (m, lab)
    return out


labels, advice = load_labels_and_advice()
model = load_model() if mode == CLASSIC else None


def pretty(label, default_crop=""):
    if "___" in label:
        crop, cond = label.split("___", 1)
    else:
        crop, cond = default_crop, label
    return crop.replace("_", " "), cond.replace("_", " ")


def is_healthy(label):
    low = label.lower()
    good = any(w in low for w in ("healthy", "fresh"))
    bad = any(w in low for w in ("unhealthy", "rotten", "stale", "disease"))
    return good and not bad


def produce_advice(healthy, name):
    if healthy:
        return {
            "about": f"This {name} looks fresh in the photo. No clear signs of rot or mould were found.",
            "do": "It should be fine to eat. Wash it well under running water first, and store it in a cool place or the fridge to keep it fresh longer.",
            "see_expert": "A photo cannot show everything. If it smells sour, or feels slimy or mushy inside, do not eat it.",
        }
    return {
        "about": f"This {name} shows signs of spoilage such as rot, mould or decay.",
        "do": "Do not eat it. Mould can spread through soft fruit, so cutting off the bad part is not safe. Throw it away and wash your hands and any surface it touched.",
        "see_expert": "If you already ate some and feel sick (vomiting, stomach pain or fever), see a doctor.",
    }


def esc(text):
    return html.escape(str(text))


def ring(pct, color):
    r = 42
    circ = 2 * 3.14159 * r
    dash = circ * pct / 100
    return (
        f'<div class="ring"><svg width="96" height="96" viewBox="0 0 96 96">'
        f'<circle cx="48" cy="48" r="{r}" fill="none" stroke="rgba(255,255,255,.12)" stroke-width="9"/>'
        f'<circle cx="48" cy="48" r="{r}" fill="none" stroke="{color}" stroke-width="9" '
        f'stroke-linecap="round" stroke-dasharray="{dash:.1f} {circ:.1f}"/></svg>'
        f'<div class="pct">{pct:.0f}%<small>sure</small></div></div>'
    )


# ---------- Header ----------
st.markdown(
    """
<div class="hero">
  <div class="leaf">🌿</div>
  <h1>Food and Crop Health Analyser</h1>
  <p>Snap a leaf or fruit and know what to do next.</p>
</div>
<div class="supported">
  <div class="sup-row crops">
    <div class="sup-title">🌱 Crops</div>
    <div class="sup-chips">
      <span class="sup-chip">🥔 Potato</span><span class="sup-chip">🍅 Tomato</span><span class="sup-chip">🥭 Mango</span>
    </div>
  </div>
  <div class="sup-row fruits">
    <div class="sup-title">🧺 Fruits</div>
    <div class="sup-chips">
      <span class="sup-chip">🍎 Apple</span><span class="sup-chip">🍌 Banana</span><span class="sup-chip">🍊 Orange</span><span class="sup-chip">🍅 Tomato</span>
    </div>
  </div>
</div>
<div class="steps">
  <div class="step"><b>1. Snap</b>Photo of a leaf or fruit</div>
  <div class="step"><b>2. Scan</b>AI checks it</div>
  <div class="step"><b>3. Act</b>Get clear advice</div>
</div>
""",
    unsafe_allow_html=True,
)

with st.expander("Tips for a good photo"):
    st.markdown(
        """
<ul class="tips">
<li>Use daylight and avoid harsh shadows.</li>
<li>Fill the frame with a single leaf or fruit.</li>
<li>Keep it steady, flat if it's a leaf, and in focus.</li>
<li>Include the spots or damage you're worried about.</li>
</ul>
""",
        unsafe_allow_html=True,
    )

# ---------- Input ----------
tab_cam, tab_up = st.tabs(["📷 Take a photo", "🖼️ Upload a photo"])
with tab_cam:
    cam_file = st.camera_input("Take a photo of a leaf or fruit", label_visibility="collapsed")
with tab_up:
    up_file = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

file = cam_file or up_file

# ---------- Analysis ----------
if file is None:
    st.info("Take or upload a photo of a supported crop leaf or fruit to begin.")
else:
    photo_key = hashlib.sha256(file.getvalue()).hexdigest()
    if st.session_state.get("_xai_photo_key") != photo_key:
        st.session_state["_xai_photo_key"] = photo_key
        st.session_state["_xai_heatmaps"] = {}

    img = Image.open(file).convert("RGB").resize((224, 224))
    x = np.expand_dims(np.array(img), 0)

    active_labels = labels
    group = ""
    rejected = False
    probs = None
    heatmap_model = model if mode == CLASSIC else None
    heatmap_input = x.astype("float32")
    heatmap_class_idx = None

    with st.spinner("Analysing photo..."):
        if mode == CLASSIC:
            probs = model.predict(x, verbose=0)[0]
        else:
            xf = x.astype("float32")
            if NEW_SCALING == "zero_one":
                xf = xf / 255.0
            elif NEW_SCALING == "minus_one_one":
                xf = xf / 127.5 - 1.0

            heatmap_input = xf
            v3 = load_v3()
            r_model, r_labels = v3["router"]
            rp = r_model.predict(xf, verbose=0)[0]
            route = r_labels[int(np.argmax(rp))].strip().lower()
            if DEBUG:
                st.caption("Router probabilities")
                st.code(
                    json.dumps(
                        {l: round(float(v), 3) for l, v in zip(r_labels, rp)},
                        indent=2,
                    ),
                    language="json",
                )

            if route == "leaf":
                m, active_labels = v3["crop"]
                group = "Leaf"
            elif route == "produce":
                m, active_labels = v3["food"]
                group = "Produce"
            else:
                rejected = True

            if not rejected:
                probs = m.predict(xf, verbose=0)[0]
                top = active_labels[int(np.argmax(probs))].lower().replace("_", " ")
                if route == "leaf" and "not" in top and "leaf" in top:
                    # Crop model says it is not a leaf, so give the food model a try
                    m, active_labels = v3["food"]
                    group = "Produce"
                    probs = m.predict(xf, verbose=0)[0]

            if rejected:
                heatmap_model = r_model
                heatmap_class_idx = int(np.argmax(rp))
            else:
                heatmap_model = m

    if not rejected:
        i = int(np.argmax(probs))
        conf = float(probs[i])
        pct = conf * 100
        heatmap_class_idx = i

    st.markdown("### Result")
    col_img, col_heatmap, col_res = st.columns([1, 1, 1.5], gap="medium")

    with col_img:
        st.image(img, width="stretch", caption="Your photo")

    with col_heatmap:
        st.markdown("#### AI heatmap")
        show_heatmap = st.radio(
            "Would you like to see the heatmap?",
            ["No", "Yes"],
            index=0,
            horizontal=True,
            key=f"show_heatmap_{photo_key}",
        )
        if show_heatmap == "Yes":
            if heatmap_model is None or heatmap_class_idx is None:
                st.info("Heatmap is unavailable for this photo.")
            else:
                explanation_method = st.selectbox(
                    "Explanation method",
                    ["Grad-CAM", "LIME", "SHAP"],
                    key=f"explanation_method_{photo_key}",
                )
                explanation_cache = st.session_state["_xai_heatmaps"]

                def target_class_probabilities(images):
                    batch = np.asarray(images, dtype=np.float32)
                    if mode != CLASSIC:
                        if NEW_SCALING == "zero_one":
                            batch = batch / 255.0
                        elif NEW_SCALING == "minus_one_one":
                            batch = batch / 127.5 - 1.0
                    predictions = heatmap_model.predict(batch, verbose=0)
                    return np.clip(predictions[:, heatmap_class_idx], 0.0, 1.0)

                if explanation_method not in explanation_cache:
                    with st.spinner(f"Generating {explanation_method} explanation..."):
                        if explanation_method == "Grad-CAM":
                            cam, _ = make_gradcam(
                                heatmap_model,
                                heatmap_input,
                                class_idx=heatmap_class_idx,
                            )
                        elif explanation_method == "LIME":
                            def lime_probabilities(images):
                                scores = target_class_probabilities(images)
                                return np.column_stack((1.0 - scores, scores))

                            cam = make_lime_heatmap(
                                np.asarray(img),
                                lime_probabilities,
                            )
                        else:
                            cam = make_shap_heatmap(
                                np.asarray(img),
                                target_class_probabilities,
                            )
                    explanation_cache[explanation_method] = cam

                cam = explanation_cache[explanation_method]
                if float(np.max(cam)) <= 1e-8:
                    st.info("The model found no strongly highlighted region for this prediction.")
                st.image(overlay_heatmap(img, cam), width="stretch")

    if rejected:
        with col_res:
            st.markdown(
                """
<div class="card status warn">
  <div>
    <p class="crop">Not recognised</p>
    <div class="name">Not a leaf or fruit</div>
    <span class="badge warn">Try another photo</span>
  </div>
</div>
<div class="card advice"><p>Take a close, well-lit photo of a single leaf or fruit.</p></div>
""",
                unsafe_allow_html=True,
            )
    else:
        with col_res:
            if conf < 0.60:
                st.markdown(
                    f"""
<div class="card status warn">
  {ring(pct, "#ffd66b")}
  <div>
    <p class="crop">Result unclear</p>
    <div class="name">Not sure yet</div>
    <span class="badge warn">Retake photo</span>
  </div>
</div>
<div class="card advice"><p>Take the photo in good light, close to one leaf or fruit, and keep it in focus.</p></div>
""",
                    unsafe_allow_html=True,
                )
            else:
                crop, cond = pretty(active_labels[i], group)
                healthy = is_healthy(active_labels[i])
                cls = "" if healthy else "bad"
                if group == "Produce":
                    badge = "Fresh" if healthy else "Spoiled"
                else:
                    badge = "Healthy" if healthy else "Disease detected"
                color = "#7be0a0" if healthy else "#ff8a6b"
                st.markdown(
                    f"""
<div class="card status {cls}">
  {ring(pct, color)}
  <div>
    <p class="crop">{esc(crop)}</p>
    <div class="name">{esc(cond)}</div>
    <span class="badge {cls}">{badge}</span>
  </div>
</div>
""",
                    unsafe_allow_html=True,
                )

        if conf >= 0.60:
            a = advice.get(active_labels[i], {})
            if not a and group == "Produce":
                a = produce_advice(
                    is_healthy(active_labels[i]),
                    pretty(active_labels[i], group)[1],
                )
            if a.get("about"):
                st.markdown(
                    f'<div class="card advice about"><h4>About this</h4><p>{esc(a["about"])}</p></div>',
                    unsafe_allow_html=True,
                )
            if a.get("do"):
                st.markdown(
                    f'<div class="card advice todo"><h4>What to do</h4><p>{esc(a["do"])}</p></div>',
                    unsafe_allow_html=True,
                )
            if a.get("see_expert"):
                st.markdown(
                    f'<div class="card advice expert"><h4>See an expert</h4><p>{esc(a["see_expert"])}</p></div>',
                    unsafe_allow_html=True,
                )

        with st.expander("Other possibilities"):
            rows = ""
            for k in np.argsort(probs)[::-1][:3]:
                c, d = pretty(active_labels[int(k)], group)
                p = float(probs[int(k)]) * 100
                rows += (
                    f'<div class="alt"><div class="n">{esc(c)} - {esc(d)}</div>'
                    f'<div class="b"><span style="width:{p:.1f}%"></span></div>'
                    f'<div class="p">{p:.1f}%</div></div>'
                )
            st.markdown(rows, unsafe_allow_html=True)

st.caption("This tool gives guidance only. For serious outbreaks, check with a local agriculture expert.")