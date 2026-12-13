import html
import os
import re

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(page_title="Food & Crop Health Analyser", page_icon="🌿", layout="centered")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;800&display=swap');
html, body, .stApp, .stApp * { font-family: 'Poppins', sans-serif; }
.stApp {
  background:
    radial-gradient(900px 500px at 8% -10%, #1f7a4d 0%, transparent 60%),
    radial-gradient(800px 500px at 100% 0%, #0e5f73 0%, transparent 55%),
    linear-gradient(160deg, #06140e, #0b2a1d 55%, #07161c);
  color: #eafff3;
}
.stApp p, .stApp label, .stApp li, .stApp span { color: #eafff3; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 860px; padding-top: 2rem; position: relative; z-index: 1; }
.stApp::before, .stApp::after {
  content: ""; position: fixed; border-radius: 50%; filter: blur(70px); opacity: .32;
  pointer-events: none; z-index: 0; animation: drift 16s ease-in-out infinite alternate;
}
.stApp::before { width: 380px; height: 380px; background: #34d399; top: 8%; left: -90px; }
.stApp::after { width: 420px; height: 420px; background: #22d3ee; bottom: 4%; right: -110px; animation-delay: -8s; }
@keyframes drift { to { transform: translate(60px, -40px) scale(1.15); } }
@keyframes spin3d { from { transform: rotateY(0deg); } to { transform: rotateY(360deg); } }

.hero { text-align: center; perspective: 900px; margin-bottom: 1.4rem; }
.leaf { font-size: 3.2rem; display: inline-block; animation: spin3d 7s linear infinite;
        filter: drop-shadow(0 12px 12px rgba(0,0,0,.5)); }
.hero h1 { font-weight: 800; font-size: 2.5rem; margin: .2rem 0 0; padding: 0;
  background: linear-gradient(90deg, #a7f3d0, #67e8f9, #bef264);
  -webkit-background-clip: text; background-clip: text; color: transparent !important;
  filter: drop-shadow(0 5px 0 rgba(0,0,0,.4)) drop-shadow(0 16px 18px rgba(0,0,0,.45));
  transform: perspective(700px) rotateX(14deg); }
.hero .sub { color: #a7f3d0 !important; margin: .4rem 0 0; }
.chips { display: flex; flex-wrap: wrap; gap: .5rem; justify-content: center; margin-top: .9rem; }
.chip { padding: .35rem .85rem; border-radius: 999px; font-size: .85rem;
  background: rgba(255,255,255,.08); border: 1px solid rgba(255,255,255,.18);
  box-shadow: 0 4px 0 rgba(0,0,0,.25), 0 10px 20px rgba(0,0,0,.25); transition: transform .25s; }
.chip:hover { transform: perspective(400px) translateY(-5px) rotateX(14deg); }

.glass { background: linear-gradient(145deg, rgba(255,255,255,.13), rgba(255,255,255,.04));
  border: 1px solid rgba(255,255,255,.18); border-radius: 22px; padding: 1.2rem 1.4rem;
  backdrop-filter: blur(14px); margin: .8rem 0;
  box-shadow: 0 1px 0 rgba(255,255,255,.25) inset, 0 4px 0 rgba(0,0,0,.22), 0 22px 44px rgba(0,0,0,.45);
  transform: perspective(900px) rotateX(2deg); transition: transform .35s, box-shadow .35s; }
.glass:hover { transform: perspective(900px) rotateX(0deg) translateY(-6px);
  box-shadow: 0 1px 0 rgba(255,255,255,.3) inset, 0 6px 0 rgba(0,0,0,.2), 0 32px 60px rgba(0,0,0,.55); }
.steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: .8rem; }
.steps .glass { text-align: center; padding: .9rem; margin: .4rem 0; }
.steps .ico { font-size: 1.8rem; }

.res { --c: #34d399; }
.res.bad { --c: #fb7185; }
.res.warn { --c: #fbbf24; }
.resrow { display: flex; align-items: center; gap: 1.2rem; }
.ring { width: 100px; height: 100px; border-radius: 50%; flex: none; display: grid; place-items: center;
  background: conic-gradient(var(--c) calc(var(--p) * 1%), rgba(255,255,255,.15) 0);
  box-shadow: 0 12px 26px rgba(0,0,0,.5); }
.ring span { width: 76px; height: 76px; border-radius: 50%; background: #0b1f17; display: grid;
  place-items: center; font-weight: 800; font-size: 1.2rem; box-shadow: inset 0 5px 12px rgba(0,0,0,.65); }
.badge { display: inline-block; padding: .2rem .75rem; border-radius: 999px; font-size: .75rem;
  font-weight: 600; background: var(--c); color: #062a1a !important; box-shadow: 0 4px 0 rgba(0,0,0,.25); }
.res h2 { margin: .35rem 0 0; font-size: 1.5rem; font-weight: 800; padding: 0; }
.res h4 { margin: 1rem 0 .2rem; color: #a7f3d0; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: .8rem; margin-top: .6rem; }
.tile { display: flex; gap: .65rem; padding: .85rem; border-radius: 16px;
  background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.14);
  box-shadow: 0 6px 0 rgba(0,0,0,.25), 0 14px 24px rgba(0,0,0,.3); transition: transform .25s; }
.tile:hover { transform: perspective(600px) rotateX(9deg) translateY(-5px); }
.tile b { flex: none; width: 26px; height: 26px; border-radius: 50%; display: grid; place-items: center;
  background: linear-gradient(135deg, #34d399, #22d3ee); color: #04281a !important; font-size: .8rem; }
.note { opacity: .75; font-size: .8rem; margin-top: .9rem; }

[data-testid="stFileUploaderDropzone"] { background: rgba(255,255,255,.07);
  border: 2px dashed rgba(167,243,208,.55); border-radius: 22px; box-shadow: 0 16px 34px rgba(0,0,0,.35); }
[data-testid="stFileUploaderDropzone"] * { color: #eafff3 !important; }
[data-testid="stFileUploaderDropzone"] button { background: linear-gradient(135deg, #10b981, #06b6d4);
  border: 0; border-radius: 12px; font-weight: 600; color: #022 !important;
  box-shadow: 0 5px 0 #065f46, 0 12px 20px rgba(0,0,0,.35); }
.stTabs [data-baseweb="tab-list"] { gap: .5rem; }
.stTabs [data-baseweb="tab"] { border-radius: 14px 14px 0 0; background: rgba(255,255,255,.06); padding: .6rem 1.1rem; }
.stTabs [aria-selected="true"] { background: rgba(52,211,153,.25) !important; }
[data-testid="stImage"] img { border-radius: 22px; transform: perspective(900px) rotateY(-4deg);
  box-shadow: 0 26px 50px rgba(0,0,0,.55), 0 0 0 4px rgba(255,255,255,.1); transition: transform .4s; }
[data-testid="stImage"] img:hover { transform: perspective(900px) rotateY(0deg) scale(1.02); }
[data-testid="stImageCaption"] { color: #a7f3d0 !important; }
@media (prefers-reduced-motion: reduce) { .leaf, .stApp::before, .stApp::after { animation: none; } }
@keyframes shimmer { to { background-position: 200% center; } }
@keyframes bob { 50% { transform: translateY(-6px) rotate(-4deg); } }
.hero h1 { background-size: 200% auto; animation: shimmer 6s linear infinite; }
.sec { text-align: center; margin: 1.6rem 0 .2rem; font-weight: 800; font-size: 1.3rem; color: #eafff3 !important; }
.sec small { display: block; font-weight: 400; font-size: .85rem; color: #a7f3d0 !important; }
.sup { display: grid; grid-template-columns: repeat(auto-fit, minmax(310px, 1fr)); gap: 1rem; }
.panel { position: relative; overflow: hidden; margin: .6rem 0; }
.panel::before { content: ""; position: absolute; left: 0; right: 0; top: 0; height: 6px; background: var(--g); }
.panel.leafp { --g: linear-gradient(90deg, #34d399, #22d3ee); --a: #34d399; }
.panel.fruitp { --g: linear-gradient(90deg, #fb923c, #fbbf24); --a: #fbbf24; }
.panel h3 { margin: .5rem 0 0; font-size: 1.2rem; font-weight: 800; color: var(--a) !important; padding: 0; }
.panel .tag { font-size: .8rem; opacity: .8; margin: 0 0 .7rem; }
.crop { margin: .5rem 0; border-radius: 16px; background: rgba(255,255,255,.07);
  border: 1px solid rgba(255,255,255,.14); box-shadow: 0 5px 0 rgba(0,0,0,.25), 0 12px 22px rgba(0,0,0,.3);
  transition: transform .25s; }
.crop:hover { transform: perspective(600px) rotateX(6deg) translateY(-3px); }
.crop summary { cursor: pointer; padding: .7rem .9rem; font-weight: 600; list-style: none; display: flex;
  align-items: center; gap: .6rem; }
.crop summary::-webkit-details-marker { display: none; }
.crop summary span { font-size: 1.5rem; }
.crop summary em { margin-left: auto; font-style: normal; font-size: .75rem; padding: .15rem .6rem;
  border-radius: 999px; background: var(--a); color: #062a1a !important; }
.crop[open] { background: rgba(52,211,153,.12); }
.crop ul { margin: 0; padding: 0 .9rem .8rem; list-style: none; display: flex; flex-wrap: wrap; gap: .4rem; }
.crop li { font-size: .78rem; padding: .2rem .6rem; border-radius: 999px; background: rgba(255,255,255,.1); }
.fgrid { display: grid; grid-template-columns: repeat(2, 1fr); gap: .7rem; }
.fruit { text-align: center; padding: .8rem .4rem; border-radius: 18px; background: rgba(255,255,255,.07);
  border: 1px solid rgba(255,255,255,.14); box-shadow: 0 6px 0 rgba(0,0,0,.25), 0 14px 24px rgba(0,0,0,.3);
  transition: transform .25s; }
.fruit:hover { transform: perspective(600px) rotateX(10deg) translateY(-5px); }
.fruit .fi { font-size: 2.2rem; display: inline-block; animation: bob 3.5s ease-in-out infinite; }
.fruit b { display: block; margin: .1rem 0 .4rem; }
.fruit .ok, .fruit .no { display: inline-block; font-size: .7rem; padding: .1rem .5rem; border-radius: 999px; margin: 0 .1rem; }
.fruit .ok { background: #34d399; color: #062a1a !important; }
.fruit .no { background: #fb7185; color: #3b0610 !important; }
@media (prefers-reduced-motion: reduce) { .fruit .fi, .hero h1 { animation: none; } }
</style>
""",
    unsafe_allow_html=True,
)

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
except Exception as e:
    st.error(f"Import problem: {type(e).__name__}: {e}")
    st.info("Check that requirements.txt installs tensorflow.")
    st.stop()

# ---------------------------------------------------------------
# Knowledge base (disease info and tips)
# ---------------------------------------------------------------
import re

FRUITS = ("apple", "banana", "orange", "tomato")
SUPPORTED_CROPS = ("Potato", "Tomato", "Mango")

# ======================= KNOWLEDGE BASE =======================
# The model only predicts a class name. This text is LOOKED UP (not generated),
# so it cannot be hallucinated. Always confirm treatments locally.
DISEASE_INFO = {
    "Potato___healthy": {"about": "No disease detected.",
        "treatment": ["Water at the base of the plant.", "Rotate crops each season.", "Check leaves weekly."]},
    "Potato___Early_blight": {"about": "Fungal disease (Alternaria solani). Dark brown spots with ring patterns, usually on older leaves first.",
        "treatment": ["Remove and destroy badly infected leaves.", "Avoid overhead watering; water at the base in the morning.",
                      "Rotate crops (avoid potato/tomato in the same spot for 2-3 years).",
                      "Use a recommended fungicide (e.g. copper-based or mancozeb) as per the label."]},
    "Potato___Late_blight": {"about": "Serious disease (Phytophthora infestans). Water-soaked dark patches that spread fast in cool, wet weather.",
        "treatment": ["Act quickly: remove and destroy infected plants (do not compost).", "Do not save tubers from infected plants.",
                      "Improve airflow and avoid wet foliage.",
                      "Preventive fungicide sprays are used; ask your local agriculture office which product is approved."]},
    "Tomato___healthy": {"about": "No disease detected.",
        "treatment": ["Water at the base, stake plants for airflow.", "Inspect leaves weekly, including the underside."]},
    "Tomato___Bacterial_spot": {"about": "Bacterial disease (Xanthomonas). Small dark, greasy-looking spots, sometimes with yellow halos.",
        "treatment": ["Use certified disease-free seed and seedlings.", "Avoid working with wet plants; avoid overhead watering.",
                      "Copper-based sprays can slow spread (they do not cure).", "Remove heavily infected plants and rotate crops."]},
    "Tomato___Early_blight": {"about": "Fungal disease (Alternaria solani). Brown spots with concentric rings on lower leaves.",
        "treatment": ["Remove infected lower leaves.", "Mulch to stop soil splash.", "Water at the base; space plants for airflow.",
                      "Use a recommended fungicide as per label; rotate crops."]},
    "Tomato___Late_blight": {"about": "Serious disease (Phytophthora infestans). Large greasy grey-green patches turning brown; spreads fast in cool, humid weather.",
        "treatment": ["Remove and destroy infected plants quickly (do not compost).", "Avoid wet foliage and improve ventilation.",
                      "Preventive fungicide programs are used; confirm the product with your local agriculture office."]},
    "Tomato___Leaf_Mold": {"about": "Fungal disease (Passalora fulva). Pale yellow patches on top of leaves, olive-grey mold underneath; common in high humidity.",
        "treatment": ["Reduce humidity and improve ventilation.", "Remove infected leaves.", "Avoid wetting leaves.",
                      "Use a recommended fungicide if severe."]},
    "Tomato___Septoria_leaf_spot": {"about": "Fungal disease (Septoria lycopersici). Many small round spots with dark borders and light centres, starting on lower leaves.",
        "treatment": ["Remove infected lower leaves.", "Mulch and avoid overhead watering.", "Rotate crops and clear plant debris after harvest.",
                      "Use a recommended fungicide as per label."]},
    "Tomato___Spider_mites Two-spotted_spider_mite": {"about": "Pest damage (not a disease). Tiny mites cause fine yellow speckles and sometimes webbing under leaves; worse in hot, dry weather.",
        "treatment": ["Spray leaves (especially undersides) with a strong stream of water.", "Insecticidal soap or neem oil can help.",
                      "Keep plants well watered; avoid drought stress."]},
    "Tomato___Target_Spot": {"about": "Fungal disease (Corynespora cassiicola). Brown spots with target-like rings on leaves.",
        "treatment": ["Remove infected leaves and plant debris.", "Improve airflow; avoid overhead watering.",
                      "Use a recommended fungicide as per label."]},
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {"about": "Virus spread by whiteflies. Leaves curl upward and yellow; plants stunted. No cure.",
        "treatment": ["Remove and destroy infected plants.", "Control whiteflies (yellow sticky traps, netting, insecticidal soap).",
                      "Plant resistant varieties next season."]},
    "Tomato___Tomato_mosaic_virus": {"about": "Virus causing mottled light/dark green leaves and distortion. No cure; spreads on hands and tools.",
        "treatment": ["Remove and destroy infected plants.", "Wash hands and disinfect tools after handling plants.",
                      "Use resistant varieties and clean seed."]},
}

DISEASE_INFO.update({
    "Mango___healthy": {"about": "No disease detected.",
        "treatment": ["Prune for airflow after harvest.", "Inspect new leaf flushes and flowers regularly."]},
    "Mango___Anthracnose": {"about": "Fungal disease (Colletotrichum). Dark, sunken spots on leaves, flowers and fruit; worse in wet, humid weather.",
        "treatment": ["Prune and destroy infected twigs and leaves.", "Avoid overhead watering.",
                      "Use a recommended fungicide (e.g. copper-based) at flowering as per the label.", "Keep the orchard floor clean of fallen debris."]},
    "Mango___Bacterial_Canker": {"about": "Bacterial disease (Xanthomonas). Angular, water-soaked black spots on leaves, with cankers on stems and fruit.",
        "treatment": ["Prune and destroy infected twigs.", "Copper-based sprays can slow spread (they do not cure).",
                      "Avoid injuring plants; use windbreaks."]},
    "Mango___Cutting_Weevil": {"about": "Insect pest (not a disease). Adult weevils cut young leaves, leaving leaf tips that look clipped or rolled.",
        "treatment": ["Collect and destroy cut leaves and fallen shoots.", "Protect new flushes with a recommended insecticide as per the label.",
                      "Keep the area under trees clean."]},
    "Mango___Die_Back": {"about": "Fungal disease (Lasiodiplodia). Twigs dry from the tip downward and leaves wither.",
        "treatment": ["Prune a few inches below the dead part and destroy the cuttings.", "Apply a recommended fungicide or copper paste on cut ends.",
                      "Avoid water stress and wounding."]},
    "Mango___Gall_Midge": {"about": "Insect pest (not a disease). Small galls or bumps on leaves, buds and flowers caused by midge larvae.",
        "treatment": ["Remove and destroy affected parts.", "Loosen the soil under trees to expose pupae.",
                      "Use a recommended insecticide at new flush as per the label."]},
    "Mango___Powdery_Mildew": {"about": "Fungal disease (Oidium mangiferae). White powdery coating on young leaves, flowers and small fruit.",
        "treatment": ["Use sulphur-based or other recommended fungicide at flowering, as per the label.", "Prune for airflow.",
                      "Remove heavily infected flower panicles."]},
    "Mango___Sooty_Mould": {"about": "Black sooty coating that grows on the sticky honeydew left by sap-sucking insects such as hoppers and scale.",
        "treatment": ["Control the insects (neem oil or a recommended insecticide).", "Wash leaves with water to remove the coating.",
                      "Prune dense branches for airflow."]},
})
MANGO_KEYWORDS = [("anthrac", "Mango___Anthracnose"), ("canker", "Mango___Bacterial_Canker"), ("weevil", "Mango___Cutting_Weevil"),
                  ("dieback", "Mango___Die_Back"), ("midge", "Mango___Gall_Midge"), ("powdery", "Mango___Powdery_Mildew"),
                  ("sooty", "Mango___Sooty_Mould"), ("healthy", "Mango___healthy")]
def lookup_info(label):
    """Match a Mango class by keyword when its folder name differs slightly from the names above."""
    if not label.startswith("Mango___"): return None
    cond = re.sub(r"[^a-z]", "", label.split("___", 1)[1].lower())
    for kw, key in MANGO_KEYWORDS:
        if kw in cond: return DISEASE_INFO[key]
    return None

FRUIT_TIPS = {
    "apple":  "Store in the fridge; apples give off ethylene gas that speeds up ripening of nearby produce.",
    "banana": "Keep at room temperature until ripe. Brown spots alone do not mean spoiled.",
    "orange": "Store in a cool, dry place or the fridge.",
    "tomato": "Ripen at room temperature away from direct sun; refrigerate only when fully ripe.",
}
ROTTEN_NOTE = ("Discard fruit with mould, a sour/fermented smell or leaking juice. For soft fruit such as tomato, "
               "do not just cut off the mouldy part. A photo cannot prove safety; if unsure, throw it out.")
NOTE = "Learning tool, not a professional diagnosis. For real crops, confirm with a local agriculture extension officer and follow product labels."

def pretty(label):
    if "___" in label:
        crop, cond = label.split("___"); return f"{crop} - {cond.replace('_', ' ')}"
    return label.replace("_", " ").capitalize()

def print_supported():
    print("SUPPORTED CROPS (leaf photos): Potato, Tomato, Mango")
    for crop in SUPPORTED_CROPS:
        print("\n" + "=" * 60 + f"\n{crop.upper()}")
        for k, v in DISEASE_INFO.items():
            if k.startswith(crop + "___"):
                print(f"\n* {pretty(k)}\n  About: {v['about']}")
                for s in v["treatment"]: print("    -", s)
    print("\n" + "=" * 60 + "\nSUPPORTED FRUITS (fresh / rotten): " + ", ".join(f.capitalize() for f in FRUITS))
    for f, t in FRUIT_TIPS.items(): print(f"  {f.capitalize()}: {t}")
    print("  If rotten:", ROTTEN_NOTE)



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


def result_card(title, badge, conf, tone="", extra=""):
    pct = int(round(conf * 100))
    st.markdown(
        '<div class="glass res ' + tone + '"><div class="resrow">'
        '<div class="ring" style="--p:' + str(pct) + '"><span>' + str(pct) + '%</span></div>'
        '<div><div class="badge">' + html.escape(badge) + '</div><h2>' + html.escape(title) + '</h2></div>'
        '</div>' + extra + '</div>',
        unsafe_allow_html=True,
    )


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
        result_card("Not sure", "Try again", conf, "warn",
                    "<p>Retake the photo: one leaf or fruit, good light, plain background.</p>")
    elif label == "other":
        result_card("Not a supported leaf or fruit", "Out of scope", conf, "warn",
                    "<p>Supported crops: Potato, Tomato, Mango. Fruits: Apple, Banana, Orange, Tomato.</p>")
    elif stage == "crop":
        healthy = label.lower().endswith("healthy")
        info = DISEASE_INFO.get(label) or lookup_info(label)
        extra = ""
        if info:
            tiles = "".join(
                '<div class="tile"><b>' + str(i) + '</b><span>' + html.escape(s) + '</span></div>'
                for i, s in enumerate(info["treatment"], 1)
            )
            extra = ("<p>" + html.escape(info["about"]) + "</p><h4>Basic care / treatment</h4>"
                     '<div class="tiles">' + tiles + '</div><div class="note">' + html.escape(NOTE) + "</div>")
        result_card(pretty(label), "Healthy" if healthy else "Issue detected", conf,
                    "" if healthy else "bad", extra)
    else:
        state, fruit = label.split("_", 1)
        extra = "<p>💡 " + html.escape(FRUIT_TIPS.get(fruit, "")) + "</p>"
        if state == "rotten":
            extra += '<div class="note">⚠️ ' + html.escape(ROTTEN_NOTE) + "</div>"
        result_card(pretty(label), "Fresh" if state == "fresh" else "Rotten", conf,
                    "" if state == "fresh" else "bad", extra)


# ---------------------------------------------------------------
# UI
# ---------------------------------------------------------------
st.markdown(
    '<div class="hero"><div class="leaf">🌿</div><h1>Food &amp; Crop Health Analyser</h1>'
    '<p class="sub">Snap a leaf or fruit and get an instant health check.</p>'
    '</div>'
    '<div class="steps">'
    '<div class="glass"><div class="ico">📸</div><b>1. Add a photo</b></div>'
    '<div class="glass"><div class="ico">🧠</div><b>2. AI sorts and checks it</b></div>'
    '<div class="glass"><div class="ico">✅</div><b>3. Get care tips</b></div></div>',
    unsafe_allow_html=True,
)

LEAF_ICONS = {"Potato": "🥔", "Tomato": "🍅", "Mango": "🥭"}
FRUIT_ICONS = {"apple": "🍎", "banana": "🍌", "orange": "🍊", "tomato": "🍅"}


def supported_html():
    leaf = ""
    for crop, icon in LEAF_ICONS.items():
        conds = [k.split("___", 1)[1].replace("_", " ") for k in DISEASE_INFO if k.startswith(crop + "___")]
        pills = "".join("<li>" + html.escape(c) + "</li>" for c in conds)
        leaf += ('<details class="crop"><summary><span>' + icon + "</span>" + crop +
                 "<em>" + str(len(conds)) + " conditions</em></summary><ul>" + pills + "</ul></details>")
    fruit = "".join(
        '<div class="fruit"><div class="fi">' + FRUIT_ICONS[f] + "</div><b>" + f.capitalize() +
        '</b><span class="ok">Fresh</span><span class="no">Rotten</span></div>'
        for f in FRUITS
    )
    return (
        '<div class="sec">What can I analyse?<small>Two separate checks, tap a crop to see its conditions</small></div>'
        '<div class="sup">'
        '<div class="glass panel leafp"><h3>🍃 Leaf health</h3>'
        '<p class="tag">Upload a close-up of a single leaf to detect diseases and pests.</p>' + leaf + "</div>"
        '<div class="glass panel fruitp"><h3>🍎 Fruit freshness</h3>'
        '<p class="tag">Upload a fruit photo to check if it is fresh or rotten.</p>'
        '<div class="fgrid">' + fruit + "</div></div></div>"
    )


st.markdown(supported_html(), unsafe_allow_html=True)

tab_upload, tab_camera = st.tabs(["📁 Upload photo", "📷 Use camera"])

with tab_upload:
    uploaded = st.file_uploader("Upload a leaf or fruit photo", type=["jpg", "jpeg", "png"])
    if uploaded:
        show_result(Image.open(uploaded))

with tab_camera:
    shot = st.camera_input("Take a photo")
    if shot:
        show_result(Image.open(shot))

st.caption("Learning tool, not a professional diagnosis. Confirm with a local agriculture officer.")
