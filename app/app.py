import html
import os
import re

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(page_title="Food & Crop Health Analyser", page_icon="🌿", layout="wide", initial_sidebar_state="collapsed")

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
.block-container { max-width: 1080px; padding-top: 2rem; position: relative; z-index: 1; }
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
def missing_files():
    return [
        f for pair in FILES.values() for f in pair
        if not os.path.exists(os.path.join(MODEL_DIR, f))
    ]


# ---------------------------------------------------------------
# Model loading and prediction (same logic as the training notebook)
# ---------------------------------------------------------------
@st.cache_resource
def load(name):
    model_file, label_file = FILES[name]
    from tensorflow import keras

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
    try:
        st.image(img, caption="Your photo", width="stretch")
    except Exception:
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
    """
<style>
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display: none; }
.brand { font-weight: 800; font-size: 1.35rem; padding: .35rem 0; white-space: nowrap; }
.brand span { background: linear-gradient(90deg, #a7f3d0, #67e8f9); -webkit-background-clip: text;
  background-clip: text; color: transparent !important; }
[data-testid="stPageLink-NavLink"] { border-radius: 14px; justify-content: center;
  background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.14);
  box-shadow: 0 4px 0 rgba(0,0,0,.25), 0 10px 18px rgba(0,0,0,.3); transition: transform .2s, background .2s; }
[data-testid="stPageLink-NavLink"]:hover { transform: translateY(-3px); background: rgba(52,211,153,.22); }
[data-testid="stPageLink-NavLink"][aria-current="page"] { background: linear-gradient(135deg, #10b981, #06b6d4); }
[data-testid="stPageLink-NavLink"] p { color: #eafff3 !important; font-weight: 600; }
.stButton button { width: 100%; border: 0; border-radius: 16px; padding: .7rem 1rem; font-weight: 800;
  background: linear-gradient(135deg, #10b981, #06b6d4); box-shadow: 0 6px 0 #065f46, 0 16px 26px rgba(0,0,0,.4);
  transition: transform .2s, box-shadow .2s; }
.stButton button p { color: #022 !important; font-size: 1.05rem; }
.stButton button:hover { transform: translateY(-3px); box-shadow: 0 9px 0 #065f46, 0 22px 30px rgba(0,0,0,.45); }
.pagetitle { text-align: center; font-weight: 800; font-size: 2rem; margin: .6rem 0 1rem; }
.pagetitle small { display: block; font-weight: 400; font-size: .95rem; color: #a7f3d0 !important; }
.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: .8rem; margin-top: 1rem; }
.stat { text-align: center; }
.stat b { display: block; font-size: 2.3rem; font-weight: 800; background: linear-gradient(90deg, #a7f3d0, #67e8f9);
  -webkit-background-clip: text; background-clip: text; color: transparent !important; }
.steps .glass p { margin: .3rem 0 0; font-size: .85rem; opacity: .85; }
.pipe { display: flex; align-items: stretch; gap: .6rem; flex-wrap: wrap; }
.pipe .glass { flex: 1; min-width: 200px; text-align: center; }
.pipe .arrow { align-self: center; font-size: 1.8rem; color: #67e8f9 !important; }
.cbody { padding: 0 .9rem .9rem; }
.cbody p { margin: 0 0 .5rem; }
.fruitgrid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: .8rem; }
.fcard { display: flex; gap: 1rem; align-items: center; }
.fcard .fi { font-size: 2.8rem; animation: bob 3.5s ease-in-out infinite; }
.fcard p { margin: .2rem 0 .5rem; font-size: .85rem; opacity: .85; }
.ok, .no { display: inline-block; font-size: .7rem; padding: .1rem .55rem; border-radius: 999px; margin-right: .2rem; }
.ok { background: #34d399; color: #062a1a !important; }
.no { background: #fb7185; color: #3b0610 !important; }
.footer { text-align: center; opacity: .65; font-size: .8rem; margin: 2.2rem 0 .5rem; }
</style>
""",
    unsafe_allow_html=True,
)

LEAF_ICONS = {"Potato": "🥔", "Tomato": "🍅", "Mango": "🥭"}
FRUIT_ICONS = {"apple": "🍎", "banana": "🍌", "orange": "🍊", "tomato": "🍅"}


def tiles_html(steps):
    return '<div class="tiles">' + "".join(
        '<div class="tile"><b>' + str(i) + "</b><span>" + html.escape(s) + "</span></div>"
        for i, s in enumerate(steps, 1)
    ) + "</div>"


def info_card(icon, title, text):
    return ('<div class="glass"><div class="ico">' + icon + "</div><b>" + title + "</b><p>" + text + "</p></div>")


def pagetitle(text, sub):
    st.markdown('<div class="pagetitle">' + text + "<small>" + sub + "</small></div>", unsafe_allow_html=True)


# ---------------- Page 1: Home ----------------
def page_home():
    st.markdown(
        '<div class="hero"><div class="leaf">🌿</div><h1>Know your crop’s health in seconds</h1>'
        '<p class="sub">An AI assistant that checks leaves for disease and fruit for freshness, '
        "then tells you what to do next.</p></div>"
        '<div class="stats">'
        '<div class="glass stat"><b>3</b>Leaf crops</div><div class="glass stat"><b>4</b>Fruits</div>'
        '<div class="glass stat"><b>' + str(len(DISEASE_INFO)) + '</b>Conditions</div>'
        '<div class="glass stat"><b>3</b>AI models</div></div>',
        unsafe_allow_html=True,
    )
    mid = st.columns([1, 1.3, 1])[1]
    if mid.button("🔬 Start analysing"):
        st.switch_page(analyse)
    st.markdown(
        '<div class="sec">How it works</div><div class="steps">'
        + info_card("📸", "1. Add a photo", "Upload a picture or use your camera.")
        + info_card("🧠", "2. AI sorts and checks", "A router picks the right specialist model.")
        + info_card("✅", "3. Get care tips", "See the result with simple treatment advice.")
        + '</div><div class="sec">What you can do</div><div class="steps">'
        + info_card("🍃", "Leaf disease check", "Spot diseases and pests on potato, tomato and mango leaves.")
        + info_card("🍎", "Fresh or rotten", "Tell fresh from rotten apples, bananas, oranges and tomatoes.")
        + info_card("💊", "Care and storage tips", "Practical advice for every result, no guesswork.")
        + "</div>",
        unsafe_allow_html=True,
    )


# ---------------- Page 2: Analyse ----------------
def page_analyse():
    pagetitle("🔬 Analyse", "Upload a photo or use your camera")
    miss = missing_files()
    if miss:
        st.error("These files are missing from the models/ folder: " + ", ".join(miss))
        st.write("Files found in models/:", sorted(os.listdir(MODEL_DIR)) if os.path.isdir(MODEL_DIR) else "folder not found")
        return
    try:
        import tensorflow  # noqa: F401
    except Exception as e:
        st.error(f"Import problem: {type(e).__name__}: {e}")
        st.info("Check that requirements.txt installs tensorflow.")
        return
    st.markdown(
        '<div class="steps">'
        + info_card("☀️", "Good light", "Use daylight, avoid harsh shadows.")
        + info_card("🎯", "One subject", "Show a single leaf or fruit.")
        + info_card("⬜", "Plain background", "A simple backdrop gives better results.")
        + "</div>",
        unsafe_allow_html=True,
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


# ---------------- Page 3: Crop Library ----------------
def condition_html(key):
    name = key.split("___", 1)[1].replace("_", " ")
    healthy = name.lower() == "healthy"
    info = DISEASE_INFO[key]
    return (
        '<details class="crop"><summary><span>' + ("✅" if healthy else "🩺") + "</span>"
        + html.escape(name.capitalize()) + "<em>" + ("Healthy" if healthy else "Condition") + "</em></summary>"
        '<div class="cbody"><p>' + html.escape(info["about"]) + "</p>" + tiles_html(info["treatment"]) + "</div></details>"
    )


def page_library():
    pagetitle("📚 Crop Library", "Everything the app can recognise, with care advice")
    view = st.radio("View", ["🍃 Leaf crops", "🍎 Fruits"], horizontal=True, label_visibility="collapsed")
    if view.startswith("🍃"):
        crop = st.radio("Crop", list(LEAF_ICONS), horizontal=True, format_func=lambda c: LEAF_ICONS[c] + " " + c)
        keys = [k for k in DISEASE_INFO if k.startswith(crop + "___")]
        st.markdown(
            '<div class="glass" style="--a:#34d399"><h3 style="margin:0">' + LEAF_ICONS[crop] + " " + crop
            + " leaves</h3><p class=\"tag\">" + str(len(keys)) + " conditions. Tap one to read about it.</p>"
            + "".join(condition_html(k) for k in keys) + "</div>",
            unsafe_allow_html=True,
        )
    else:
        cards = "".join(
            '<div class="glass fcard"><div class="fi">' + FRUIT_ICONS[f] + "</div><div><b>" + f.capitalize()
            + "</b><p>" + html.escape(FRUIT_TIPS.get(f, "")) + '</p><span class="ok">Fresh</span>'
            '<span class="no">Rotten</span></div></div>'
            for f in FRUITS
        )
        st.markdown(
            '<div class="fruitgrid">' + cards + '</div><div class="glass note">⚠️ ' + html.escape(ROTTEN_NOTE) + "</div>",
            unsafe_allow_html=True,
        )


# ---------------- Page 4: About ----------------
def page_about():
    pagetitle("ℹ️ About", "How the AI works and what to keep in mind")
    st.markdown(
        '<div class="sec">The three-step AI pipeline</div><div class="pipe">'
        + info_card("🧭", "Router", "Decides if the photo is a leaf, a fruit, or something else.")
        + '<div class="arrow">➜</div>'
        + info_card("🍃", "Crop specialist", "Names the leaf disease or pest for potato, tomato and mango.")
        + '<div class="arrow">or</div>'
        + info_card("🍎", "Fruit specialist", "Decides if the fruit is fresh or rotten.")
        + '</div><div class="sec">Built with care</div><div class="steps">'
        + info_card("🧠", "Transfer learning", "MobileNetV2 models fine-tuned on public plant and fruit photos.")
        + info_card("🪞", "Double check", "Each photo is also mirrored and the two results are averaged.")
        + info_card("🛑", "Says “not sure”", "Low-confidence results are never forced into a guess.")
        + '</div><div class="sec">Please note</div><div class="glass note">'
        + html.escape(NOTE) + " Results depend on photo quality, and the app only knows the crops and fruits listed "
        "in the Crop Library.</div>",
        unsafe_allow_html=True,
    )


# ---------------- Navigation ----------------
home = st.Page(page_home, title="Home", icon="🏠", url_path="home", default=True)
analyse = st.Page(page_analyse, title="Analyse", icon="🔬", url_path="analyse")
library = st.Page(page_library, title="Crop Library", icon="📚", url_path="library")
about = st.Page(page_about, title="About", icon="ℹ️", url_path="about")
try:
    pg = st.navigation([home, analyse, library, about], position="hidden")
except TypeError:
    pg = st.navigation([home, analyse, library, about])

bar = st.columns([2.2, 1, 1, 1.4, 1])
bar[0].markdown('<div class="brand">🌿 <span>CropCare AI</span></div>', unsafe_allow_html=True)
for col, page, label in zip(bar[1:], [home, analyse, library, about], ["Home", "Analyse", "Crop Library", "About"]):
    col.page_link(page, label=label)

pg.run()
st.markdown('<div class="footer">🌿 CropCare AI · Learning tool, not a professional diagnosis.</div>', unsafe_allow_html=True)
