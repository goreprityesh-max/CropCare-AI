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
