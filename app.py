from flask import Flask, render_template, request, jsonify
import os
import re
import traceback
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

app = Flask(__name__)

MODEL_PATH = "model/Model3_EfficientNet_BiLSTM_Transformer_Tuned.keras"
CSV_PATH = "data/allergen_dataset.csv"
TRAIN_DIR = "train"
IMG_SIZE = 224

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(f"CSV file not found: {CSV_PATH}")

model = tf.keras.models.load_model(MODEL_PATH)

df = pd.read_csv(CSV_PATH)
df.columns = [c.strip() for c in df.columns]

required_cols = [
    "Food Product", "Main Ingredient", "Sweetener",
    "Fat/Oil", "Seasoning", "Allergens", "Prediction"
]
for col in required_cols:
    if col not in df.columns:
        df[col] = ""

default_user_preferences = {
    "low_sugar": False,
    "low_fat": False,
    "high_protein": False,
    "dairy_free": False,
    "gluten_free": False,
    "nut_free": False,
    "vegetarian": False
}

FOOD_RULES = {
    "sweet_baked": ["jalebi", "kulfi", "cake", "cookie", "biscuit", "dessert", "sweet"],
    "fried": ["fried", "pakode", "pakora", "samosa", "paani puri", "chole bhature"],
    "pizza": ["pizza"],
    "burger": ["burger"],
    "drink": ["chai", "juice", "cola", "drink", "shake"],
    "rice_based": ["fried rice", "biryani", "rice"],
    "protein_food": ["kadai paneer", "dal makhani", "paneer", "chole", "idli", "dosa", "chapati", "egg", "chicken", "fish"]
}

SUGAR_WORDS = ["sugar", "glucose", "syrup", "fructose", "jaggery"]
FAT_WORDS = ["butter", "cream", "oil", "ghee", "cheese", "mayo", "mayonnaise"]
REFINED_WORDS = ["maida", "refined flour", "white flour", "flour"]
PROTEIN_WORDS = ["milk", "paneer", "dal", "lentil", "beans", "chole", "tofu", "soy", "nuts", "egg", "chicken", "fish"]
FIBER_WORDS = ["oats", "whole wheat", "brown rice", "vegetables", "fruits", "seeds", "millet", "ragi"]

TRANSLATIONS = {
    "en": {
        "low": "Low",
        "moderate": "Moderate",
        "high": "High",
        "very_high": "Very High",
        "unknown": "Unknown",
        "risk_no_major": "No major allergen risk detected from the available data.",
        "risk_some": "Some allergen presence detected. Review ingredients carefully.",
        "risk_high": "Important allergen risk detected. This food may be unsafe for sensitive individuals.",
        "risk_very_high": "Strong allergen warning. Avoid this item if you have related allergies or dietary restrictions.",
        "disclaimer": "These are general food-based suggestions only and not medical advice.",
        "no_match": "No matching food product found.",
        "food_required": "Food name is required.",
        "no_image": "No image uploaded.",
        "no_image_selected": "No image selected.",
        "no_risk_calc": "No allergen risk could be calculated because no matching food entry was found.",
        "no_extra_rec": "No additional recommendation available because no matching CSV food was found.",
        "verify_manual": "Please verify the predicted food manually.",
        "prefer_labelled": "Prefer freshly prepared and clearly labeled food items.",
        "nutrition_default": "Can be included as part of a balanced diet in suitable portions.",
        "recommend_default": "Prefer balanced meal combinations and moderate portions.",
        "alt_default": "Prefer minimally processed alternatives when available.",
        "input_food_name": "Food Name Search",
        "input_image": "Image Upload"
    },
    "hi": {
        "low": "कम",
        "moderate": "मध्यम",
        "high": "उच्च",
        "very_high": "बहुत उच्च",
        "unknown": "अज्ञात",
        "risk_no_major": "उपलब्ध डेटा के आधार पर कोई बड़ा एलर्जेन जोखिम नहीं मिला।",
        "risk_some": "कुछ एलर्जेन पाए गए हैं। कृपया सामग्री ध्यान से जांचें।",
        "risk_high": "महत्वपूर्ण एलर्जेन जोखिम मिला है। संवेदनशील लोगों के लिए यह भोजन असुरक्षित हो सकता है।",
        "risk_very_high": "तेज़ एलर्जेन चेतावनी। यदि आपको संबंधित एलर्जी है तो इस भोजन से बचें।",
        "disclaimer": "ये सामान्य भोजन-संबंधी सुझाव हैं, चिकित्सीय सलाह नहीं।",
        "no_match": "मेल खाने वाला खाद्य पदार्थ नहीं मिला।",
        "food_required": "भोजन का नाम आवश्यक है।",
        "no_image": "कोई इमेज अपलोड नहीं की गई।",
        "no_image_selected": "कोई इमेज चयनित नहीं है।",
        "no_risk_calc": "कोई मेल खाने वाली एंट्री नहीं मिली, इसलिए एलर्जेन जोखिम नहीं निकाला जा सका।",
        "no_extra_rec": "CSV में मेल न मिलने के कारण अतिरिक्त सुझाव उपलब्ध नहीं हैं।",
        "verify_manual": "कृपया अनुमानित भोजन को मैन्युअल रूप से जांचें।",
        "prefer_labelled": "ताज़ा और स्पष्ट लेबल वाले खाद्य पदार्थ चुनें।",
        "nutrition_default": "उचित मात्रा में संतुलित आहार का हिस्सा बनाया जा सकता है।",
        "recommend_default": "संतुलित भोजन संयोजन और सीमित मात्रा को प्राथमिकता दें।",
        "alt_default": "जहाँ संभव हो कम प्रोसेस्ड विकल्प चुनें।",
        "input_food_name": "भोजन नाम खोज",
        "input_image": "इमेज अपलोड"
    },
    "ta": {
        "low": "குறைவு",
        "moderate": "மிதமான",
        "high": "அதிகம்",
        "very_high": "மிக அதிகம்",
        "unknown": "தெரியாது",
        "risk_no_major": "கிடைத்த தரவின் அடிப்படையில் பெரிய அலர்ஜி ஆபத்து இல்லை.",
        "risk_some": "சில அலர்ஜன்கள் கண்டறியப்பட்டுள்ளன. பொருட்களை கவனமாக சரிபார்க்கவும்.",
        "risk_high": "முக்கியமான அலர்ஜி ஆபத்து கண்டறியப்பட்டுள்ளது. சிலருக்கு இந்த உணவு பாதுகாப்பற்றதாக இருக்கலாம்.",
        "risk_very_high": "கடுமையான அலர்ஜி எச்சரிக்கை. தொடர்புடைய அலர்ஜி இருந்தால் இந்த உணவை தவிர்க்கவும்.",
        "disclaimer": "இவை பொதுவான உணவு பரிந்துரைகள் மட்டுமே; மருத்துவ ஆலோசனை அல்ல.",
        "no_match": "பொருந்தும் உணவு கிடைக்கவில்லை.",
        "food_required": "உணவின் பெயர் அவசியம்.",
        "no_image": "படம் பதிவேற்றப்படவில்லை.",
        "no_image_selected": "படம் தேர்ந்தெடுக்கப்படவில்லை.",
        "no_risk_calc": "பொருந்தும் உணவு பதிவில்லை; அதனால் அலர்ஜி ஆபத்தை கணிக்க முடியவில்லை.",
        "no_extra_rec": "பொருந்தும் CSV பதிவு இல்லாததால் கூடுதல் பரிந்துரை இல்லை.",
        "verify_manual": "கணிக்கப்பட்ட உணவை கைமுறையாக சரிபார்க்கவும்.",
        "prefer_labelled": "புதியதும் தெளிவான லேபிள் கொண்ட உணவுகளையும் தேர்வு செய்யவும்.",
        "nutrition_default": "சரியான அளவில் சமநிலையான உணவாக எடுத்துக்கொள்ளலாம்.",
        "recommend_default": "சமநிலையான உணவு சேர்க்கையும் அளவான உட்கொள்வதையும் பின்பற்றவும்.",
        "alt_default": "முடிந்தவரை குறைந்த அளவு செயலாக்கப்பட்ட மாற்றுகளைத் தேர்வு செய்யவும்.",
        "input_food_name": "உணவு பெயர் தேடல்",
        "input_image": "பட பதிவேற்றம்"
    },
    "ml": {
        "low": "കുറവ്",
        "moderate": "മിതമായ",
        "high": "ഉയർന്ന",
        "very_high": "വളരെ ഉയർന്ന",
        "unknown": "അജ്ഞാതം",
        "risk_no_major": "ലഭ്യമായ ഡാറ്റ പ്രകാരം വലിയ അലർജൻ അപകടസാധ്യത കണ്ടെത്തിയില്ല.",
        "risk_some": "ചില അലർജൻ സാന്നിധ്യം കണ്ടെത്തി. ഘടകങ്ങൾ ശ്രദ്ധാപൂർവ്വം പരിശോധിക്കുക.",
        "risk_high": "പ്രധാനപ്പെട്ട അലർജൻ അപകടസാധ്യത കണ്ടെത്തി. ചിലർക്കിത് സുരക്ഷിതമല്ലാതാകാം.",
        "risk_very_high": "ശക്തമായ അലർജൻ മുന്നറിയിപ്പ്. ബന്ധപ്പെട്ട അലർജി ഉണ്ടെങ്കിൽ ഈ ഭക്ഷണം ഒഴിവാക്കുക.",
        "disclaimer": "ഇവ പൊതുവായ ഭക്ഷണ നിർദേശങ്ങളാണ്, മെഡിക്കൽ ഉപദേശം അല്ല.",
        "no_match": "പൊരുത്തപ്പെടുന്ന ഭക്ഷണ ഇനം കണ്ടെത്തിയില്ല.",
        "food_required": "ഭക്ഷണത്തിന്റെ പേര് ആവശ്യമാണ്.",
        "no_image": "ചിത്രം അപ്‌ലോഡ് ചെയ്തിട്ടില്ല.",
        "no_image_selected": "ചിത്രം തിരഞ്ഞെടുക്കപ്പെട്ടിട്ടില്ല.",
        "no_risk_calc": "പൊരുത്തപ്പെടുന്ന ഭക്ഷണ എൻട്രി ലഭിക്കാത്തതിനാൽ അലർജൻ അപകടസാധ്യത കണക്കാക്കാനായില്ല.",
        "no_extra_rec": "പൊരുത്തപ്പെടുന്ന CSV എൻട്രി ലഭിക്കാത്തതിനാൽ അധിക നിർദേശങ്ങൾ ലഭ്യമല്ല.",
        "verify_manual": "പ്രവചിച്ച ഭക്ഷണം കൈകൊണ്ട് പരിശോധിക്കുക.",
        "prefer_labelled": "പുതുതായി തയ്യാറാക്കിയതും വ്യക്തമായി ലേബൽ ചെയ്തതുമായ ഭക്ഷണം തിരഞ്ഞെടുക്കുക.",
        "nutrition_default": "ശരിയായ അളവിൽ സമതുലിതമായ ഭക്ഷണത്തിന്റെ ഭാഗമായി ഉൾപ്പെടുത്താം.",
        "recommend_default": "സമതുലിതമായ ഭക്ഷണ കൂട്ടുകെട്ടുകളും മിതമായ അളവും തിരഞ്ഞെടുക്കുക.",
        "alt_default": "കഴിയുന്നിടത്ത് കുറഞ്ഞ പ്രോസസ്സിംഗ് ഉള്ള ഭക്ഷണം തിരഞ്ഞെടുക്കുക.",
        "input_food_name": "ഭക്ഷണ നാമ തിരച്ചിൽ",
        "input_image": "ചിത്ര അപ്‌ലോഡ്"
    },
    "es": {
        "low": "Bajo",
        "moderate": "Moderado",
        "high": "Alto",
        "very_high": "Muy Alto",
        "unknown": "Desconocido",
        "risk_no_major": "No se detectó un riesgo importante de alérgenos según los datos disponibles.",
        "risk_some": "Se detectó cierta presencia de alérgenos. Revise los ingredientes cuidadosamente.",
        "risk_high": "Se detectó un riesgo importante de alérgenos. Este alimento puede no ser seguro para personas sensibles.",
        "risk_very_high": "Fuerte advertencia de alérgenos. Evite este alimento si tiene alergias o restricciones relacionadas.",
        "disclaimer": "Estas son solo sugerencias generales relacionadas con alimentos y no constituyen consejo médico.",
        "no_match": "No se encontró un alimento coincidente.",
        "food_required": "El nombre del alimento es obligatorio.",
        "no_image": "No se subió ninguna imagen.",
        "no_image_selected": "No se seleccionó ninguna imagen.",
        "no_risk_calc": "No se pudo calcular el riesgo de alérgenos porque no se encontró una entrada de alimento coincidente.",
        "no_extra_rec": "No hay recomendaciones adicionales disponibles porque no se encontró una coincidencia en el CSV.",
        "verify_manual": "Verifique manualmente el alimento predicho.",
        "prefer_labelled": "Prefiera alimentos recién preparados y claramente etiquetados.",
        "nutrition_default": "Puede incluirse como parte de una dieta equilibrada en porciones adecuadas.",
        "recommend_default": "Prefiera combinaciones equilibradas de alimentos y porciones moderadas.",
        "alt_default": "Prefiera alternativas mínimamente procesadas cuando estén disponibles.",
        "input_food_name": "Búsqueda por Nombre de Alimento",
        "input_image": "Carga de Imagen"
    },
    "fr": {
        "low": "Faible",
        "moderate": "Modéré",
        "high": "Élevé",
        "very_high": "Très Élevé",
        "unknown": "Inconnu",
        "risk_no_major": "Aucun risque allergène majeur n’a été détecté à partir des données disponibles.",
        "risk_some": "Une certaine présence d’allergènes a été détectée. Vérifiez soigneusement les ingrédients.",
        "risk_high": "Un risque allergène important a été détecté. Cet aliment peut être dangereux pour les personnes sensibles.",
        "risk_very_high": "Alerte allergène forte. Évitez cet aliment si vous avez des allergies ou des restrictions liées.",
        "disclaimer": "Ce sont uniquement des suggestions générales liées aux aliments et non un avis médical.",
        "no_match": "Aucun aliment correspondant trouvé.",
        "food_required": "Le nom de l’aliment est requis.",
        "no_image": "Aucune image téléchargée.",
        "no_image_selected": "Aucune image sélectionnée.",
        "no_risk_calc": "Le risque allergène n’a pas pu être calculé car aucune entrée alimentaire correspondante n’a été trouvée.",
        "no_extra_rec": "Aucune recommandation supplémentaire n’est disponible car aucune correspondance CSV n’a été trouvée.",
        "verify_manual": "Veuillez vérifier manuellement l’aliment prédit.",
        "prefer_labelled": "Préférez des aliments fraîchement préparés et clairement étiquetés.",
        "nutrition_default": "Peut être inclus dans une alimentation équilibrée en portions adaptées.",
        "recommend_default": "Privilégiez des repas équilibrés et des portions modérées.",
        "alt_default": "Privilégiez des alternatives peu transformées lorsque cela est possible.",
        "input_food_name": "Recherche par Nom d’Aliment",
        "input_image": "Téléchargement d’Image"
    }
}

def tr(lang, key):
    lang = lang if lang in TRANSLATIONS else "en"
    return TRANSLATIONS[lang].get(key, TRANSLATIONS["en"].get(key, key))

def normalize_text(text):
    if pd.isna(text):
        return ""
    text = str(text).strip().lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()

df["Food Product Normalized"] = df["Food Product"].apply(normalize_text)

if os.path.exists(TRAIN_DIR):
    class_names = sorted([
        folder for folder in os.listdir(TRAIN_DIR)
        if os.path.isdir(os.path.join(TRAIN_DIR, folder))
    ])
else:
    class_names = sorted(df["Food Product"].dropna().astype(str).unique().tolist())

def contains_any(text, keywords):
    text = normalize_text(text)
    return any(k in text for k in keywords)

def split_allergens(allergen_text):
    if pd.isna(allergen_text) or str(allergen_text).strip() == "":
        return []
    parts = re.split(r"[,;/|]", str(allergen_text).lower())
    return [p.strip() for p in parts if p.strip()]

def build_ingredient_text_from_row(row):
    parts = [
        str(row.get("Main Ingredient", "")),
        str(row.get("Sweetener", "")),
        str(row.get("Fat/Oil", "")),
        str(row.get("Seasoning", ""))
    ]
    clean_parts = []
    for p in parts:
        p = str(p).strip()
        if p and p.lower() != "nan":
            clean_parts.append(p)
    return ", ".join(clean_parts)

def lookup_food_info(food_label):
    food_norm = normalize_text(food_label)
    if not food_norm:
        return None

    exact_matches = df[df["Food Product Normalized"] == food_norm]
    if not exact_matches.empty:
        return exact_matches.iloc[0]

    loose_matches = df[df["Food Product Normalized"].str.contains(food_norm, na=False)]
    if not loose_matches.empty:
        return loose_matches.iloc[0]

    reverse_loose = df[df["Food Product Normalized"].apply(
        lambda x: food_norm in x if isinstance(x, str) else False
    )]
    if not reverse_loose.empty:
        return reverse_loose.iloc[0]

    return None

def preprocess_image(file_obj):
    img = Image.open(file_obj).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img).astype("float32")
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def get_top3_predictions(preds):
    top3_idx = np.argsort(preds)[::-1][:3]
    top3 = []
    for i in top3_idx:
        name = class_names[i] if i < len(class_names) else f"Class_{i}"
        top3.append({
            "name": name,
            "score": round(float(preds[i]), 6)
        })
    return top3

def generate_nutritional_recommendation(food_name, allergens="", ingredients="", user_preferences=None, lang="en"):
    if user_preferences is None:
        user_preferences = default_user_preferences.copy()

    food = normalize_text(food_name)
    allergens_list = split_allergens(allergens)
    allergens_text = " ".join(allergens_list)
    ingredients_text = normalize_text(ingredients)

    recommendation = {
        "nutrition_note": [],
        "recommendations": [],
        "alternatives": [],
        "caution_level": tr(lang, "low"),
        "disclaimer": tr(lang, "disclaimer")
    }

    caution_score = 0

    if contains_any(food, FOOD_RULES["sweet_baked"]):
        recommendation["nutrition_note"].append("This item may be high in sugar and is better consumed occasionally.")
        recommendation["recommendations"].append("Prefer smaller portions and avoid frequent intake.")
        recommendation["alternatives"].append("Try lower-sugar or homemade alternatives.")
        caution_score += 2

    if contains_any(food, FOOD_RULES["fried"]):
        recommendation["nutrition_note"].append("This item may be high in fat due to frying.")
        recommendation["recommendations"].append("Choose baked, roasted, or less oily alternatives when possible.")
        recommendation["alternatives"].append("Try air-fried or lightly cooked alternatives.")
        caution_score += 2

    if contains_any(food, FOOD_RULES["pizza"]):
        recommendation["nutrition_note"].append("This item may contain refined flour, cheese, and processed toppings.")
        recommendation["recommendations"].append("Prefer more vegetables and moderate cheese.")
        recommendation["alternatives"].append("Try a whole-wheat or homemade version.")
        caution_score += 2

    if contains_any(food, FOOD_RULES["burger"]):
        recommendation["nutrition_note"].append("This item may be high in refined carbs, fats, and sauces.")
        recommendation["recommendations"].append("Prefer grilled fillings and more vegetables.")
        recommendation["alternatives"].append("Try grilled sandwiches or whole-wheat buns.")
        caution_score += 2

    if contains_any(food, FOOD_RULES["drink"]):
        recommendation["nutrition_note"].append("Check sugar level if consumed regularly.")
        recommendation["recommendations"].append("Prefer unsweetened or lower-sugar beverage options.")

    if contains_any(food, FOOD_RULES["rice_based"]):
        recommendation["nutrition_note"].append("Pair with vegetables or protein for a more balanced meal.")

    if contains_any(food, FOOD_RULES["protein_food"]):
        recommendation["nutrition_note"].append("This item may provide useful protein depending on preparation.")

    if contains_any(ingredients_text, SUGAR_WORDS):
        recommendation["nutrition_note"].append("Added sugar appears to be present in the ingredient profile.")
        caution_score += 1

    if contains_any(ingredients_text, FAT_WORDS):
        recommendation["nutrition_note"].append("Fat-rich ingredients appear to be present.")
        caution_score += 1

    if contains_any(ingredients_text, REFINED_WORDS):
        recommendation["nutrition_note"].append("Refined flour or processed carbohydrates may be present.")
        caution_score += 1

    if contains_any(ingredients_text, PROTEIN_WORDS):
        recommendation["nutrition_note"].append("Some protein-contributing ingredients are present.")

    if contains_any(ingredients_text, FIBER_WORDS):
        recommendation["nutrition_note"].append("Some fiber-supporting ingredients are present.")

    if "dairy" in allergens_text or "milk" in allergens_text:
        recommendation["recommendations"].append("Avoid if dairy needs to be restricted.")
        recommendation["alternatives"].append("Consider dairy-free alternatives like oat or soy-based options.")
        caution_score += 2

    if "wheat" in allergens_text or "gluten" in allergens_text:
        recommendation["recommendations"].append("Avoid if wheat or gluten needs to be restricted.")
        recommendation["alternatives"].append("Consider rice-, millet-, or oat-based alternatives.")
        caution_score += 2

    if "nut" in allergens_text or "almond" in allergens_text or "peanut" in allergens_text or "cashew" in allergens_text:
        recommendation["recommendations"].append("Avoid if nut ingredients need to be restricted.")
        recommendation["alternatives"].append("Choose nut-free alternatives where possible.")
        caution_score += 2

    if "egg" in allergens_text:
        recommendation["recommendations"].append("Avoid if egg needs to be restricted.")
        recommendation["alternatives"].append("Try egg-free alternatives.")
        caution_score += 1

    if user_preferences.get("low_sugar") and (
        contains_any(ingredients_text, SUGAR_WORDS) or contains_any(food, FOOD_RULES["sweet_baked"])
    ):
        recommendation["recommendations"].append("This may not be ideal for a low-sugar preference.")
        recommendation["alternatives"].append("Choose less sweet or unsweetened alternatives.")
        caution_score += 1

    if user_preferences.get("low_fat") and (
        contains_any(ingredients_text, FAT_WORDS) or contains_any(food, FOOD_RULES["fried"])
    ):
        recommendation["recommendations"].append("This may not be ideal for a low-fat preference.")
        recommendation["alternatives"].append("Prefer baked or lower-fat alternatives.")
        caution_score += 1

    if user_preferences.get("high_protein") and not (
        contains_any(ingredients_text, PROTEIN_WORDS) or contains_any(food, FOOD_RULES["protein_food"])
    ):
        recommendation["recommendations"].append("This may not be a strong high-protein choice.")
        recommendation["alternatives"].append("Pair it with dal, paneer, beans, tofu, or other protein-rich foods.")

    if user_preferences.get("dairy_free") and ("dairy" in allergens_text or "milk" in allergens_text):
        recommendation["recommendations"].append("This may not suit a dairy-free preference.")

    if user_preferences.get("gluten_free") and ("wheat" in allergens_text or "gluten" in allergens_text):
        recommendation["recommendations"].append("This may not suit a gluten-free preference.")

    if user_preferences.get("nut_free") and (
        "nut" in allergens_text or "almond" in allergens_text or "peanut" in allergens_text or "cashew" in allergens_text
    ):
        recommendation["recommendations"].append("This may not suit a nut-free preference.")

    if caution_score >= 5:
        recommendation["caution_level"] = tr(lang, "high")
    elif caution_score >= 3:
        recommendation["caution_level"] = tr(lang, "moderate")
    else:
        recommendation["caution_level"] = tr(lang, "low")

    recommendation["nutrition_note"] = list(dict.fromkeys(recommendation["nutrition_note"]))
    recommendation["recommendations"] = list(dict.fromkeys(recommendation["recommendations"]))
    recommendation["alternatives"] = list(dict.fromkeys(recommendation["alternatives"]))

    if not recommendation["nutrition_note"]:
        recommendation["nutrition_note"].append(tr(lang, "nutrition_default"))
    if not recommendation["recommendations"]:
        recommendation["recommendations"].append(tr(lang, "recommend_default"))
    if not recommendation["alternatives"]:
        recommendation["alternatives"].append(tr(lang, "alt_default"))

    return recommendation

def calculate_allergen_risk(allergens="", user_preferences=None, lang="en"):
    if user_preferences is None:
        user_preferences = default_user_preferences.copy()

    allergens_list = split_allergens(allergens)
    allergen_text = " ".join(allergens_list)

    risk_score = 0
    found_allergens = []

    if "dairy" in allergen_text or "milk" in allergen_text:
        risk_score += 2
        found_allergens.append("Dairy")

    if "wheat" in allergen_text or "gluten" in allergen_text:
        risk_score += 2
        found_allergens.append("Gluten/Wheat")

    if "egg" in allergen_text:
        risk_score += 2
        found_allergens.append("Egg")

    if "soy" in allergen_text:
        risk_score += 2
        found_allergens.append("Soy")

    if any(x in allergen_text for x in ["nut", "almond", "peanut", "cashew"]):
        risk_score += 3
        found_allergens.append("Nuts")

    if len(found_allergens) > 1:
        risk_score += (len(found_allergens) - 1)

    if user_preferences.get("dairy_free") and ("dairy" in allergen_text or "milk" in allergen_text):
        risk_score += 3

    if user_preferences.get("gluten_free") and ("wheat" in allergen_text or "gluten" in allergen_text):
        risk_score += 3

    if user_preferences.get("nut_free") and any(x in allergen_text for x in ["nut", "almond", "peanut", "cashew"]):
        risk_score += 4

    if risk_score == 0:
        risk_level = tr(lang, "low")
        risk_message = tr(lang, "risk_no_major")
    elif risk_score <= 3:
        risk_level = tr(lang, "moderate")
        risk_message = tr(lang, "risk_some")
    elif risk_score <= 6:
        risk_level = tr(lang, "high")
        risk_message = tr(lang, "risk_high")
    else:
        risk_level = tr(lang, "very_high")
        risk_message = tr(lang, "risk_very_high")

    return {
        "risk_score": risk_score,
        "risk_level": risk_level,
        "risk_message": risk_message,
        "found_allergens": found_allergens
    }

def parse_preferences_from_request(payload):
    prefs = default_user_preferences.copy()

    if not payload:
        return prefs

    for key in prefs.keys():
        value = payload.get(key, False)
        if isinstance(value, str):
            prefs[key] = value.lower() in ["true", "1", "yes", "on"]
        else:
            prefs[key] = bool(value)

    return prefs

def row_to_response_dict(matched_row):
    if matched_row is None:
        return {
            "food_product": "",
            "prediction": "",
            "allergens": "",
            "main_ingredient": "",
            "sweetener": "",
            "fat_oil": "",
            "seasoning": ""
        }

    return {
        "food_product": str(matched_row.get("Food Product", "")),
        "prediction": str(matched_row.get("Prediction", "")),
        "allergens": str(matched_row.get("Allergens", "")),
        "main_ingredient": str(matched_row.get("Main Ingredient", "")),
        "sweetener": str(matched_row.get("Sweetener", "")),
        "fat_oil": str(matched_row.get("Fat/Oil", "")),
        "seasoning": str(matched_row.get("Seasoning", ""))
    }

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict-name", methods=["POST"])
def predict_name():
    try:
        data = request.get_json(silent=True) or {}
        food_name = str(data.get("food_name", "")).strip()
        lang = data.get("lang", "en")

        if not food_name:
            return jsonify({"error": tr(lang, "food_required")}), 400

        user_preferences = parse_preferences_from_request(data)
        matched_row = lookup_food_info(food_name)

        if matched_row is None:
            return jsonify({"error": tr(lang, "no_match")}), 404

        ingredient_text = build_ingredient_text_from_row(matched_row)

        recommendation = generate_nutritional_recommendation(
            food_name=matched_row.get("Food Product", food_name),
            allergens=matched_row.get("Allergens", ""),
            ingredients=ingredient_text,
            user_preferences=user_preferences,
            lang=lang
        )

        allergen_risk = calculate_allergen_risk(
            allergens=matched_row.get("Allergens", ""),
            user_preferences=user_preferences,
            lang=lang
        )

        response = {
            "input_mode": tr(lang, "input_food_name"),
            "predicted_food": str(matched_row.get("Food Product", food_name)),
            "confidence": 1.0,
            "top3": [{"name": str(matched_row.get("Food Product", food_name)), "score": 1.0}],
            **row_to_response_dict(matched_row),
            "recommendation": recommendation,
            "allergen_risk": allergen_risk,
            "lang": lang
        }

        return jsonify(response)

    except Exception as e:
        traceback.print_exc()
        return jsonify({
            "error": "Server error",
            "details": str(e)
        }), 500

@app.route("/predict-image", methods=["POST"])
def predict_image():
    try:
        if "image" not in request.files:
            return jsonify({"error": tr("en", "no_image")}), 400

        file = request.files["image"]
        if file.filename == "":
            return jsonify({"error": tr("en", "no_image_selected")}), 400

        lang = request.form.get("lang", "en")
        user_preferences = parse_preferences_from_request(request.form)

        img_array = preprocess_image(file)
        preds = model.predict(img_array, verbose=0)[0]
        pred_index = int(np.argmax(preds))
        confidence = float(preds[pred_index])

        pred_label = class_names[pred_index] if pred_index < len(class_names) else "Unknown"
        top3 = get_top3_predictions(preds)
        matched_row = lookup_food_info(pred_label)

        if matched_row is not None:
            ingredient_text = build_ingredient_text_from_row(matched_row)

            recommendation = generate_nutritional_recommendation(
                food_name=matched_row.get("Food Product", pred_label),
                allergens=matched_row.get("Allergens", ""),
                ingredients=ingredient_text,
                user_preferences=user_preferences,
                lang=lang
            )

            allergen_risk = calculate_allergen_risk(
                allergens=matched_row.get("Allergens", ""),
                user_preferences=user_preferences,
                lang=lang
            )
        else:
            recommendation = {
                "nutrition_note": [tr(lang, "no_extra_rec")],
                "recommendations": [tr(lang, "verify_manual")],
                "alternatives": [tr(lang, "prefer_labelled")],
                "caution_level": tr(lang, "unknown"),
                "disclaimer": tr(lang, "disclaimer")
            }

            allergen_risk = {
                "risk_score": 0,
                "risk_level": tr(lang, "unknown"),
                "risk_message": tr(lang, "no_risk_calc"),
                "found_allergens": []
            }

        response = {
            "input_mode": tr(lang, "input_image"),
            "predicted_food": pred_label,
            "confidence": round(confidence, 6),
            "top3": top3,
            **row_to_response_dict(matched_row),
            "recommendation": recommendation,
            "allergen_risk": allergen_risk,
            "lang": lang
        }

        return jsonify(response)

    except Exception as e:
        traceback.print_exc()
        return jsonify({
            "error": "Server error",
            "details": str(e)
        }), 500

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": True,
        "csv_loaded": True,
        "num_classes": len(class_names),
        "num_rows": int(len(df))
    })

if __name__ == "__main__":
    app.run(debug=True)