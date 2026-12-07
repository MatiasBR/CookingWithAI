from flask import Blueprint, jsonify, request
from PIL import Image, UnidentifiedImageError

from llm import LLMError, chat
from recipe_prompt import SYSTEM, build_prompt
from utils import helpers

ai_bp = Blueprint("ai", __name__)

MAX_IMAGES = 6
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "GIF", "BMP"}
MAX_INGREDIENTS = 40


def _clean(items):
    seen, out = set(), []
    for i in items:
        i = str(i).strip()[:60]
        if i and i.lower() not in seen:
            seen.add(i.lower())
            out.append(i)
    return out[:MAX_INGREDIENTS]


@ai_bp.route("/")
def index():
    return "App activo"


@ai_bp.route("/ingredientes_detectados", methods=["POST"])
def detectar_ingredientes():
    text = request.form.get("text", "")
    images = request.files.getlist("images")[:MAX_IMAGES]
    found = []

    for file in images:
        try:
            image = Image.open(file)
            if image.format not in ALLOWED_FORMATS:
                return jsonify({"error": "Formato de imagen no soportado"}), 400
            image.load()
        except (UnidentifiedImageError, OSError):
            return jsonify({"error": "Una de las imágenes no es válida"}), 400
        found += helpers.get_ingredients_from_image(image)

    if images and not found and not text.strip():
        return jsonify({"error": "No se detectaron ingredientes en las imágenes."}), 200

    found += text.split(",")
    found = _clean(found)
    if not found:
        return jsonify({"error": "No se recibieron ingredientes ni en texto ni en imágenes."}), 200
    return jsonify({"response": found})


@ai_bp.route("/consulta_ollama", methods=["POST"])
def generar_receta():
    data = request.get_json(silent=True) or {}
    ingredients = data.get("ingredients")
    if not isinstance(ingredients, list):
        ingredients = []
    ingredients = _clean(ingredients)
    if not ingredients:
        return jsonify({"error": "No se recibieron ingredientes."}), 200
    try:
        text = chat(build_prompt(ingredients, bool(data.get("use_rag"))), system=SYSTEM)
    except LLMError as e:
        return jsonify({"error": str(e)}), 503
    return jsonify({"response": text})
