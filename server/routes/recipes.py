from flask import Blueprint, jsonify, request, session

from database import db
from database.models import Recetas, Users
from utils.text import parse_receta

recipes_bp = Blueprint("recipes", __name__)


def current_user():
    if not session.get("logged_in"):
        return None
    return db.session.get(Users, session.get("user_id"))


def save_recipe(user, text):
    titulo = parse_receta(text)
    if not titulo:
        return None
    receta = Recetas(titulo=titulo, descripcion=text, user_id=user.id)
    db.session.add(receta)
    db.session.commit()
    return receta


@recipes_bp.route("/guardar_receta", methods=["POST"])
def guardar_receta():
    text = (request.get_json(silent=True) or {}).get("response")
    if not text or not isinstance(text, str) or len(text) > 20000:
        return jsonify({"error": "No se recibió ninguna receta para guardar"}), 400
    user = current_user()
    if not user:
        return jsonify({"error": "Usuario no está logueado"}), 401
    if not save_recipe(user, text):
        return jsonify({"error": "No se pudo extraer el título de la receta"}), 400
    return jsonify({"message": "Receta guardada exitosamente"}), 200


@recipes_bp.route("/get_recipes", methods=["GET"])
def get_recipes():
    user = current_user()
    if not user:
        return jsonify({"error": "No hay usuario logeado"}), 401
    recetas = Recetas.query.filter_by(user_id=user.id).order_by(Recetas.id).all()
    if not recetas:
        return jsonify({"error": "El usuario no tiene recetas guardadas"}), 404
    return jsonify({
        "message": "Recetas obtenidas correctamente",
        "recetas": [{"id": r.id, "titulo": r.titulo, "descripcion": r.descripcion} for r in recetas],
    }), 200


@recipes_bp.route("/count-recetas", methods=["GET"])
def count_recetas():
    user = current_user()
    if not user:
        return jsonify({"error": "Usuario no está logueado"}), 401
    return jsonify({"count": Recetas.query.filter_by(user_id=user.id).count()})
