import re

from flask import Blueprint, jsonify, request, session
from flask_bcrypt import Bcrypt

from database import db
from database.models import Users

login_register_bp = Blueprint("login_register", __name__)
bcrypt = Bcrypt()

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _json():
    return request.get_json(silent=True) or {}


@login_register_bp.route("/register", methods=["POST"])
def register():
    data = _json()
    username = (data.get("username") or "").strip()
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""

    if not (3 <= len(username) <= 50):
        return jsonify({"message": "El usuario debe tener entre 3 y 50 caracteres"}), 400
    if not EMAIL_RE.match(email) or len(email) > 100:
        return jsonify({"message": "Correo electronico invalido"}), 400
    if not (6 <= len(password) <= 128):
        return jsonify({"message": "La contraseña debe tener entre 6 y 128 caracteres"}), 400

    if Users.query.filter_by(username=username).first():
        return jsonify({"message": "El nombre de usuario ya existe"}), 400
    if Users.query.filter_by(email=email).first():
        return jsonify({"message": "El correo electronico ya esta registrado"}), 400

    user = Users(username=username, email=email, password=bcrypt.generate_password_hash(password).decode("utf-8"))
    db.session.add(user)
    db.session.commit()
    return jsonify({"message": "Usuario registrado exitosamente"}), 200


@login_register_bp.route("/login", methods=["POST"])
def login():
    data = _json()
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""

    user = Users.query.filter_by(email=email).first()
    if user is None or not bcrypt.check_password_hash(user.password, password):
        return jsonify({"message": "Las credenciales no coinciden"}), 401

    session.clear()
    session["logged_in"] = True
    session["user_id"] = user.id
    return jsonify({"message": "Inicio de sesion exitoso"}), 200


@login_register_bp.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return jsonify({"message": "Cierre de sesion exitoso"}), 200


@login_register_bp.route("/check_session", methods=["GET"])
def check_session():
    if session.get("logged_in") and db.session.get(Users, session.get("user_id")):
        return jsonify({"logged_in": True}), 200
    session.clear()
    return jsonify({"logged_in": False}), 200
