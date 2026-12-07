import logging
import os

from flask import jsonify

from database import create_app
from routes import init_routes

logging.basicConfig(level=logging.INFO)
app = create_app(os.getenv("FLASK_CONFIG") or "default")
init_routes(app)


@app.errorhandler(404)
def not_found(_):
    return jsonify({"error": "No encontrado"}), 404


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "Las imágenes son demasiado grandes (máx. 16 MB)"}), 413


@app.errorhandler(500)
def server_error(_):
    return jsonify({"error": "Error interno del servidor"}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", 5001)))
