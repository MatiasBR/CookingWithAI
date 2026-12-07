import os

from flask import Flask
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy

from config import config

db = SQLAlchemy(session_options={"expire_on_commit": False})


def create_app(config_name="development"):
    app = Flask(__name__)
    app.config.from_object(config[config_name])
    config[config_name].init_app(app)

    secret = os.getenv("SECRET_KEY")
    if not secret:
        if config_name == "testing" or app.config["TESTING"]:
            secret = "test-secret"
        elif os.getenv("VERCEL"):
            raise RuntimeError("SECRET_KEY es obligatoria en produccion")
        else:
            secret = os.urandom(32).hex()  # solo desarrollo local: sesiones no persisten entre reinicios
    app.secret_key = secret

    origins = [o.strip() for o in (os.getenv("URL_REACT") or "http://localhost:5173").split(",") if o.strip()]
    CORS(app, origins=origins, supports_credentials=True)

    db.init_app(app)
    with app.app_context():
        db.create_all()
    return app
