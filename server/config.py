import os

from dotenv import load_dotenv

load_dotenv()

basedir = os.path.abspath(os.path.dirname(__file__))


def _db_uri():
    url = os.environ.get("DATABASE_URL") or os.environ.get("POSTGRES_URL")
    if url:
        # SQLAlchemy 2 + psycopg3
        for old in ("postgres://", "postgresql://"):
            if url.startswith(old):
                url = "postgresql+psycopg://" + url[len(old):]
        return url
    if os.environ.get("VERCEL"):  # FS de solo lectura: SQLite efimera hasta configurar DATABASE_URL
        return "sqlite:////tmp/database.db"
    return "sqlite:///" + os.path.join(basedir, "database", "database.db")


class Config:
    TESTING = False
    DEBUG = False
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"  # front y API comparten dominio en Vercel (/api)
    SESSION_COOKIE_SECURE = bool(os.environ.get("VERCEL"))
    SQLALCHEMY_ENGINE_OPTIONS = {"pool_pre_ping": True}

    @staticmethod
    def init_app(app):
        pass


class DevelopmentConfig(Config):
    DEBUG = os.environ.get("FLASK_DEBUG") == "1"

    SQLALCHEMY_DATABASE_URI = _db_uri()


class TestingConfig(Config):
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    TESTING = True
    SQLALCHEMY_ENGINE_OPTIONS = {}
    SESSION_COOKIE_SECURE = False


config = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "default": DevelopmentConfig,
}
