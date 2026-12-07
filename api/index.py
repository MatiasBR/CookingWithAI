"""Entrada serverless de Vercel: expone la app Flask de server/ bajo /api."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "server"))

from app import app as flask_app  # noqa: E402


class StripApiPrefix:
    """Vercel conserva la URL original (/api/login); Flask define rutas sin prefijo."""

    def __init__(self, wsgi):
        self.wsgi = wsgi

    def __call__(self, environ, start_response):
        path = environ.get("PATH_INFO", "")
        if path == "/api" or path.startswith("/api/"):
            environ["PATH_INFO"] = path[4:] or "/"
        return self.wsgi(environ, start_response)


app = StripApiPrefix(flask_app)
