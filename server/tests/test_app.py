import io
from unittest.mock import patch

import pytest
from PIL import Image

from database import create_app, db
from llm import LLMError
from routes import init_routes


@pytest.fixture
def client():
    app = create_app("testing")
    init_routes(app)
    with app.test_client() as c:
        yield c


def register(c, **over):
    data = {"username": "testuser", "email": "testuser@gmail.com", "password": "testpassword", **over}
    return c.post("/register", json=data)


def login(c, password="testpassword"):
    return c.post("/login", json={"email": "testuser@gmail.com", "password": password})


def png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(buf, "PNG")
    buf.seek(0)
    return buf


# --- auth ---
def test_register_success(client):
    r = register(client)
    assert r.status_code == 200
    assert "Usuario registrado exitosamente" in r.get_json()["message"]


def test_register_duplicates(client):
    register(client)
    assert register(client, email="otro@gmail.com").status_code == 400
    assert register(client, username="otro").status_code == 400


@pytest.mark.parametrize("over", [{"username": "ab"}, {"email": "no-email"}, {"password": "123"}])
def test_register_validation(client, over):
    assert register(client, **over).status_code == 400


def test_register_without_body(client):
    assert client.post("/register").status_code == 400


def test_password_is_hashed(client):
    from database.models import Users

    register(client)
    with client.application.app_context():
        assert Users.query.first().password != "testpassword"


def test_login_ok_and_session(client):
    register(client)
    assert login(client).status_code == 200
    assert client.get("/check_session").get_json() == {"logged_in": True}


def test_login_generic_error(client):
    register(client)
    a = client.post("/login", json={"email": "nadie@gmail.com", "password": "x"})
    b = login(client, "mala-clave")
    assert a.status_code == b.status_code == 401
    assert a.get_json() == b.get_json()


def test_logout(client):
    register(client)
    login(client)
    assert client.post("/logout").status_code == 200
    assert client.get("/check_session").get_json() == {"logged_in": False}


# --- recetas ---
RECIPE = "Titulo: Tortilla\nIngredientes: huevo, papa\nPreparación: batir\nConsejos: sal"


def test_recipes_require_login(client):
    assert client.post("/guardar_receta", json={"response": RECIPE}).status_code == 401
    assert client.get("/get_recipes").status_code == 401
    assert client.get("/count-recetas").status_code == 401


def test_save_list_count_export(client):
    register(client)
    login(client)
    assert client.get("/get_recipes").status_code == 404
    assert client.post("/guardar_receta", json={"response": RECIPE}).status_code == 200
    assert client.get("/count-recetas").get_json() == {"count": 1}
    recetas = client.get("/get_recipes").get_json()["recetas"]
    assert recetas[0]["titulo"] == "Tortilla"
    pdf = client.get("/export_recetas")
    assert pdf.status_code == 200 and pdf.data.startswith(b"%PDF")
    one = client.post("/guardar_y_descargar_receta", json={"response": RECIPE})
    assert one.data.startswith(b"%PDF")
    assert client.get("/count-recetas").get_json() == {"count": 1}  # descargar no guarda


def test_save_rejects_empty(client):
    register(client)
    login(client)
    assert client.post("/guardar_receta", json={}).status_code == 400


# --- IA ---
def test_ingredients_from_text(client):
    r = client.post("/ingredientes_detectados", data={"text": "papa, Papa , huevo"})
    assert r.get_json()["response"] == ["papa", "huevo"]


def test_ingredients_from_image(client):
    with patch("utils.helpers.get_ingredients_from_image", return_value=["tomate"]):
        r = client.post(
            "/ingredientes_detectados",
            data={"images": (png_bytes(), "a.png"), "text": "sal"},
            content_type="multipart/form-data",
        )
    assert r.get_json()["response"] == ["tomate", "sal"]


def test_invalid_image(client):
    r = client.post(
        "/ingredientes_detectados",
        data={"images": (io.BytesIO(b"no soy imagen"), "a.png")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 400


def test_recipe_generation(client):
    with patch("routes.ai.chat", return_value=RECIPE) as m:
        r = client.post("/consulta_ollama", json={"ingredients": ["huevo", "papa"], "use_rag": True})
    assert r.get_json()["response"] == RECIPE
    assert "huevo" in m.call_args[0][0]


def test_recipe_llm_failure_is_clean(client):
    with patch("routes.ai.chat", side_effect=LLMError("fallo")):
        r = client.post("/consulta_ollama", json={"ingredients": ["huevo"]})
    assert r.status_code == 503 and r.get_json() == {"error": "fallo"}


def test_recipe_without_ingredients(client):
    assert "error" in client.post("/consulta_ollama", json={"ingredients": []}).get_json()


# --- detector ONNX real ---
def test_onnx_detector_runs():
    from utils.helpers import ORDER, get_ingredients_from_image, _load

    result = get_ingredients_from_image(Image.new("RGB", (64, 48), "green"))
    assert isinstance(result, list)
    labels = _load()["labels"]
    assert set(labels) == set(ORDER)
    assert all(i in sum(labels.values(), []) for i in result)


# --- cliente LLM ---
def test_llm_falls_back_on_429_and_empty(monkeypatch):
    import json

    import llm

    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setenv("OPENROUTER_MODEL", "a")
    monkeypatch.setenv("OPENROUTER_FALLBACK_MODEL", "b,c")
    ok = json.dumps({"choices": [{"message": {"content": "Titulo: X"}}]})
    empty = json.dumps({"choices": [{"message": {"content": None}}]})
    calls = []

    def fake_post(headers, payload, deadline):
        calls.append(payload["model"])
        return {"a": (429, "{}"), "b": (200, empty), "c": (200, ok)}[payload["model"]]

    monkeypatch.setattr(llm, "_post", fake_post)
    assert llm.chat("hola") == "Titulo: X"
    assert calls == ["a", "b", "c"]


def test_llm_all_fail(monkeypatch):
    import llm

    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(llm, "_post", lambda *a: (429, "{}"))
    with pytest.raises(LLMError):
        llm.chat("hola")
