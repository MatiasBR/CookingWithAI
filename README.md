# 🍰 Cooking With AI — v2

> **Sacale una foto a tu heladera y recibí una receta.**
> Esta es mi nueva versión de Cooking With AI, rehecha de punta a punta y publicada para que la pruebes.

### 👉 **[Probala acá: cooking-with-ai.vercel.app](https://cooking-with-ai.vercel.app)**

> ℹ️ Usa modelos de IA gratuitos, así que la primera receta puede tardar unos segundos (hasta ~20 s) o pedirte reintentar si el proveedor está saturado.

---

## ✨ Qué hace
1. **Subí fotos** de tus ingredientes (o escribilos a mano).
2. **Detecta** los ingredientes con un modelo de visión propio (verduras, frutas y carnes).
3. **Elegís** cuáles usar; podés pedir **solo recetas argentinas**.
4. **Te genera la receta** (título, ingredientes, preparación y consejos), que podés **guardar en tu recetario**, hojear en un **libro interactivo** y **descargar en PDF**.

Funciona en celular y escritorio, con cuentas de usuario y recetario personal.

## 🆕 Qué cambió respecto a la v1
La v1 (release 0.8) corría solo en una notebook: TensorFlow + 75 MB de modelos + Ollama local. En esta versión:

| | v1 | **v2** |
|---|---|---|
| Detección de ingredientes | 4 modelos Keras, TensorFlow | **1 modelo ONNX de 22 MB** (backbone compartido), ~4 ms por imagen, mismas predicciones (diferencia ≈ 1e-6) |
| Generación de recetas | Gemma2 vía Ollama local | **LLM gratuito vía OpenRouter**, con cadena de modelos de respaldo y límite de tiempo |
| Infraestructura | Solo local | **Online en Vercel** (frontend estático + API serverless en Python) |
| Frontend | Un componente de 557 líneas | Componentes y hooks, diseño responsive, accesible (modales, foco, teclado) |
| Seguridad | Clave por defecto, `debug=True`, sin validación | Validación de entradas, errores genéricos, CORS restringido, sesión por cookie firmada |
| Calidad | 1 archivo de tests | 20 tests de backend + lint y build del cliente |

## 🧱 Cómo está hecho
```
Navegador (React + Vite)
   │  /api/*
   ▼
Función serverless (Flask)
   ├─ ONNX Runtime ........ detecta ingredientes en fotos
   ├─ OpenRouter .......... genera la receta (modelos :free con respaldo)
   └─ SQLAlchemy .......... usuarios y recetario (Postgres)
```
- **Frontend:** React 18, Vite, CSS Modules.
- **Backend:** Flask, SQLAlchemy, fpdf2 (PDF), bcrypt.
- **IA:** MobileNetV2 entrenado por el equipo exportado a ONNX + LLM por API.
- **Deploy:** Vercel.

## 👥 Equipo (proyecto universitario original)
Bavera, Guillermo · **Bricco, Matias** · Conti, Bruno · Gonzalez, Juan Cruz · Mezzano, Joaquin · Vollenweider, Erich

La v2 (rediseño, migración a ONNX/OpenRouter, deploy y frontend) es obra de **Matias Bricco**. La versión original queda en el commit `fc92531` (Release 0.8).

---

## 🛠️ Correrlo localmente (opcional)
```bash
# Backend
cd server && python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp ../.env.example .env      # completar OPENROUTER_API_KEY (gratis en openrouter.ai/keys) y SECRET_KEY
python app.py                # http://127.0.0.1:5001

# Frontend (otra terminal)
cd client && npm install
echo "VITE_API_URL=http://localhost:5001" > .env && npm run dev
```
Tests: `cd server && pytest tests` · `cd client && npm run lint && npm run build`.
