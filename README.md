# 🍰 **Cooking With AI** 

> 🚧 **Proyecto en desarrollo**  
> Este proyecto **NO** está finalizado en su totalidad. ¡Mantente al tanto para futuras actualizaciones y mejoras! 

---

## 👥 **Equipo de desarrollo**
- **Bavera, Guillermo**
- **Bricco, Matias**
- **Conti, Bruno**
- **Gonzalez, Juan Cruz**
- **Mezzano, Joaquin**
- **Vollenweider, Erich**

---

## 📖 **Descripción**
Cooking With AI utiliza **inteligencia artificial** para analizar imágenes de ingredientes alimenticios, identificarlos y generar recetas basadas en ellos. A través del procesamiento de imágenes y modelos de lenguaje, el sistema puede reconocer ingredientes en una foto y sugerir recetas que los incluyan. ¡Así, puedes crear platos deliciosos y adaptados a los ingredientes que ya tienes en casa! 🥕🍅🍲

## 💡 **Motivación**
Este proyecto surge de la necesidad de:
- **Facilitar la planificación de comidas**
- **Reducir el desperdicio alimentario**  

Muchas personas tienen ingredientes en casa, pero no siempre saben cómo combinarlos. Esta aplicación simplifica la creación de recetas, promoviendo una alimentación creativa y evitando que los alimentos se desperdicien. ♻️

## 🎯 **Objetivo**
El objetivo de Cooking With AI es desarrollar una aplicación que permita a los usuarios:
- **Obtener sugerencias de recetas** a partir de los ingredientes detectados en imágenes
- **Aprovechar técnicas de IA** como el reconocimiento de imágenes para ofrecer soluciones prácticas

## 🔧 **Tecnologías utilizadas**
- [React](https://es.react.dev/) + [Vite](https://vite.dev/) ⚛️
- [Flask](https://flask.palletsprojects.com/en/stable/) 🌐 + SQLAlchemy (SQLite local / Postgres en producción)
- [ONNX Runtime](https://onnxruntime.ai) 🧠 — detección de ingredientes (MobileNetV2, 22 MB)
- [OpenRouter](https://openrouter.ai) — generación de recetas con un modelo gratuito (`:free`)
- [Vercel](https://vercel.com) — deploy (frontend estático + función Python)

---

## 🚀 **Instalación local**
Requisitos: Node 18+ y Python 3.10+.

```bash
# Backend
cd server
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp ../.env.example .env        # completar OPENROUTER_API_KEY y SECRET_KEY
python app.py                  # http://127.0.0.1:5000

# Frontend (otra terminal)
cd client
npm install
echo "VITE_API_URL=http://localhost:5000" > .env
npm run dev                    # http://localhost:5173
```

La API key gratuita de OpenRouter se crea en https://openrouter.ai/keys.

## ☁️ **Deploy en Vercel**
1. `vercel link` en la raíz del repo.
2. Cargar variables (`vercel env add NOMBRE production`): `SECRET_KEY`, `OPENROUTER_API_KEY`, `DATABASE_URL` (Postgres, p. ej. Neon desde el Marketplace) y `VITE_API_URL=/api`.
3. `vercel` (preview) y `vercel --prod`.

El frontend se sirve estático y la API corre en `api/index.py` bajo `/api` (mismo dominio, sin CORS).

## 🧪 **Tests**
```bash
cd server && pytest tests
cd client && npm run lint && npm run build
```
