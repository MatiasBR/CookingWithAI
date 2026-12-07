# Backend (Flask)

API de CookingWithAI. Detecta ingredientes en fotos con un modelo ONNX local
(`models/ingredientes.onnx`, MobileNetV2 compartido + 4 cabezas: verduras v1/v2, frutas, carnes)
y genera recetas con un modelo gratuito de [OpenRouter](https://openrouter.ai).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
cp ../.env.example .env   # completar OPENROUTER_API_KEY y SECRET_KEY
python app.py             # http://127.0.0.1:5000
pytest tests
```

Sin `DATABASE_URL` usa SQLite local; con ella (Postgres/Neon) persiste en producción.

## Reexportar el modelo (solo desarrollo)
Los pesos Keras originales ya no están en el árbol de trabajo (75 MB). Para regenerar el ONNX:
```bash
git checkout main -- server/models      # restaura los modelos Keras
# venv aparte con Python 3.11: tensorflow==2.17.0 keras==3.5.0 numpy==1.26.4 protobuf==4.25.3 tf2onnx onnx onnxruntime pandas
python training/export_onnx.py
git rm -r --cached server/models/modeloEntrenado*  # y borrarlos de nuevo
```
