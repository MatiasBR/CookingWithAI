import csv
import os

SYSTEM = (
    "Eres un cocinero argentino experto. Respondes siempre en espanol rioplatense, "
    "con recetas sencillas, realistas y sin ingredientes inventados."
)

_CSV = os.path.join(os.path.dirname(__file__), "recetas.csv")


def _examples(ingredients, limit=2):
    """Recetas de ejemplo del CSV que mas ingredientes comparten (RAG liviano)."""
    wanted = {i.lower() for i in ingredients}
    scored = []
    try:
        with open(_CSV, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                tags = {t.strip().lower() for t in (row.get("Ingrediente Individuales") or "").replace(";", ",").split(",") if t.strip()}
                text = (row.get("Ingredientes") or "").lower()
                score = len(wanted & tags) + sum(1 for w in wanted if w in text)
                if score:
                    scored.append((score, row))
    except OSError:
        return []
    scored.sort(key=lambda s: -s[0])
    return [r for _, r in scored[:limit]]


def build_prompt(ingredients, use_rag=False):
    base = (
        f"Dame una receta sencilla con los siguientes ingredientes: {', '.join(ingredients)}. "
        "Evita incluir elementos no relacionados o creativos. Divide la respuesta en 4 categorias "
        "que comiencen exactamente con estas palabras: 'Titulo:', 'Ingredientes:', 'Preparación:' y 'Consejos:'. Responde solo con la receta, sin introducción ni cierre."
    )
    if use_rag:
        ex = _examples(ingredients)
        if ex:
            ctx = "\n\n".join(f"- {e['Título']}: {e['Ingredientes']}" for e in ex)
            base += f"\n\nRecetas argentinas de referencia para inspirarte:\n{ctx}"
    return base
