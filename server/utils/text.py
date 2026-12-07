def parse_receta(generated_text):
    """Extrae el titulo de la receta generada."""
    text = (generated_text or "").replace("**", "")
    if "Titulo:" in text or "Título:" in text:
        key = "Titulo:" if "Titulo:" in text else "Título:"
        titulo = text.split(key, 1)[1].split("Ingredientes:", 1)[0]
    else:
        titulo = text.split("\n", 1)[0]
    return titulo.strip().strip("#*- ").strip()[:255]
