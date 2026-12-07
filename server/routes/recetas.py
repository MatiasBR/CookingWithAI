from fpdf import FPDF
from flask import Blueprint, jsonify, session, make_response
from database.models import Recetas
from utils.text import parse_receta
from .recipes import current_user
from flask import request

recetas_bp = Blueprint('recetas', __name__)

class CocinaPDF(FPDF):
    def __init__(self):
        super().__init__()
        self.index = []
        self.add_page()

    def header(self):
        self.set_font('Helvetica', 'B', 16)
        self.set_text_color(139, 69, 19)
        self.cell(0, 10, 'Recetario Personal', 0, align='C', new_x='LMARGIN', new_y='NEXT')
        self.set_text_color(0, 0, 0)
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font('Helvetica', 'I', 10)
        self.set_text_color(100)
        self.cell(0, 10, f'Página {self.page_no()}', 0, align='C')

    def add_index(self):
        self.add_page()
        self.set_font('Helvetica', 'B', 16)
        self.set_fill_color(245, 245, 245)
        self.cell(0, 10, 'Índice', 0, align='C', fill=True, new_x='LMARGIN', new_y='NEXT')
        self.ln(10)

        self.set_font('Helvetica', 'B', 14)
        self.set_fill_color(224, 224, 224)
        self.cell(160, 10, 'Título de la Receta', 1, align='C', fill=True)
        self.cell(30, 10, 'Página', 1, align='C', fill=True, new_x='LMARGIN', new_y='NEXT')

        self.set_font('Helvetica', '', 12)
        self.set_fill_color(245, 245, 245)
        for title, page in self.index:
            self.cell(160, 10, title, 1, align='L', fill=True)
            self.cell(30, 10, str(page), 1, align='C', fill=True, new_x='LMARGIN', new_y='NEXT')
        self.ln(10)

    def add_recipe(self, title, description):
        self.index.append((title, self.page_no()))

        self.set_font('Helvetica', 'B', 14)
        self.set_fill_color(255, 228, 196)
        self.cell(0, 10, title, 0, align='L', fill=True, new_x='LMARGIN', new_y='NEXT')

        sections = description.split('**')
        for section in sections:
            if section.startswith("Ingredientes:"):
                self.ln(3)
                self.set_font('Helvetica', 'B', 12)
                self.set_text_color(160, 82, 45)
                self.cell(0, 10, 'Ingredientes:', 0, new_x='LMARGIN', new_y='NEXT')
                self.set_font('Helvetica', '', 12)
                self.set_text_color(0, 0, 0)
                self.multi_cell(0, 8, section.replace("Ingredientes:", "").strip())
            elif section.startswith("Preparación:"):
                self.ln(3)
                self.set_font('Helvetica', 'B', 12)
                self.set_text_color(160, 82, 45)
                self.cell(0, 10, 'Preparación:', 0, new_x='LMARGIN', new_y='NEXT')
                self.set_font('Helvetica', '', 12)
                self.set_text_color(0, 0, 0)
                self.multi_cell(0, 8, section.replace("Preparación:", "").strip())
            elif section.startswith("Consejos:"):
                self.ln(3)
                self.set_font('Helvetica', 'B', 12)
                self.set_text_color(160, 82, 45)
                self.cell(0, 10, 'Consejos:', 0, new_x='LMARGIN', new_y='NEXT')
                self.set_font('Helvetica', '', 12)
                self.set_text_color(0, 0, 0)
                self.multi_cell(0, 8, section.replace("Consejos:", "").strip())
            else:
                self.multi_cell(0, 8, section.strip())
        self.ln(10)

def sacar_titulo(description):
    start = description.find("**Ingredientes:**")
    return description if start == -1 else description[start:]


def _pdf_response(pdf, filename):
    out = pdf.output()
    out = out.encode("latin-1", "replace") if isinstance(out, str) else bytes(out)
    response = make_response(out)
    response.headers["Content-Type"] = "application/pdf"
    response.headers["Content-Disposition"] = f"attachment; filename={filename}"
    return response


def _latin(text):
    return text.encode("latin-1", "replace").decode("latin-1")


@recetas_bp.route("/export_recetas", methods=["GET"])
def export_recetas():
    user = current_user()
    if not user:
        return jsonify({"message": "Debes iniciar sesión"}), 401
    recetas = Recetas.query.filter_by(user_id=user.id).order_by(Recetas.id).all()
    if not recetas:
        return jsonify({"message": "No tienes recetas para exportar"}), 404

    pdf = CocinaPDF()
    for r in recetas:
        pdf.add_recipe(_latin(r.titulo.strip().split("\n")[0]), _latin(sacar_titulo(r.descripcion)))
    pdf.add_index()
    safe_name = "".join(c for c in user.username if c.isalnum() or c in "-_") or "usuario"
    return _pdf_response(pdf, f"recetario_{safe_name}.pdf")


@recetas_bp.route("/guardar_y_descargar_receta", methods=["POST"])
def guardar_y_descargar_receta():
    """Devuelve el PDF individual de la receta (no la guarda en el recetario)."""
    if not current_user():
        return jsonify({"error": "Usuario no está logueado"}), 401
    text = (request.get_json(silent=True) or {}).get("response")
    if not text or not isinstance(text, str) or len(text) > 20000:
        return jsonify({"error": "No se recibió ninguna receta para descargar"}), 400
    pdf = CocinaPDF()
    pdf.add_recipe(_latin(parse_receta(text)), _latin(sacar_titulo(text)))
    return _pdf_response(pdf, "receta.pdf")
