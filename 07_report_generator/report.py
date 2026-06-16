"""
Génération de rapport PDF automatique avec fpdf2.

Le rapport inclut :
  - En-tête et métadonnées
  - Pour chaque image analysée :
      * Image originale + overlay Grad-CAM
      * Prédiction et probabilités
      * Features physiques (tableau)
      * Interprétation LLM
  - Section métriques globales (accuracy, F1)
  - Matrice de confusion
"""

import sys
from pathlib import Path
from datetime import datetime

from fpdf import FPDF

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.common import CLASSES, OUTPUTS_DIR

REPORT_PATH = OUTPUTS_DIR / "rapport_gpr.pdf"
FONT_SIZE_TITLE = 16
FONT_SIZE_SECTION = 13
FONT_SIZE_BODY = 10


class GPRReport(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 12)
        self.cell(0, 8, "Rapport d'Analyse GPR — Classification Automatique B-scan", align="C")
        self.ln(4)
        self.set_draw_color(100, 100, 100)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(4)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(128, 128, 128)
        self.cell(0, 6, f"Page {self.page_no()} — Généré le {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                  align="C")
        self.set_text_color(0, 0, 0)

    def section_title(self, text: str):
        self.set_font("Helvetica", "B", FONT_SIZE_SECTION)
        self.set_fill_color(220, 230, 241)
        self.cell(0, 8, text, fill=True, ln=True)
        self.ln(2)

    def body_text(self, text: str, indent: int = 0):
        self.set_font("Helvetica", "", FONT_SIZE_BODY)
        self.set_x(10 + indent)
        self.multi_cell(0, 5, text)
        self.ln(1)

    def kv_row(self, key: str, value: str):
        self.set_font("Helvetica", "B", FONT_SIZE_BODY)
        self.cell(60, 5, key + " :", ln=False)
        self.set_font("Helvetica", "", FONT_SIZE_BODY)
        self.cell(0, 5, str(value), ln=True)

    def add_image_pair(self, original_path: str, gradcam_path: str, width: int = 80):
        """Affiche l'image originale et l'overlay Grad-CAM côte à côte."""
        x_start = self.get_x()
        y_start = self.get_y()
        if Path(original_path).exists():
            self.image(original_path, x=x_start, y=y_start, w=width)
        if gradcam_path and Path(gradcam_path).exists():
            self.image(gradcam_path, x=x_start + width + 5, y=y_start, w=width)
        self.ln(width * 0.75 + 5)

    def features_table(self, features: dict):
        """Tableau compact des features physiques."""
        self.set_font("Helvetica", "B", 9)
        self.set_fill_color(200, 220, 200)
        self.cell(90, 6, "Feature", border=1, fill=True)
        self.cell(50, 6, "Valeur", border=1, fill=True, ln=True)
        self.set_font("Helvetica", "", 9)
        fill = False
        for k, v in features.items():
            self.set_fill_color(240, 248, 240) if not fill else self.set_fill_color(255, 255, 255)
            self.cell(90, 5, k.replace("_", " ").capitalize(), border=1, fill=True)
            self.cell(50, 5, str(v), border=1, fill=True, ln=True)
            fill = not fill
        self.ln(3)


# ─────────────────────────────────────────────
# Génération du rapport
# ─────────────────────────────────────────────

def generate_report(analyses: list, metrics: dict = None,
                    cm_path: str = None, output_path: str = None):
    """
    analyses : liste de dicts (sortie de llm_interpreter.interpret_batch)
    metrics  : dict {"accuracy": ..., "f1_macro": ..., "f1_weighted": ...}
    cm_path  : chemin vers l'image de la matrice de confusion
    """
    pdf = GPRReport(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # ── Page de titre ──
    pdf.set_font("Helvetica", "B", FONT_SIZE_TITLE)
    pdf.ln(10)
    pdf.cell(0, 10, "Pipeline IA — Détection et Classification GPR", align="C", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 7, f"Date : {datetime.now().strftime('%d/%m/%Y')}  |  "
                   f"Modèle principal : ResNet50", align="C", ln=True)
    pdf.ln(8)

    pdf.section_title("Résumé")
    pdf.body_text(
        f"Ce rapport présente les résultats de l'analyse automatique de {len(analyses)} image(s) "
        f"B-scan GPR. Le pipeline utilise ResNet50 (modèle principal) entraîné par transfert "
        f"d'apprentissage, complété par Grad-CAM (XAI) et une interprétation par agent Gemini Vision via RAG."
    )

    # ── Métriques globales ──
    if metrics:
        pdf.section_title("Métriques de Classification (Ensemble)")
        for k, v in metrics.items():
            pdf.kv_row(k.replace("_", " ").capitalize(), f"{v:.4f}" if isinstance(v, float) else str(v))
        pdf.ln(4)

    if cm_path and Path(cm_path).exists():
        pdf.section_title("Matrice de Confusion")
        pdf.image(cm_path, x=30, w=140)
        pdf.ln(5)

    # ── Analyses par image ──
    for i, analysis in enumerate(analyses, 1):
        pdf.add_page()
        img_name = Path(analysis["image_path"]).name
        pred     = analysis["prediction"]
        features = analysis.get("features", {})
        interp   = analysis.get("interpretation", "Non disponible")

        pdf.section_title(f"Image {i}/{len(analyses)} : {img_name}")

        # Prédiction
        pdf.kv_row("Classe prédite", pred["class_name"].upper())
        pdf.kv_row("Confiance", f"{pred['confidence']:.1%}")
        for cls, prob in pred["all_probs"].items():
            pdf.kv_row(f"  P({cls})", f"{prob:.1%}")
        pdf.ln(3)

        # Images (original + Grad-CAM)
        gradcam_path = analysis.get("gradcam_path", "")
        pdf.add_image_pair(analysis["image_path"], gradcam_path)

        # Features
        if features:
            pdf.section_title("Features Physiques (Grad-CAM)")
            pdf.features_table(features)

        # Interprétation LLM
        pdf.section_title("Interprétation Agent Gemini Vision (RAG + Gemini 1.5 Flash)")
        pdf.body_text(interp)

    # ── Sauvegarde ──
    out = output_path or str(REPORT_PATH)
    pdf.output(out)
    print(f"Rapport PDF généré : {out}")
    return out
