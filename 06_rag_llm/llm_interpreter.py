"""
Interprétation LLM via Google Gemini 1.5 Flash (gratuit) + RAG.

Le prompt injecte :
  - Prédiction + probabilités de classe (ResNet50)
  - Features physiques GPR (Grad-CAM)
  - Statistiques de l'embedding CNN
  - Contexte RAG récupéré depuis ChromaDB
"""

import os
import sys
from pathlib import Path

import google.generativeai as genai

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.common import CLASSES
from .knowledge_base import retrieve, build_knowledge_base

GEMINI_MODEL = "gemini-2.5-flash"


# ─────────────────────────────────────────────
# Formatage du prompt
# ─────────────────────────────────────────────

def _fmt_physical(f: dict) -> str:
    lines = [
        f"- Profondeur estimée (normalisée 0=surface, 1=fond) : {f.get('depth_normalized')}",
        f"- Profondeur du pic Grad-CAM                        : {f.get('peak_depth_normalized')}",
        f"- Largeur de la cible (normalisée)                  : {f.get('target_width_normalized')}",
        f"- Amplitude moyenne du signal dans la zone active   : {f.get('amplitude_mean')}",
        f"- Variabilité de texture (std)                      : {f.get('texture_std')}",
        f"- Fréquence dominante (normalisée)                  : {f.get('dominant_freq_normalized')}",
        f"- Rapport hauteur/largeur hyperbole                 : {f.get('hyperbola_ratio')}",
        f"- Couverture de la zone active (% image)            : {f.get('active_coverage')}",
    ]
    q = f.get("activation_quadrants", {})
    if q:
        lines.append(
            f"- Distribution spatiale : "
            f"haut-gauche={q.get('top_left')}, haut-droite={q.get('top_right')}, "
            f"bas-gauche={q.get('bottom_left')}, bas-droite={q.get('bottom_right')}"
        )
    return "\n".join(lines)


def _fmt_cnn(emb: dict, fmap: dict) -> str:
    return (
        f"- Neurones actifs : {emb.get('active_neurons_pct', 0):.1%} "
        f"sur {emb.get('embedding_dim')} dimensions\n"
        f"- Activation moyenne / std : {emb.get('mean_activation')} / {emb.get('activation_std')}\n"
        f"- Énergie de représentation : {emb.get('energy')}\n"
        f"- Pic de saillance (y, x normalisés) : "
        f"({fmap.get('saliency_peak_y_norm')}, {fmap.get('saliency_peak_x_norm')})\n"
        f"- Dispersion de saillance : {fmap.get('saliency_spread')}\n"
        f"- Énergie moyenne des canaux conv : {fmap.get('mean_channel_energy')}"
    )


def _build_prompt(prediction: dict, features: dict, context_docs: list) -> tuple:
    cls        = prediction["class_name"]
    confidence = prediction["confidence"]
    all_probs  = prediction.get("all_probs", {})

    physical  = features.get("physical_gpr", {})
    embedding = features.get("cnn_embedding", {})
    fmap      = features.get("feature_maps", {})

    context_text = "\n\n".join(
        f"[Référence {i+1}]\n{doc}" for i, doc in enumerate(context_docs))

    system_prompt = (
        "You are an expert in Ground Penetrating Radar (GPR) signal interpretation "
        "and deep learning explainability. "
        "You receive classification results from a ResNet50 model, "
        "Grad-CAM-derived physical features, and CNN internal activation statistics. "
        "Produce a structured, technically rigorous explanation of what was detected.\n\n"
        "Structure your response in exactly these sections:\n"
        "1. **Classification Summary** — what was detected and confidence level\n"
        "2. **Physical Evidence** — interpretation of GPR signal features\n"
        "3. **CNN Explanation** — what the network's internal activations reveal\n"
        "4. **Recommendations** — concrete actions based on the detected class"
    )

    user_prompt = f"""
## Classification Result (ResNet50)

**Predicted class** : {cls.upper()}
**Confidence**      : {confidence:.1%}
**All probabilities**: {' | '.join(f'{c}: {p:.1%}' for c, p in all_probs.items())}

---

## Physical GPR Features (Grad-CAM)

{_fmt_physical(physical)}

---

## CNN Internal Activations

{_fmt_cnn(embedding, fmap)}

---

## Scientific Context (RAG retrieval)

{context_text}

---

## Task

Based on all of the above, explain:
1. What subsurface structure was most likely detected.
2. Which specific signal characteristics support this classification.
3. What the CNN internal features reveal about the decision.
4. What actions should be taken.

{"⚠️  CRITICAL: A CAVITY has been detected. Prioritize hazard assessment." if cls == "cavity" else ""}
""".strip()

    return system_prompt, user_prompt


# ─────────────────────────────────────────────
# Appel Gemini
# ─────────────────────────────────────────────

def interpret(prediction: dict, features: dict,
              api_key: str = None, n_context_docs: int = 3) -> str:
    """
    Génère une interprétation LLM via Gemini 1.5 Flash (gratuit).
    Clé API : https://aistudio.google.com (gratuit)
    """
    build_knowledge_base()

    physical = features.get("physical_gpr", {})
    query = (
        f"{prediction['class_name']} GPR B-scan "
        f"depth {physical.get('depth_normalized', '')} "
        f"amplitude {physical.get('amplitude_mean', '')} "
        f"hyperbola_ratio {physical.get('hyperbola_ratio', '')}"
    )
    context_docs = retrieve(query, n_results=n_context_docs)

    system_prompt, user_prompt = _build_prompt(prediction, features, context_docs)

    key = api_key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    genai.configure(api_key=key)

    model = genai.GenerativeModel(
        model_name=GEMINI_MODEL,
        system_instruction=system_prompt,
    )
    response = model.generate_content(
        user_prompt,
        generation_config=genai.GenerationConfig(max_output_tokens=1500),
    )
    return response.text


def interpret_batch(analyses: list, api_key: str = None) -> list:
    """
    Enrichit chaque dict de la liste avec une clé 'interpretation'.
    """
    for analysis in analyses:
        print(f"\nInterprétation LLM : {analysis['image_name']} "
              f"[{analysis['prediction']['class_name']} "
              f"{analysis['prediction']['confidence']:.1%}]")
        analysis["interpretation"] = interpret(
            analysis["prediction"],
            analysis["features"],
            api_key=api_key,
        )
        preview = analysis["interpretation"][:300].replace("\n", " ")
        print(f"  → {preview}...")
    return analyses
