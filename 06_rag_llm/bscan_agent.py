"""
Agent multimodal pour l'interprétation des B-scans GPR — Partie 2 RAG+LLM.
Modèle : Google Gemini 1.5 Flash (gratuit — https://aistudio.google.com)

Workflow :
  ResNet50 → classification + Grad-CAM features
  → Agent Gemini vision (voit l'image B-scan + Grad-CAM)
  → Tools : RAG retrieval, classification details, physical features
  → Interprétation structurée (5 sections)
"""

import os
import sys
import json
from pathlib import Path
from typing import Optional

import google.generativeai as genai
import PIL.Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.common import OUTPUTS_DIR
from .knowledge_base import retrieve_with_metadata, build_knowledge_base

GEMINI_MODEL   = "gemini-2.5-flash"
MAX_TOKENS     = 2048
MAX_ITERATIONS = 6


# ─────────────────────────────────────────────
# Définition des outils (format Gemini)
# ─────────────────────────────────────────────

AGENT_TOOLS = genai.protos.Tool(
    function_declarations=[

        genai.protos.FunctionDeclaration(
            name="retrieve_knowledge",
            description=(
                "Retrieves relevant scientific documents from the GPR knowledge base (ChromaDB). "
                "Contains: general GPR physics, cavity reports with B-scan interpretations, "
                "intact soil references, and utility pipe documents. "
                "Use to get expert context about what you observe visually in the B-scan."
            ),
            parameters=genai.protos.Schema(
                type=genai.protos.Type.OBJECT,
                properties={
                    "query": genai.protos.Schema(
                        type=genai.protos.Type.STRING,
                        description=(
                            "Targeted search query, e.g. "
                            "'cavity hyperbolic reflection shadow zone depth' "
                            "or 'utility pipe GPR double-reflection signature'."
                        ),
                    ),
                    "n_results": genai.protos.Schema(
                        type=genai.protos.Type.INTEGER,
                        description="Number of documents to retrieve (1-5). Default: 3.",
                    ),
                    "filter_class": genai.protos.Schema(
                        type=genai.protos.Type.STRING,
                        description=(
                            "Optional: restrict to a specific class. "
                            "One of: cavity, intact, utilities, general."
                        ),
                    ),
                },
                required=["query"],
            ),
        ),

        genai.protos.FunctionDeclaration(
            name="get_classification_details",
            description=(
                "Returns the ResNet50 classification result: predicted class, confidence, "
                "and probability distribution across cavity / intact / utilities. "
                "Use to cross-validate your visual interpretation with the model output."
            ),
            parameters=genai.protos.Schema(
                type=genai.protos.Type.OBJECT,
                properties={},
            ),
        ),

        genai.protos.FunctionDeclaration(
            name="get_physical_features",
            description=(
                "Returns quantitative GPR features extracted via Grad-CAM analysis.\n"
                "Groups available:\n"
                "  'physical_gpr'  — depth, amplitude, hyperbola ratio, texture, frequency\n"
                "  'cnn_embedding' — active neurons %, energy, activation stats\n"
                "  'feature_maps'  — saliency peak position, channel energies\n"
                "  'all'           — all groups combined."
            ),
            parameters=genai.protos.Schema(
                type=genai.protos.Type.OBJECT,
                properties={
                    "feature_group": genai.protos.Schema(
                        type=genai.protos.Type.STRING,
                        description="One of: physical_gpr, cnn_embedding, feature_maps, all.",
                    ),
                },
                required=["feature_group"],
            ),
        ),

    ]
)


# ─────────────────────────────────────────────
# Exécution des outils
# ─────────────────────────────────────────────

def _execute_tool(name: str, inputs: dict,
                  prediction: dict, features: dict) -> str:

    if name == "retrieve_knowledge":
        results = retrieve_with_metadata(
            inputs["query"],
            n_results=int(inputs.get("n_results", 3)),
            filter_class=inputs.get("filter_class"),
        )
        if not results:
            return "No relevant documents found in the knowledge base."
        parts = []
        for i, r in enumerate(results):
            header = (f"[Document {i+1} | source: {r['source']} "
                      f"| class: {r['class']} | score: {r['score']}]")
            parts.append(f"{header}\n{r['text']}")
        return "\n\n---\n\n".join(parts)

    if name == "get_classification_details":
        all_probs = prediction.get("all_probs") or {}
        return json.dumps({
            "predicted_class": prediction["class_name"],
            "confidence": round(prediction["confidence"], 4),
            "all_probabilities": {k: round(v, 4) for k, v in all_probs.items()},
        }, indent=2)

    if name == "get_physical_features":
        group = inputs.get("feature_group", "all")
        data  = features if group == "all" else features.get(group, {})
        return json.dumps(data, indent=2)

    return f"[ERROR] Unknown tool: {name}"


# ─────────────────────────────────────────────
# Message initial (vision + contexte)
# ─────────────────────────────────────────────

def _build_initial_parts(image_path: str, gradcam_path: Optional[str],
                          prediction: dict) -> list:
    parts = []

    # Image B-scan originale
    parts.append("**Image B-scan GPR (après prétraitement) :**")
    parts.append(PIL.Image.open(image_path))

    # Overlay Grad-CAM si disponible
    if gradcam_path and Path(gradcam_path).exists():
        parts.append(
            "**Grad-CAM overlay (zones décisives pour ResNet50 — rouge = forte attention) :**"
        )
        parts.append(PIL.Image.open(gradcam_path))

    cls  = prediction["class_name"]
    conf = prediction["confidence"]

    task_text = (
        f"**Classification ResNet50 :** {cls.upper()} (confiance : {conf:.1%})\n\n"
        "Tu es un agent expert en GPR (Ground Penetrating Radar). "
        "Analyse le ou les B-scans ci-dessus.\n\n"
        "Étapes recommandées :\n"
        "1. Inspecte visuellement le B-scan : cherche hyperboles, réflexions, anomalies.\n"
        "2. Utilise les outils pour récupérer le contexte scientifique et les features extraites.\n"
        "3. Croise ton analyse visuelle avec la classification ResNet50 et le Grad-CAM.\n"
        "4. Produis une interprétation structurée complète.\n\n"
        "Utilise tes outils stratégiquement — commence par ce que tu observes visuellement."
    )
    if cls == "cavity":
        task_text += (
            "\n\n⚠️  ALERTE : ResNet50 a détecté une CAVITÉ. "
            "Priorité à l'évaluation du risque et aux recommandations de sécurité."
        )

    parts.append(task_text)
    return parts


# ─────────────────────────────────────────────
# Boucle agentique
# ─────────────────────────────────────────────

SYSTEM_PROMPT = (
    "Tu es un expert en GPR (Ground Penetrating Radar) et en explicabilité de réseaux profonds. "
    "Tu reçois des images B-scan et dois identifier les structures souterraines : "
    "CAVITY (vides dangereux), INTACT (sol non perturbé), UTILITIES (canalisations enterrées).\n\n"
    "Tu as accès à des outils. Utilise-les pour construire une analyse complète.\n\n"
    "Format obligatoire de ta réponse finale :\n"
    "1. **Analyse Visuelle** — ce que tu observes dans le B-scan\n"
    "2. **Caractéristiques du Signal** — amplitude, profondeur, forme des hyperboles\n"
    "3. **Validation Croisée** — Grad-CAM et features ResNet50 vs observation visuelle\n"
    "4. **Évaluation de la Classification** — confiance, diagnostic différentiel\n"
    "5. **Recommandations** — actions concrètes basées sur les résultats\n\n"
    "Sois techniquement précis. Utilise la terminologie GPR. Quantifie quand possible."
)


def interpret_with_agent(
    image_path: str,
    gradcam_path: Optional[str],
    prediction: dict,
    features: dict,
    api_key: Optional[str] = None,
) -> dict:
    """
    Agent multimodal Gemini 1.5 Flash pour l'interprétation des B-scans GPR.

    Paramètres
    ----------
    image_path   : chemin image B-scan
    gradcam_path : chemin overlay Grad-CAM (None si non disponible)
    prediction   : dict {class_name, confidence, all_probs, class_index}
    features     : dict {physical_gpr, cnn_embedding, feature_maps}
    api_key      : clé Google AI Studio (sinon GOOGLE_API_KEY ou GEMINI_API_KEY)

    Retourne
    --------
    dict : {interpretation, tool_calls, iterations, image_path, prediction}
    """
    build_knowledge_base()

    key = api_key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    genai.configure(api_key=key)

    model = genai.GenerativeModel(
        model_name=GEMINI_MODEL,
        system_instruction=SYSTEM_PROMPT,
        tools=[AGENT_TOOLS],
    )

    chat           = model.start_chat()
    tool_calls_log = []
    iterations     = 0
    final_text     = ""

    # Envoi du message initial avec les images
    initial_parts = _build_initial_parts(image_path, gradcam_path, prediction)
    response = chat.send_message(initial_parts)

    while iterations < MAX_ITERATIONS:
        iterations += 1

        # Collecter les appels d'outils et le texte
        fc_list    = []
        text_parts = []

        for part in response.candidates[0].content.parts:
            if hasattr(part, "function_call") and part.function_call.name:
                fc_list.append(part.function_call)
            elif hasattr(part, "text") and part.text:
                text_parts.append(part.text)

        if not fc_list:
            # Pas d'appel d'outil → réponse finale
            final_text = "\n".join(text_parts)
            break

        # Exécuter les outils et préparer les réponses
        fn_responses = []
        for fc in fc_list:
            args = dict(fc.args)
            print(f"  [Agent] Outil: {fc.name}({json.dumps(args)[:80]})")
            result = _execute_tool(fc.name, args, prediction, features)
            tool_calls_log.append({"tool": fc.name, "input": args})

            fn_responses.append(
                genai.protos.Part(
                    function_response=genai.protos.FunctionResponse(
                        name=fc.name,
                        response={"result": result},
                    )
                )
            )

        response = chat.send_message(fn_responses)

    # Si MAX_ITERATIONS atteint sans réponse finale, forcer une conclusion
    if not final_text:
        print("  [Agent] MAX_ITERATIONS atteint — forçage de la réponse finale.")
        fallback = chat.send_message(
            "Synthétise maintenant ton analyse en suivant les 5 sections obligatoires."
        )
        for part in fallback.candidates[0].content.parts:
            if hasattr(part, "text") and part.text:
                final_text += part.text

    return {
        "interpretation": final_text,
        "tool_calls":     tool_calls_log,
        "iterations":     iterations,
        "image_path":     image_path,
        "prediction":     prediction,
    }


# ─────────────────────────────────────────────
# Traitement par lot
# ─────────────────────────────────────────────

def interpret_batch_with_agent(analyses: list, api_key: Optional[str] = None) -> list:
    """
    Enrichit chaque dict avec 'agent_interpretation', 'agent_tool_calls', 'agent_iterations'.
    """
    for analysis in analyses:
        print(
            f"\n[Agent Gemini] {analysis['image_name']} "
            f"[{analysis['prediction']['class_name'].upper()} "
            f"{analysis['prediction']['confidence']:.1%}]"
        )
        result = interpret_with_agent(
            image_path=analysis["image_path"],
            gradcam_path=analysis.get("gradcam_path"),
            prediction=analysis["prediction"],
            features=analysis["features"],
            api_key=api_key,
        )
        analysis["agent_interpretation"] = result["interpretation"]
        analysis["agent_tool_calls"]     = result["tool_calls"]
        analysis["agent_iterations"]     = result["iterations"]

        print(
            f"  → {result['iterations']} itération(s), "
            f"{len(result['tool_calls'])} outil(s) utilisé(s)"
        )
        preview = result["interpretation"][:300].replace("\n", " ")
        print(f"  → {preview}...")

    return analyses
