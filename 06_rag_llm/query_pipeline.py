"""
Query pipeline RAG pour l'agent GPR.
Construit des requêtes sémantiques depuis les résultats de classification
et récupère les interprétations expertes les plus proches dans ChromaDB.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from .knowledge_base import retrieve_with_metadata, build_knowledge_base

# ─────────────────────────────────────────────
# Vocabulaire sémantique par classe
# ─────────────────────────────────────────────

_LABEL_VOCAB = {
    "cavity":    "subsurface cavity void hyperbolic reflection shadow zone strong amplitude",
    "intact":    "intact soil clean signal no anomaly flat homogeneous reflections",
    "utilities": "buried utilities pipe rebar linear reflection double hyperbola metallic",
}

_AMPLITUDE_VOCAB = {
    "high":   "very strong amplitude high energy reflection",
    "medium": "moderate amplitude response",
    "low":    "weak amplitude low energy attenuated signal",
}


# ─────────────────────────────────────────────
# Construction de la requête
# ─────────────────────────────────────────────

def build_query(label: str, features: dict, gradcam_zone: str = None) -> str:
    """
    Construit une requête sémantique à partir des résultats de classification.

    Paramètres
    ----------
    label        : classe prédite (cavity / intact / utilities)
    features     : dict avec depth, amplitude, lateral_extent, hyperbola_ratio...
                   accepte aussi le format imbriqué {physical_gpr: {...}}
    gradcam_zone : zone d'attention Grad-CAM (ex: "center", "left", "top")

    Retourne
    --------
    str : requête textuelle prête pour ChromaDB
    """
    parts = ["GPR B-scan radargram"]

    # Description sémantique de la classe
    parts.append(_LABEL_VOCAB.get(label.lower(), label))

    # Accepte features à plat ou imbriquées {physical_gpr: {...}}
    phys = features.get("physical_gpr", features) if "physical_gpr" in features else features

    depth = phys.get("depth") or phys.get("estimated_depth")
    if depth is not None:
        parts.append(f"depth {depth}m")

    amplitude = phys.get("amplitude") or phys.get("mean_amplitude")
    if amplitude is not None:
        if isinstance(amplitude, str):
            parts.append(_AMPLITUDE_VOCAB.get(amplitude.lower(), amplitude))
        else:
            level = "high" if amplitude > 0.7 else "medium" if amplitude > 0.4 else "low"
            parts.append(_AMPLITUDE_VOCAB[level])

    lateral = phys.get("lateral_extent") or phys.get("width")
    if lateral is not None:
        parts.append(f"lateral extent {lateral}m")

    hyperbola = phys.get("hyperbola_ratio") or phys.get("hyperbola_width")
    if hyperbola is not None:
        parts.append(f"hyperbola ratio {hyperbola}")

    if gradcam_zone:
        parts.append(f"anomaly located {gradcam_zone} of image")

    return " ".join(parts)


# ─────────────────────────────────────────────
# Retrieval
# ─────────────────────────────────────────────

def retrieve_for_agent(
    label: str,
    features: dict,
    gradcam_zone: str = None,
    n_results: int = 3,
    filter_class: str = None,
) -> dict:
    """
    Point d'entrée principal : construit la requête et récupère les
    interprétations expertes les plus proches dans ChromaDB.

    Stratégie :
      1. Chercher d'abord dans la classe prédite (résultats les plus pertinents)
      2. Si pas assez de résultats → relancer sans filtre de classe

    Paramètres
    ----------
    label        : classe prédite ResNet50
    features     : features physiques extraites (Grad-CAM + signal)
    gradcam_zone : zone d'attention Grad-CAM
    n_results    : nombre d'interprétations à récupérer (défaut: 3)
    filter_class : forcer une classe ChromaDB (None = auto depuis label)

    Retourne
    --------
    dict :
        query       → requête construite (pour debug/log)
        results     → liste complète avec métadonnées et scores
        rag_context → liste de textes prêts pour Gemini
    """
    build_knowledge_base(force_rebuild=False)

    query = build_query(label, features, gradcam_zone)

    # Filtre automatique sur la classe prédite
    cls_filter = filter_class or (label if label in ("cavity", "intact", "utilities") else None)

    results = retrieve_with_metadata(query, n_results=n_results, filter_class=cls_filter)

    # Fallback sans filtre si pas assez de résultats
    if len(results) < n_results and cls_filter:
        extra = retrieve_with_metadata(query, n_results=n_results)
        seen  = {r["source"] + r["text"][:40] for r in results}
        for r in extra:
            if r["source"] + r["text"][:40] not in seen:
                results.append(r)
                seen.add(r["source"] + r["text"][:40])
        results = results[:n_results]

    return {
        "query":       query,
        "results":     results,
        "rag_context": [r["text"] for r in results],
    }


# ─────────────────────────────────────────────
# Utilitaire : résumé lisible pour logs
# ─────────────────────────────────────────────

def print_retrieval_summary(retrieval: dict) -> None:
    print(f"\nQuery : {retrieval['query']}")
    print(f"Résultats ({len(retrieval['results'])}) :")
    for i, r in enumerate(retrieval["results"], 1):
        t = "expert" if r.get("type") == "expert_interpretation" else r.get("type", "text")
        print(f"  [{i}] score={r['score']:.3f}  class={r['class']}  type={t}")
        print(f"       source={r['source']}")
        print(f"       {r['text'][:120].replace(chr(10), ' ')}...")
