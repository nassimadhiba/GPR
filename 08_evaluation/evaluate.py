"""
Évaluation complète du pipeline GPR :
  1. Métriques classiques : Accuracy, F1, matrice de confusion
  2. Évaluation du système RAG avec RAGAS
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.common import CLASSES, OUTPUTS_DIR, print_evaluation, plot_confusion_matrix, save_json


# ─────────────────────────────────────────────
# 1. Métriques de classification
# ─────────────────────────────────────────────

def evaluate_models(y_true, y_pred_resnet, y_pred_vgg, y_pred_ensemble,
                    y_pred_vit=None):
    """Évalue et compare les modèles (ResNet50, VGG16, ViT-B/16 optionnel, Ensemble)."""
    results = {}

    models_to_eval = [
        ("ResNet50",  y_pred_resnet),
        ("VGG16",     y_pred_vgg),
    ]
    if y_pred_vit is not None:
        models_to_eval.append(("ViT-B16", y_pred_vit))
    models_to_eval.append(("Ensemble", y_pred_ensemble))

    for name, preds in models_to_eval:
        m = print_evaluation(y_true, preds, name)
        plot_confusion_matrix(
            y_true, preds,
            title=f"{name} — Test",
            save_path=str(OUTPUTS_DIR / f"cm_{name.lower()}.png"),
        )
        results[name] = m

    save_json(results, str(OUTPUTS_DIR / "metrics_comparison.json"))
    print(f"\nComparaison sauvegardée : {OUTPUTS_DIR / 'metrics_comparison.json'}")

    _print_comparison_table(results)
    _plot_comparison_bar(results)

    return results


def _print_comparison_table(results: dict):
    """Affiche un tableau comparatif des métriques sous forme d'image matplotlib."""
    col_labels = ["Modèle", "Accuracy", "F1 (macro)", "F1 (weighted)"]
    model_names = list(results.keys())

    best_acc = max(v["accuracy"]    for v in results.values())
    best_f1m = max(v["f1_macro"]    for v in results.values())
    best_f1w = max(v["f1_weighted"] for v in results.values())

    rows = []
    for name, m in results.items():
        rows.append([
            name,
            f"{m['accuracy']:.4f}",
            f"{m['f1_macro']:.4f}",
            f"{m['f1_weighted']:.4f}",
        ])

    n_rows = len(rows)
    fig, ax = plt.subplots(figsize=(9, 0.6 * (n_rows + 1) + 0.8))
    ax.axis("off")

    tbl = ax.table(
        cellText=rows,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1.2, 1.8)

    # Style en-tête
    for col_idx in range(len(col_labels)):
        tbl[0, col_idx].set_facecolor("#2c3e50")
        tbl[0, col_idx].set_text_props(color="white", fontweight="bold")

    # Style lignes + highlight meilleur
    best_map = {1: best_acc, 2: best_f1m, 3: best_f1w}
    for row_idx, (name, m) in enumerate(results.items(), start=1):
        vals = [m["accuracy"], m["f1_macro"], m["f1_weighted"]]
        bg = "#f2f2f2" if row_idx % 2 == 0 else "white"
        tbl[row_idx, 0].set_facecolor(bg)
        for col_idx, val in enumerate(vals, start=1):
            if val == best_map[col_idx]:
                tbl[row_idx, col_idx].set_facecolor("#2ecc71")
                tbl[row_idx, col_idx].set_text_props(fontweight="bold")
            else:
                tbl[row_idx, col_idx].set_facecolor(bg)

    ax.set_title("Comparaison ResNet50 / VGG16 / ViT-B16 / Ensemble",
                 fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.show()
    try:
        fig.savefig(str(OUTPUTS_DIR / "comparison_table.png"), dpi=150, bbox_inches="tight")
    except Exception:
        pass
    plt.close(fig)


def _plot_comparison_bar(results: dict):
    """Bar chart comparant Accuracy, F1 macro et F1 weighted pour tous les modèles."""
    model_names = list(results.keys())
    metrics     = ["accuracy", "f1_macro", "f1_weighted"]
    labels      = ["Accuracy", "F1 macro", "F1 weighted"]

    x     = np.arange(len(model_names))
    width = 0.25
    colors = ["#4C72B0", "#DD8452", "#55A868"]

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (metric, label, color) in enumerate(zip(metrics, labels, colors)):
        values = [results[m][metric] for m in model_names]
        bars = ax.bar(x + i * width, values, width, label=label, color=color)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x + width)
    ax.set_xticklabels(model_names)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Comparaison des modèles — ResNet50 / VGG16 / ViT-B16 / Ensemble")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()
    try:
        save_path = str(OUTPUTS_DIR / "comparison_bar.png")
        fig.savefig(save_path, dpi=150)
        print(f"Graphique sauvegardé : {save_path}")
    except Exception as e:
        print(f"Sauvegarde ignorée : {e}")
    plt.close(fig)


# ─────────────────────────────────────────────
# 2. Évaluation RAG avec RAGAS
# ─────────────────────────────────────────────

def evaluate_rag(qa_pairs: list, api_key: str = None) -> dict:
    """
    Évalue le système RAG avec RAGAS.

    qa_pairs : liste de dicts
        {
          "question":  str,   # requête envoyée au système RAG
          "answer":    str,   # réponse générée par le LLM
          "contexts":  [str], # documents récupérés par RAG
          "ground_truth": str # réponse de référence (optionnel)
        }

    Métriques RAGAS calculées :
      - faithfulness     : la réponse est-elle fidèle aux contextes ?
      - answer_relevancy : la réponse répond-elle à la question ?
      - context_precision: les contextes sont-ils pertinents ?
      - context_recall   : les contextes couvrent-ils la ground_truth ?
    """
    try:
        from datasets import Dataset
        from ragas import evaluate as ragas_evaluate
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        )
        import os
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
    except ImportError as e:
        print(f"RAGAS non disponible : {e}")
        return {}

    # Construction du Dataset HuggingFace attendu par RAGAS
    data = {
        "question":     [qa["question"]     for qa in qa_pairs],
        "answer":       [qa["answer"]       for qa in qa_pairs],
        "contexts":     [qa["contexts"]     for qa in qa_pairs],
        "ground_truth": [qa.get("ground_truth", qa["answer"]) for qa in qa_pairs],
    }
    dataset = Dataset.from_dict(data)

    metrics_to_use = [faithfulness, answer_relevancy, context_precision]
    if all(qa.get("ground_truth") for qa in qa_pairs):
        metrics_to_use.append(context_recall)

    result = ragas_evaluate(dataset, metrics=metrics_to_use)
    scores = result.to_pandas().mean(numeric_only=True).to_dict()

    print("\n── Évaluation RAGAS ──")
    for metric, score in scores.items():
        print(f"  {metric:<25} : {score:.4f}")

    save_json(scores, str(OUTPUTS_DIR / "ragas_scores.json"))
    return scores


# ─────────────────────────────────────────────
# Génération de paires Q/A de test pour RAGAS
# ─────────────────────────────────────────────

def build_ragas_samples(analyses: list) -> list:
    """
    Construit des paires question/réponse/contexte à partir des analyses
    pour alimenter RAGAS.
    """
    import importlib
    _kb = importlib.import_module("06_rag_llm.knowledge_base")
    retrieve = _kb.retrieve

    samples = []
    for analysis in analyses:
        cls  = analysis["prediction"]["class_name"]
        conf = analysis["prediction"]["confidence"]
        feat = analysis.get("features", {})
        interp = analysis.get("interpretation", "")

        question = (
            f"What does a GPR B-scan classified as '{cls}' with "
            f"{conf:.0%} confidence indicate about the subsurface condition?"
        )
        contexts = retrieve(question, n_results=3)

        samples.append({
            "question":     question,
            "answer":       interp,
            "contexts":     contexts,
            "ground_truth": None,
        })

    return samples
