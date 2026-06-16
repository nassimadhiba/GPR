"""
Constantes et utilitaires partagés par tous les modules du pipeline GPR.
"""

import json
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (confusion_matrix, classification_report,
                             f1_score, accuracy_score)

# ─────────────────────────────────────────────
# Chemins
# ─────────────────────────────────────────────
ROOT_DIR    = Path(__file__).resolve().parent.parent
DATA_DIR    = Path(r"C:\Users\user\Desktop\dataset")
MODELS_DIR  = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"

for _d in [MODELS_DIR, OUTPUTS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# Classes GPR
# ─────────────────────────────────────────────
CLASSES      = ["cavity", "intact", "utilities"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for c, i in CLASS_TO_IDX.items()}

IMG_SIZE = (224, 224)
DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────────
# Class weights (gestion du déséquilibre)
# ─────────────────────────────────────────────
def compute_class_weights(labels: list) -> torch.Tensor:
    """
    w_c = N_total / (N_classes × N_c)
    Retourne un tenseur sur DEVICE.
    """
    labels = np.array(labels)
    n_total, n_cls = len(labels), len(CLASSES)
    weights = [n_total / (n_cls * max(np.sum(labels == c), 1)) for c in range(n_cls)]
    t = torch.tensor(weights, dtype=torch.float32).to(DEVICE)
    print(f"Class weights : { {CLASSES[i]: round(w, 4) for i, w in enumerate(weights)} }")
    return t


# ─────────────────────────────────────────────
# Visualisation
# ─────────────────────────────────────────────
def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix", save_path=None):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
    ax.set_xlabel("Prédit"); ax.set_ylabel("Réel"); ax.set_title(title)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.show()
    return cm


# ─────────────────────────────────────────────
# Métriques
# ─────────────────────────────────────────────
def print_evaluation(y_true, y_pred, model_name="Modèle") -> dict:
    acc       = accuracy_score(y_true, y_pred)
    f1_macro  = f1_score(y_true, y_pred, average="macro")
    f1_w      = f1_score(y_true, y_pred, average="weighted")
    print(f"\n{'='*50}\n  {model_name}\n{'='*50}")
    print(f"  Accuracy     : {acc:.4f}")
    print(f"  F1 (macro)   : {f1_macro:.4f}")
    print(f"  F1 (weighted): {f1_w:.4f}")
    print(f"\n{classification_report(y_true, y_pred, target_names=CLASSES)}")
    return {"accuracy": acc, "f1_macro": f1_macro, "f1_weighted": f1_w}


# ─────────────────────────────────────────────
# JSON
# ─────────────────────────────────────────────
def save_json(data: dict, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"JSON sauvegardé : {path}")


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
