"""
Ensemble Learning — Soft Voting et Weighted Voting.

Soft Voting    : moyenne arithmétique des probabilités (N modèles).
Weighted Voting: moyenne pondérée par la val_acc respective de chaque modèle.
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.common import (CLASSES, DEVICE, OUTPUTS_DIR,
                           plot_confusion_matrix, print_evaluation)


def get_probabilities(model, loader) -> tuple:
    """
    Retourne (probs_np, labels_np) où probs_np a la forme (N, num_classes).
    """
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(DEVICE)
            logits = model(imgs)
            probs  = F.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_labels.extend(labels.tolist())
    return np.vstack(all_probs), np.array(all_labels)


def soft_voting(probs_a: np.ndarray, probs_b: np.ndarray) -> np.ndarray:
    """Moyenne simple des probabilités (2 modèles — conservé pour compatibilité)."""
    return (probs_a + probs_b) / 2.0


def weighted_voting(probs_a: np.ndarray, probs_b: np.ndarray,
                    acc_a: float, acc_b: float) -> np.ndarray:
    """Moyenne pondérée par accuracy (2 modèles — conservé pour compatibilité)."""
    total = acc_a + acc_b
    w_a, w_b = acc_a / total, acc_b / total
    return w_a * probs_a + w_b * probs_b


def soft_voting_multi(probs_list: list) -> np.ndarray:
    """Moyenne simple des probabilités pour N modèles."""
    return np.mean(np.stack(probs_list), axis=0)


def weighted_voting_multi(probs_list: list, accs: list) -> np.ndarray:
    """Moyenne pondérée par accuracy pour N modèles."""
    total = sum(accs)
    return sum((a / total) * p for a, p in zip(accs, probs_list))


def evaluate_ensemble(model_resnet, model_vgg16, test_loader,
                      acc_resnet: float = None, acc_vgg16: float = None,
                      model_vit=None, acc_vit: float = None):
    """
    Évalue les stratégies d'ensemble et affiche les résultats.

    model_vit / acc_vit : optionnels — si fournis, ViT est inclus dans l'ensemble.
    acc_* : val_acc de chaque modèle (pour Weighted Voting).
    """
    print("\nCalcul des probabilités sur le test set...")
    probs_r, y_true = get_probabilities(model_resnet, test_loader)
    probs_v, _      = get_probabilities(model_vgg16,  test_loader)

    probs_list = [probs_r, probs_v]
    accs_list  = [acc_resnet, acc_vgg16]

    if model_vit is not None:
        probs_vit, _ = get_probabilities(model_vit, test_loader)
        probs_list.append(probs_vit)
        accs_list.append(acc_vit)

    # ── Soft Voting ──
    probs_soft = soft_voting_multi(probs_list)
    preds_soft = probs_soft.argmax(axis=1)
    metrics_soft = print_evaluation(y_true, preds_soft, "Ensemble — Soft Voting")
    plot_confusion_matrix(y_true, preds_soft,
                          title="Ensemble Soft Voting — Test",
                          save_path=str(OUTPUTS_DIR / "cm_ensemble_soft.png"))

    results = {"soft_voting": metrics_soft}

    # ── Weighted Voting ──
    if all(a is not None for a in accs_list):
        probs_w  = weighted_voting_multi(probs_list, accs_list)
        preds_w  = probs_w.argmax(axis=1)
        metrics_w = print_evaluation(y_true, preds_w, "Ensemble — Weighted Voting")
        plot_confusion_matrix(y_true, preds_w,
                              title="Ensemble Weighted Voting — Test",
                              save_path=str(OUTPUTS_DIR / "cm_ensemble_weighted.png"))
        results["weighted_voting"] = metrics_w

    return results


def predict_single(model_resnet, model_vgg16, img_tensor: torch.Tensor,
                   acc_resnet: float = None, acc_vgg16: float = None,
                   model_vit=None, acc_vit: float = None) -> dict:
    """
    Prédit la classe d'une image unique.
    img_tensor : (1, 3, 224, 224) sur CPU ou GPU.
    model_vit / acc_vit : optionnels — inclus dans l'ensemble si fournis.
    Retourne un dict avec class_name, confidence, all_probs.
    """
    img_tensor = img_tensor.to(DEVICE)

    models_and_accs = [(model_resnet, acc_resnet), (model_vgg16, acc_vgg16)]
    if model_vit is not None:
        models_and_accs.append((model_vit, acc_vit))

    probs_list, accs_list = [], []
    for mdl, acc in models_and_accs:
        mdl.eval()
        with torch.no_grad():
            p = F.softmax(mdl(img_tensor), dim=1).cpu().numpy()
        probs_list.append(p)
        accs_list.append(acc)

    if all(a is not None for a in accs_list):
        probs = weighted_voting_multi(probs_list, accs_list)[0]
    else:
        probs = soft_voting_multi(probs_list)[0]

    pred_idx = probs.argmax()
    return {
        "class_name":  CLASSES[pred_idx],
        "class_index": int(pred_idx),
        "confidence":  float(probs[pred_idx]),
        "all_probs":   {c: float(probs[i]) for i, c in enumerate(CLASSES)},
    }
