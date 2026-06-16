"""
Extraction de features CNN multi-niveaux pour l'explication LLM.

Ce module extrait depuis le CNN :
  1. Embedding final (vecteur avant le classifier) → représentation sémantique
  2. Feature maps de la dernière couche conv → analyse spatiale
  3. Heatmap Grad-CAM → localisation de la région décisive
  4. Descripteurs physiques GPR dérivés (profondeur, forme, amplitude, texture...)
  5. Analyse de la distribution d'activation par quadrant → où le signal est fort

Toutes ces informations sont fusionnées dans un JSON structuré
prêt à être injecté dans le prompt du LLM.
"""

import sys
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.common import CLASSES, DEVICE, OUTPUTS_DIR
import importlib
_fil = importlib.import_module("01_preprocessing.filters")
_aug = importlib.import_module("01_preprocessing.augmentation")
preprocess_bscan = _fil.preprocess_bscan
VAL_TRANSFORMS   = _aug.VAL_TRANSFORMS


# ─────────────────────────────────────────────
# Hooks pour extraire les activations internes
# ─────────────────────────────────────────────

class FeatureHook:
    """Attache un forward hook à une couche et stocke sa sortie."""

    def __init__(self, layer: nn.Module):
        self.features = None
        self._hook = layer.register_forward_hook(
            lambda m, inp, out: setattr(self, "features", out.detach()))

    def remove(self):
        self._hook.remove()


def _get_hooks(model) -> dict:
    """
    Retourne un dict de hooks selon l'architecture.
    Clés : 'embedding', 'last_conv'
    """
    name = model.__class__.__name__
    if "ResNet" in name:
        return {
            "last_conv":  FeatureHook(model.layer4[-1]),
            "embedding":  FeatureHook(model.avgpool),
        }
    if "VGG" in name:
        return {
            "last_conv":  FeatureHook(model.features[-3]),   # dernière conv VGG
            "embedding":  FeatureHook(model.classifier[3]),  # ReLU après fc1
        }
    raise ValueError(f"Architecture non supportée : {name}")


# ─────────────────────────────────────────────
# Grad-CAM intégré
# ─────────────────────────────────────────────

def _gradcam(model, tensor: torch.Tensor, class_idx: int,
             target_layer: nn.Module) -> np.ndarray:
    """Retourne la heatmap Grad-CAM normalisée [0,1]."""
    grads = {}

    def save_grad(m, gi, go):
        grads["grad"] = go[0].detach()

    hook_f = target_layer.register_forward_hook(
        lambda m, inp, out: grads.update({"act": out.detach()}))
    hook_b = target_layer.register_full_backward_hook(save_grad)

    model.zero_grad()
    out = model(tensor)
    out[0, class_idx].backward()

    hook_f.remove()
    hook_b.remove()

    weights = grads["grad"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * grads["act"]).sum(dim=1, keepdim=True))
    cam = cam.squeeze().cpu().numpy()
    if cam.max() - cam.min() > 1e-8:
        cam = (cam - cam.min()) / (cam.max() - cam.min())
    return cam


def _target_layer(model):
    name = model.__class__.__name__
    if "ResNet" in name:
        return model.layer4[-1]
    if "VGG" in name:
        return model.features[-3]
    raise ValueError(name)


# ─────────────────────────────────────────────
# Analyse physique GPR depuis Grad-CAM
# ─────────────────────────────────────────────

def _analyze_gradcam(img_gray: np.ndarray, cam: np.ndarray) -> dict:
    """
    Extrait des descripteurs physiques GPR à partir de l'image et de la heatmap.
    img_gray : uint8 [0,255], shape (H, W)
    cam      : float [0,1],   shape (H, W) — après resize sur img_gray
    """
    H, W = img_gray.shape

    # ── Région active (cam > 0.5) ──
    mask = (cam > 0.5).astype(np.uint8)
    ys, xs = np.where(mask)

    depth_norm        = round(float(ys.mean() / H), 4)        if len(ys) > 0 else 0.5
    target_width_norm = round(float((xs.max()-xs.min()) / W), 4) if len(xs) > 1 else 0.0
    roi_pixels        = img_gray[mask == 1]
    amplitude_mean    = round(float(roi_pixels.mean() / 255.0), 4) if len(roi_pixels) > 0 else 0.0
    texture_std       = round(float(roi_pixels.std()  / 255.0), 4) if len(roi_pixels) > 0 else 0.0

    # ── Analyse fréquentielle ──
    col = img_gray[:, W // 2].astype(float)
    fft = np.abs(np.fft.rfft(col))
    dom_freq_norm = round(float(np.argmax(fft[1:]) + 1) / len(fft), 4)

    # ── Forme hyperbole ──
    height_roi     = float((ys.max()-ys.min()) / H) if len(ys) > 1 else 0.0
    hyperbola_ratio = round(height_roi / target_width_norm, 4) if target_width_norm > 0 else 0.0

    # ── Distribution par quadrant ──
    quadrants = {"top_left": 0, "top_right": 0, "bottom_left": 0, "bottom_right": 0}
    if len(ys) > 0:
        tl = ((ys < H/2) & (xs < W/2)).sum()
        tr = ((ys < H/2) & (xs >= W/2)).sum()
        bl = ((ys >= H/2) & (xs < W/2)).sum()
        br = ((ys >= H/2) & (xs >= W/2)).sum()
        total = max(len(ys), 1)
        quadrants = {
            "top_left":     round(float(tl / total), 3),
            "top_right":    round(float(tr / total), 3),
            "bottom_left":  round(float(bl / total), 3),
            "bottom_right": round(float(br / total), 3),
        }

    # ── Gradient vertical (profil de profondeur) ──
    cam_col = cam[:, W // 2]
    peak_depth = round(float(np.argmax(cam_col) / H), 4)

    return {
        "depth_normalized":         depth_norm,
        "peak_depth_normalized":    peak_depth,
        "target_width_normalized":  target_width_norm,
        "amplitude_mean":           amplitude_mean,
        "texture_std":              texture_std,
        "dominant_freq_normalized": dom_freq_norm,
        "hyperbola_ratio":          hyperbola_ratio,
        "active_coverage":          round(float(mask.sum()) / (H * W), 4),
        "activation_quadrants":     quadrants,
    }


# ─────────────────────────────────────────────
# Analyse de l'embedding CNN
# ─────────────────────────────────────────────

def _analyze_embedding(embedding: np.ndarray) -> dict:
    """
    Résume statistiquement le vecteur d'embedding (après avgpool/fc1).
    Retourne des descripteurs compréhensibles.
    """
    emb = embedding.flatten()
    activated = (emb > 0).sum()
    return {
        "embedding_dim":       int(len(emb)),
        "active_neurons_pct":  round(float(activated / len(emb)), 4),
        "mean_activation":     round(float(emb.mean()), 4),
        "max_activation":      round(float(emb.max()),  4),
        "activation_std":      round(float(emb.std()),  4),
        "energy":              round(float((emb ** 2).mean()), 4),
    }


# ─────────────────────────────────────────────
# Analyse des feature maps conv
# ─────────────────────────────────────────────

def _analyze_feature_maps(fmaps: np.ndarray) -> dict:
    """
    fmaps : (C, H, W) — feature maps de la dernière couche conv.
    Retourne des statistiques sur les canaux les plus actifs.
    """
    # Top-5 canaux les plus actifs en énergie
    channel_energy = (fmaps ** 2).mean(axis=(1, 2))
    top5_idx = channel_energy.argsort()[::-1][:5].tolist()

    # Carte de saillance (moyenne sur les canaux)
    saliency = fmaps.mean(axis=0)
    saliency_norm = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)

    # Position du pic de saillance (normalisée)
    peak_yx = np.unravel_index(saliency_norm.argmax(), saliency_norm.shape)
    H, W = saliency_norm.shape

    return {
        "top5_active_channels": [int(i) for i in top5_idx],
        "mean_channel_energy":  round(float(channel_energy.mean()), 4),
        "saliency_peak_y_norm": round(float(peak_yx[0] / H), 4),
        "saliency_peak_x_norm": round(float(peak_yx[1] / W), 4),
        "saliency_spread":      round(float(saliency_norm.std()), 4),
    }


# ─────────────────────────────────────────────
# Pipeline complet : image → JSON features
# ─────────────────────────────────────────────

def extract_all_features(image_path: str, model, prediction: dict,
                          save_overlay: bool = True) -> dict:
    """
    Extrait TOUTES les features CNN (Grad-CAM + embedding + feature maps)
    et retourne un dict JSON complet prêt pour le LLM.

    prediction : sortie de voting.predict_single()
    """
    model.eval()

    # ── Prétraitement ──
    img_np     = preprocess_bscan(image_path)
    img_uint8  = (img_np * 255).astype(np.uint8)
    img_gray   = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
    img_pil    = Image.fromarray(img_uint8)
    tensor     = VAL_TRANSFORMS(img_pil).unsqueeze(0).to(DEVICE)

    # ── Hooks ──
    hooks = _get_hooks(model)

    # ── Forward pass ──
    with torch.no_grad():
        _ = model(tensor)

    embedding_raw = hooks["embedding"].features.cpu().numpy()
    fmaps_raw     = hooks["last_conv"].features.cpu().numpy()[0]   # (C, H, W)
    for h in hooks.values():
        h.remove()

    # ── Grad-CAM ──
    tensor_grad = tensor.clone().requires_grad_(False)
    cam = _gradcam(model, tensor_grad, prediction["class_index"], _target_layer(model))
    cam_resized = cv2.resize(cam, (img_gray.shape[1], img_gray.shape[0]))

    # ── Overlay sauvegardé ──
    gradcam_path = None
    if save_overlay:
        heatmap = cv2.applyColorMap((cam_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        overlay = (0.5 * img_uint8 + 0.5 * heatmap).astype(np.uint8)
        import matplotlib.pyplot as plt
        stem = Path(image_path).stem
        gradcam_path = str(OUTPUTS_DIR / f"gradcam_{stem}.png")
        plt.imsave(gradcam_path, overlay)

    # ── Analyse ──
    physical   = _analyze_gradcam(img_gray, cam_resized)
    embedding  = _analyze_embedding(embedding_raw)
    fmap_stats = _analyze_feature_maps(fmaps_raw)

    return {
        "image_path":   image_path,
        "image_name":   Path(image_path).name,
        "prediction":   prediction,
        "gradcam_path": gradcam_path,
        "features": {
            "physical_gpr":   physical,
            "cnn_embedding":  embedding,
            "feature_maps":   fmap_stats,
        },
    }
