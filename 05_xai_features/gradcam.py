"""
Grad-CAM pour ResNet50 et VGG16 + extraction de features physiques GPR.

Sorties :
  - Image annotée avec heatmap Grad-CAM
  - Dictionnaire JSON de features physiques extraites automatiquement
"""

import sys
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.common import CLASSES, DEVICE, OUTPUTS_DIR
import importlib
_filters = importlib.import_module("01_preprocessing.filters")
_aug     = importlib.import_module("01_preprocessing.augmentation")
preprocess_bscan = _filters.preprocess_bscan
VAL_TRANSFORMS   = _aug.VAL_TRANSFORMS


# ─────────────────────────────────────────────
# Grad-CAM
# ─────────────────────────────────────────────

class GradCAM:
    """Implémentation Grad-CAM compatible ResNet50 et VGG16."""

    def __init__(self, model, target_layer: torch.nn.Module):
        self.model = model
        self.gradients = None
        self.activations = None
        self._hooks = []
        self._register_hooks(target_layer)

    def _register_hooks(self, layer):
        self._hooks.append(
            layer.register_forward_hook(
                lambda m, inp, out: setattr(self, "activations", out.detach())))
        self._hooks.append(
            layer.register_full_backward_hook(
                lambda m, grad_in, grad_out: setattr(self, "gradients", grad_out[0].detach())))

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()

    def __call__(self, img_tensor: torch.Tensor, class_idx: int = None) -> np.ndarray:
        """
        Retourne la heatmap Grad-CAM normalisée [0,1] de taille (H, W).
        img_tensor : (1, 3, 224, 224)
        """
        self.model.eval()
        img_tensor = img_tensor.to(DEVICE).requires_grad_(False)

        logits = self.model(img_tensor)
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        self.model.zero_grad()
        logits[0, class_idx].backward()

        # GAP des gradients sur les dimensions spatiales
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, H, W)
        cam = F.relu(cam)
        cam = cam.squeeze().cpu().numpy()

        # Normalisation
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        return cam


def get_target_layer(model):
    """Retourne la dernière couche conv selon l'architecture."""
    name = model.__class__.__name__
    if "ResNet" in name:
        return model.layer4[-1]
    if "VGG" in name:
        return model.features[-1]
    raise ValueError(f"Architecture non supportée : {name}")


def overlay_gradcam(original_img_rgb: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """Superpose la heatmap Grad-CAM sur l'image originale (uint8 RGB)."""
    h, w = original_img_rgb.shape[:2]
    cam_resized = cv2.resize(cam, (w, h))
    heatmap = cv2.applyColorMap((cam_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = (0.5 * original_img_rgb.astype(float) +
               0.5 * heatmap.astype(float)).astype(np.uint8)
    return overlay


# ─────────────────────────────────────────────
# Extraction de features physiques GPR
# ─────────────────────────────────────────────

def extract_physical_features(image_path: str, cam: np.ndarray) -> dict:
    """
    Extrait des descripteurs physiques et fréquentiels à partir de l'image GPR
    et de la heatmap Grad-CAM.

    Retourne un dict JSON-sérialisable.
    """
    img_gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    h, w = img_gray.shape

    # ── Région active (Grad-CAM > 0.5) ──
    cam_r = cv2.resize(cam, (w, h))
    mask  = (cam_r > 0.5).astype(np.uint8)
    ys, xs = np.where(mask)

    # Profondeur (axe vertical normalisé, 0=surface)
    depth_norm = float(ys.mean() / h) if len(ys) > 0 else 0.5

    # Largeur de la cible (pixels → normalisé)
    target_width_norm = float((xs.max() - xs.min()) / w) if len(xs) > 1 else 0.0

    # Amplitude (intensité moyenne dans la région active)
    roi_pixels = img_gray[mask == 1]
    amplitude_mean = float(roi_pixels.mean() / 255.0) if len(roi_pixels) > 0 else 0.0

    # ── Analyse fréquentielle (FFT colonne centrale) ──
    col_center = img_gray[:, w // 2].astype(float)
    fft_mag = np.abs(np.fft.rfft(col_center))
    dominant_freq_idx = int(np.argmax(fft_mag[1:]) + 1)
    dominant_freq_norm = float(dominant_freq_idx / len(fft_mag))

    # ── Texture (écart-type local sur région active) ──
    texture_std = float(roi_pixels.std() / 255.0) if len(roi_pixels) > 0 else 0.0

    # ── Forme hyperbole : rapport hauteur/largeur de la région active ──
    height_roi = float((ys.max() - ys.min()) / h) if len(ys) > 1 else 0.0
    hyperbola_ratio = float(height_roi / target_width_norm) if target_width_norm > 0 else 0.0

    return {
        "depth_normalized":       round(depth_norm, 4),
        "target_width_normalized": round(target_width_norm, 4),
        "amplitude_mean":          round(amplitude_mean, 4),
        "texture_std":             round(texture_std, 4),
        "dominant_freq_normalized": round(dominant_freq_norm, 4),
        "hyperbola_ratio":         round(hyperbola_ratio, 4),
        "active_region_coverage":  round(float(mask.sum()) / (h * w), 4),
    }


# ─────────────────────────────────────────────
# Pipeline complet pour une image
# ─────────────────────────────────────────────

def analyze_image(image_path: str, model, prediction: dict,
                  save_overlay: bool = True) -> dict:
    """
    Applique Grad-CAM, extrait les features et retourne le JSON complet.

    prediction : sortie de voting.predict_single()
    """
    # Prétraitement → tensor
    img_np  = preprocess_bscan(image_path)
    img_pil = Image.fromarray((img_np * 255).astype("uint8"))
    tensor  = VAL_TRANSFORMS(img_pil).unsqueeze(0)

    # Grad-CAM
    target_layer = get_target_layer(model)
    gcam = GradCAM(model, target_layer)
    cam  = gcam(tensor, class_idx=prediction["class_index"])
    gcam.remove_hooks()

    # Overlay
    img_orig_uint8 = (img_np * 255).astype(np.uint8)
    overlay = overlay_gradcam(img_orig_uint8, cam)

    if save_overlay:
        stem = Path(image_path).stem
        out_path = OUTPUTS_DIR / f"gradcam_{stem}.png"
        plt.imsave(str(out_path), overlay)
        print(f"Overlay sauvegardé : {out_path}")

    # Features physiques
    features = extract_physical_features(image_path, cam)

    return {
        "image_path":  image_path,
        "prediction":  prediction,
        "features":    features,
        "gradcam_path": str(OUTPUTS_DIR / f"gradcam_{Path(image_path).stem}.png")
        if save_overlay else None,
    }
