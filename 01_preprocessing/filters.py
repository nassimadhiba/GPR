"""
Prétraitement bas niveau des images B-scan GPR.

Pipeline appliqué à chaque image :
  1. Lecture en niveaux de gris
  2. Filtre médian  → supprime le bruit impulsionnel (sel & poivre)
  3. Filtre gaussien → lisse le bruit gaussien
  4. CLAHE           → améliore le contraste local (critique pour les hyperboles GPR)
  5. Redimensionnement à 224×224
  6. Conversion RGB (backbone ImageNet attend 3 canaux)
  7. Normalisation [0, 1]
"""

import cv2
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.common import IMG_SIZE


def preprocess_bscan(image_path: str) -> np.ndarray:
    """
    Retourne un tableau float32 RGB normalisé [0,1] de taille IMG_SIZE.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Image introuvable : {image_path}")

    img = cv2.medianBlur(img, ksize=3)
    img = cv2.GaussianBlur(img, ksize=(3, 3), sigmaX=1.0)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img = clahe.apply(img)

    img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_LINEAR)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return img_rgb.astype(np.float32) / 255.0
