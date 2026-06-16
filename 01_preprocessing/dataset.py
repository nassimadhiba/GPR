"""
Dataset PyTorch pour images B-scan GPR.

Structure attendue du dataset :
  dataset/
    train/
      cavity/      *.jpg|*.png
      intact/
      utilities/
    val/
      ...
    test/
      ...
"""

import sys
from pathlib import Path
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.common import CLASS_TO_IDX, CLASSES, DATA_DIR
from .filters import preprocess_bscan
from .augmentation import TRAIN_TRANSFORMS, VAL_TRANSFORMS


class GPRDataset(Dataset):
    """Dataset chargé depuis un répertoire structuré par classe."""

    def __init__(self, samples: list, transform=None):
        """
        samples : liste de (path_str, label_int)
        transform : torchvision.transforms à appliquer sur l'image PIL
        """
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        # Prétraitement bas niveau (filtre + CLAHE) → numpy float32 RGB [0,1]
        img_np = preprocess_bscan(path)
        # Conversion PIL pour torchvision
        img_pil = Image.fromarray((img_np * 255).astype("uint8"))
        if self.transform:
            img_pil = self.transform(img_pil)
        return img_pil, label


def collect_samples(split_dir: Path) -> list:
    """
    Retourne [(path_str, label_int), ...] pour un répertoire split.
    Gère les variantes de noms de dossiers :
      cavities / cavity → 'cavity'
      Utilities / utilities → 'utilities'
      intact → 'intact'
    """
    # Mapping nom_dossier → nom_classe canonique
    FOLDER_MAP = {
        "cavities":  "cavity",
        "cavity":    "cavity",
        "intact":    "intact",
        "utilities": "utilities",
        "Utilities": "utilities",
    }

    samples = []
    for folder in split_dir.iterdir():
        if not folder.is_dir():
            continue
        cls = FOLDER_MAP.get(folder.name)
        if cls is None:
            continue
        seen = set()
        for p in folder.iterdir():
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp") and p not in seen:
                seen.add(p)
                samples.append((str(p), CLASS_TO_IDX[cls]))
    return samples


def build_loaders(batch_size: int = 16, num_workers: int = 0):
    """
    Construit les DataLoaders train/val/test.
    Si dataset/train|val|test n'existe pas, effectue un split 70/15/15
    depuis dataset/ directement.
    """
    train_dir = DATA_DIR / "train"
    val_dir   = DATA_DIR / "val"
    test_dir  = DATA_DIR / "test"

    if train_dir.exists():
        train_samples = collect_samples(train_dir)
        val_samples   = collect_samples(val_dir)   if val_dir.exists()  else []
        test_samples  = collect_samples(test_dir)  if test_dir.exists() else []
    else:
        # Split automatique depuis dataset/cavity, dataset/intact, dataset/utilities
        all_samples = collect_samples(DATA_DIR)
        labels = [s[1] for s in all_samples]
        train_s, tmp_s, _, tmp_l = train_test_split(
            all_samples, labels, test_size=0.30, stratify=labels, random_state=42)
        val_s, test_s = train_test_split(
            tmp_s, test_size=0.50, stratify=tmp_l, random_state=42)
        train_samples, val_samples, test_samples = train_s, val_s, test_s

    train_ds = GPRDataset(train_samples, transform=TRAIN_TRANSFORMS)
    val_ds   = GPRDataset(val_samples,   transform=VAL_TRANSFORMS)
    test_ds  = GPRDataset(test_samples,  transform=VAL_TRANSFORMS)

    loader_kw = dict(batch_size=batch_size, num_workers=num_workers,
                     pin_memory=torch.cuda.is_available())
    train_loader = DataLoader(train_ds, shuffle=True,  **loader_kw)
    val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kw)
    test_loader  = DataLoader(test_ds,  shuffle=False, **loader_kw)

    print(f"Dataset  — train: {len(train_ds)}  val: {len(val_ds)}  test: {len(test_ds)}")
    return train_loader, val_loader, test_loader, [s[1] for s in train_samples]
