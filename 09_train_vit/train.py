"""
Fine-tuning ViT-B/16 sur images GPR en deux phases :
  Phase 1 — seul le classifier (heads.head) est entraînable
  Phase 2 — fine-tuning des 4 derniers blocs transformer + layer norm
"""

import sys
import copy
import time
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.common import (CLASSES, DEVICE, MODELS_DIR, OUTPUTS_DIR,
                           compute_class_weights, plot_confusion_matrix,
                           print_evaluation)
import importlib
_ds = importlib.import_module("01_preprocessing.dataset")
build_loaders = _ds.build_loaders


# ─────────────────────────────────────────────
# Modèle
# ─────────────────────────────────────────────

def build_vit_b16(num_classes: int = 3, freeze_backbone: bool = True):
    model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
    in_features = model.heads.head.in_features  # 768
    model.heads.head = nn.Sequential(
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(512, num_classes),
    )
    for p in model.heads.parameters():
        p.requires_grad = True
    return model.to(DEVICE)


def unfreeze_vit_blocks(model, num_blocks: int = 4):
    """Dégèle les derniers num_blocks blocs transformer + layer norm finale."""
    blocks = list(model.encoder.layers.children())
    for block in blocks[-num_blocks:]:
        for p in block.parameters():
            p.requires_grad = True
    for p in model.encoder.ln.parameters():
        p.requires_grad = True
    for p in model.heads.parameters():
        p.requires_grad = True


# ─────────────────────────────────────────────
# Boucle d'entraînement
# ─────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, is_train: bool):
    model.train() if is_train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for imgs, labels in tqdm(loader, leave=False):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            if is_train:
                optimizer.zero_grad()
            out  = model(imgs)
            loss = criterion(out, labels)
            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            preds = out.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += imgs.size(0)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    return total_loss / total, correct / total, all_labels, all_preds


def train_phase(model, train_loader, val_loader, criterion,
                lr: float, epochs: int, phase_name: str,
                patience: int = 7, min_delta: float = 1e-4):
    # AdamW + weight_decay adapté aux transformers
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc, best_state = 0.0, None
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    no_improve = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc, _, _ = run_epoch(model, train_loader, criterion, optimizer, True)
        vl_loss, vl_acc, _, _ = run_epoch(model, val_loader,   criterion, None,      False)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(vl_acc)

        print(f"[{phase_name}] Ep {epoch:02d}/{epochs}  "
              f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f}  "
              f"val_loss={vl_loss:.4f} val_acc={vl_acc:.4f}  "
              f"({time.time()-t0:.1f}s)")

        if vl_acc > best_val_acc + min_delta:
            best_val_acc = vl_acc
            best_state   = copy.deepcopy(model.state_dict())
            no_improve   = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  ⏹ Early stopping — epoch {epoch} (pas d'amélioration depuis {patience} epochs)")
                break

    model.load_state_dict(best_state)
    print(f"  → meilleure val_acc phase {phase_name}: {best_val_acc:.4f}")
    return model, history


# ─────────────────────────────────────────────
# Point d'entrée
# ─────────────────────────────────────────────

def main(batch_size=16, epochs_p1=10, epochs_p2=20, lr_p1=1e-3, lr_p2=5e-5):
    train_loader, val_loader, test_loader, train_labels = build_loaders(batch_size)
    class_weights = compute_class_weights(train_labels)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # ── Phase 1 : head seul ──
    model = build_vit_b16(freeze_backbone=True)
    model, h1 = train_phase(model, train_loader, val_loader, criterion,
                            lr_p1, epochs_p1, "P1-freeze")

    # ── Phase 2 : 4 derniers blocs + head ──
    unfreeze_vit_blocks(model, num_blocks=4)
    model, h2 = train_phase(model, train_loader, val_loader, criterion,
                            lr_p2, epochs_p2, "P2-finetune")

    # ── Évaluation finale ──
    _, _, y_true, y_pred = run_epoch(model, test_loader, criterion, None, False)
    print_evaluation(y_true, y_pred, "ViT-B/16")
    plot_confusion_matrix(y_true, y_pred, "ViT-B/16 — Test",
                          save_path=str(OUTPUTS_DIR / "cm_vit_b16.png"))

    # ── Sauvegarde ──
    save_path = MODELS_DIR / "vit_b16_gpr.pth"
    torch.save({"model_state": model.state_dict(),
                "classes": CLASSES,
                "history_p1": h1,
                "history_p2": h2}, save_path)
    print(f"Modèle sauvegardé : {save_path}")
    return model


if __name__ == "__main__":
    main()
