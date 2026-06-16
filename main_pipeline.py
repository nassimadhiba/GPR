"""
Orchestrateur principal du pipeline GPR.

Usage :
  python main_pipeline.py --mode train
  python main_pipeline.py --mode predict --image path/to/image.jpg
  python main_pipeline.py --mode evaluate
  python main_pipeline.py --mode full
"""

import argparse
import importlib
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import torch

# ── Ajout du répertoire racine au path ──
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from utils.common import CLASSES, DEVICE, MODELS_DIR, OUTPUTS_DIR

# Imports via importlib pour les modules dont le nom commence par un chiffre
_ds_mod   = importlib.import_module("01_preprocessing.dataset")
_fil_mod  = importlib.import_module("01_preprocessing.filters")
_aug_mod  = importlib.import_module("01_preprocessing.augmentation")
_rn_mod   = importlib.import_module("02_train_resnet.train")
_vg_mod   = importlib.import_module("03_train_vgg16.train")
_vit_mod  = importlib.import_module("09_train_vit.train")
_ens_mod  = importlib.import_module("04_ensemble.voting")
_xai_mod  = importlib.import_module("05_xai_features.feature_extractor")
_kb_mod    = importlib.import_module("06_rag_llm.knowledge_base")
_llm_mod   = importlib.import_module("06_rag_llm.llm_interpreter")
_agent_mod = importlib.import_module("06_rag_llm.bscan_agent")
_rep_mod   = importlib.import_module("07_report_generator.report")
_eval_mod = importlib.import_module("08_evaluation.evaluate")

build_loaders        = _ds_mod.build_loaders
collect_samples      = _ds_mod.collect_samples
preprocess_bscan     = _fil_mod.preprocess_bscan
VAL_TRANSFORMS       = _aug_mod.VAL_TRANSFORMS
build_resnet50       = _rn_mod.build_resnet50
train_resnet_main    = _rn_mod.main
run_epoch_resnet     = _rn_mod.run_epoch
build_vgg16          = _vg_mod.build_vgg16
train_vgg16_main     = _vg_mod.main
run_epoch_vgg        = _vg_mod.run_epoch
build_vit_b16        = _vit_mod.build_vit_b16
train_vit_main       = _vit_mod.main
run_epoch_vit        = _vit_mod.run_epoch
evaluate_ensemble    = _ens_mod.evaluate_ensemble
predict_single       = _ens_mod.predict_single
get_probabilities    = _ens_mod.get_probabilities
weighted_voting_multi = _ens_mod.weighted_voting_multi
extract_all_features = _xai_mod.extract_all_features
build_knowledge_base       = _kb_mod.build_knowledge_base
interpret_batch            = _llm_mod.interpret_batch
interpret_batch_with_agent = _agent_mod.interpret_batch_with_agent
generate_report            = _rep_mod.generate_report
evaluate_models      = _eval_mod.evaluate_models
evaluate_rag         = _eval_mod.evaluate_rag
build_ragas_samples  = _eval_mod.build_ragas_samples


# ─────────────────────────────────────────────
# Chargement des modèles sauvegardés
# ─────────────────────────────────────────────

def load_model(model_fn, checkpoint_name: str):
    ckpt = MODELS_DIR / checkpoint_name
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint introuvable : {ckpt}")
    checkpoint = torch.load(ckpt, map_location=DEVICE)
    model = model_fn(num_classes=len(CLASSES), freeze_backbone=False)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    val_acc = max(checkpoint.get("history_p2", {}).get("val_acc", [0.0]) or [0.0])
    return model, val_acc


def load_ensemble():
    """Charge ResNet50 + VGG16 (+ ViT si disponible) depuis leurs checkpoints."""
    model_r, acc_r = load_model(build_resnet50, "resnet50_gpr.pth")
    model_v, acc_v = load_model(build_vgg16,    "vgg16_gpr.pth")

    model_vit, acc_vit = None, None
    vit_ckpt = MODELS_DIR / "vit_b16_gpr.pth"
    if vit_ckpt.exists():
        model_vit, acc_vit = load_model(build_vit_b16, "vit_b16_gpr.pth")
        total = acc_r + acc_v + acc_vit
        print(f"Ensemble chargé — w_resnet={acc_r/total:.3f}  "
              f"w_vgg16={acc_v/total:.3f}  w_vit={acc_vit/total:.3f}")
    else:
        total = acc_r + acc_v
        print(f"Ensemble chargé — w_resnet={acc_r/total:.3f}  w_vgg16={acc_v/total:.3f}")

    return model_r, model_v, acc_r, acc_v, model_vit, acc_vit


# ─────────────────────────────────────────────
# Modes
# ─────────────────────────────────────────────

def mode_train():
    print("=" * 60)
    print("PHASE 1 — Entraînement ResNet50")
    print("=" * 60)
    train_resnet_main()

    print("\n" + "=" * 60)
    print("PHASE 2 — Entraînement VGG16")
    print("=" * 60)
    train_vgg16_main()

    print("\n" + "=" * 60)
    print("PHASE 3 — Entraînement ViT-B/16")
    print("=" * 60)
    train_vit_main()

    print("\nEntraînement terminé. Checkpoints dans :", MODELS_DIR)


def mode_predict(image_path: str, api_key: str = None, use_agent: bool = False):
    from PIL import Image as PILImage

    # ResNet50 uniquement pour la prédiction et le XAI
    model_resnet, _ = load_model(build_resnet50, "resnet50_gpr.pth")
    model_resnet.eval()

    img_np  = preprocess_bscan(image_path)
    img_pil = PILImage.fromarray((img_np * 255).astype("uint8"))
    tensor  = VAL_TRANSFORMS(img_pil).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        probs     = torch.softmax(model_resnet(tensor), dim=1)
        class_idx = probs.argmax(dim=1).item()

    prediction = {
        "class_index": class_idx,
        "class_name":  CLASSES[class_idx],
        "confidence":  probs[0, class_idx].item(),
        "all_probs":   {CLASSES[i]: round(probs[0, i].item(), 4)
                        for i in range(len(CLASSES))},
    }
    print(f"\nClassification ResNet50 : {prediction['class_name'].upper()} "
          f"({prediction['confidence']:.1%})")
    for cls, p in prediction["all_probs"].items():
        print(f"  P({cls}) = {p:.1%}")

    analysis = extract_all_features(image_path, model_resnet, prediction)

    build_knowledge_base(api_key=api_key)

    if use_agent:
        print("\n[Partie 2] Agent multimodal d'interprétation...")
        analyses = interpret_batch_with_agent([analysis], api_key=api_key)
        for a in analyses:
            a.setdefault("interpretation", a.get("agent_interpretation", ""))
    else:
        analyses = interpret_batch([analysis], api_key=api_key)

    generate_report(analyses)
    return analyses


def mode_evaluate(api_key: str = None):
    import torch.nn as nn
    import numpy as np

    model_r, model_v, acc_r, acc_v, model_vit, acc_vit = load_ensemble()

    _, _, test_loader, _ = build_loaders()
    criterion = nn.CrossEntropyLoss()

    _, _, y_true,  y_pred_r = run_epoch_resnet(model_r, test_loader, criterion, None, False)
    _, _, _,       y_pred_v = run_epoch_vgg(   model_v, test_loader, criterion, None, False)

    probs_r, _ = get_probabilities(model_r, test_loader)
    probs_v, _ = get_probabilities(model_v, test_loader)

    y_pred_vit = None
    probs_list = [probs_r, probs_v]
    accs_list  = [acc_r, acc_v]

    if model_vit is not None:
        _, _, _, y_pred_vit = run_epoch_vit(model_vit, test_loader, criterion, None, False)
        probs_vit, _ = get_probabilities(model_vit, test_loader)
        probs_list.append(probs_vit)
        accs_list.append(acc_vit)

    probs_ens  = weighted_voting_multi(probs_list, accs_list)
    y_pred_ens = probs_ens.argmax(axis=1).tolist()

    metrics = evaluate_models(y_true, y_pred_r, y_pred_v, y_pred_ens,
                              y_pred_vit=y_pred_vit)

    if api_key:
        print("\nÉvaluation RAG/RAGAS en cours...")
        data_dir = _ds_mod.DATA_DIR if hasattr(_ds_mod, "DATA_DIR") else None
        if data_dir is None:
            from utils.common import DATA_DIR as data_dir
        from PIL import Image as PILImage

        test_samples = collect_samples(data_dir / "test")[:5]
        if not test_samples:
            test_samples = collect_samples(data_dir)[:5]

        analyses = []
        for img_path, label in test_samples:
            img_np  = preprocess_bscan(img_path)
            img_pil = PILImage.fromarray((img_np * 255).astype("uint8"))
            tensor  = VAL_TRANSFORMS(img_pil).unsqueeze(0)
            pred    = predict_single(model_r, model_v, tensor, acc_r, acc_v,
                                     model_vit=model_vit, acc_vit=acc_vit)
            analysis = extract_all_features(img_path, model_r, pred)
            analyses.append(analysis)

        analyses = interpret_batch(analyses, api_key=api_key)
        qa_pairs = build_ragas_samples(analyses)
        evaluate_rag(qa_pairs)

    return metrics


def mode_full(api_key: str = None):
    mode_train()
    mode_evaluate(api_key=api_key)


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Pipeline GPR — Classification B-scan")
    parser.add_argument("--mode", choices=["train", "predict", "evaluate", "full"],
                        default=None)
    parser.add_argument("--image", type=str, default=None,
                        help="Chemin image pour mode=predict")
    parser.add_argument("--api-key", type=str, default=None,
                        help="Clé Anthropic API (sinon ANTHROPIC_API_KEY env)")
    parser.add_argument("--agent", action="store_true",
                        help="Partie 2 : utilise l'agent multimodal (vision + tools) au lieu du LLM texte")
    parser.add_argument("--rebuild-kb", action="store_true",
                        help="Force la reconstruction de la base RAG (utile après ajout de nouveaux PDFs)")
    args = parser.parse_args()

    print(f"Device : {DEVICE}")
    print(f"Mode   : {args.mode}\n")

    if args.rebuild_kb:
        from utils.common import OUTPUTS_DIR
        import shutil
        chroma_path = OUTPUTS_DIR / "chroma_db"
        if chroma_path.exists():
            shutil.rmtree(chroma_path)
            print("Base RAG supprimée — reconstruction en cours...")
        build_knowledge_base(force_rebuild=True, api_key=args.api_key)
        print("Base RAG reconstruite.")
        if args.mode is None:
            return

    if args.mode == "train":
        mode_train()
    elif args.mode == "predict":
        if not args.image:
            parser.error("--image requis pour le mode predict")
        mode_predict(args.image, api_key=args.api_key, use_agent=args.agent)
    elif args.mode == "evaluate":
        mode_evaluate(api_key=args.api_key)
    elif args.mode == "full":
        mode_full(api_key=args.api_key)


if __name__ == "__main__":
    main()
