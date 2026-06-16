"""
FastAPI server — GPR B-scan analysis pipeline.
Run: uvicorn api:app --reload --port 8000
"""
import sys
import os
import importlib
import base64
import shutil
import tempfile
from pathlib import Path
from typing import Optional

import torch
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from PIL import Image as PILImage

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from utils.common import CLASSES, DEVICE, MODELS_DIR, OUTPUTS_DIR, DATA_DIR

_fil_mod   = importlib.import_module("01_preprocessing.filters")
_aug_mod   = importlib.import_module("01_preprocessing.augmentation")
_rn_mod    = importlib.import_module("02_train_resnet.train")
_xai_mod   = importlib.import_module("05_xai_features.feature_extractor")
_agent_mod = importlib.import_module("06_rag_llm.bscan_agent")

preprocess_bscan     = _fil_mod.preprocess_bscan
VAL_TRANSFORMS       = _aug_mod.VAL_TRANSFORMS
build_resnet50       = _rn_mod.build_resnet50
extract_all_features = _xai_mod.extract_all_features
interpret_with_agent = _agent_mod.interpret_with_agent

app = FastAPI(title="GPR B-scan API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
model_resnet = None


def _load_model():
    global model_resnet
    ckpt = MODELS_DIR / "resnet50_gpr.pth"
    if not ckpt.exists():
        print(f"[WARNING] Checkpoint introuvable : {ckpt}")
        return
    checkpoint = torch.load(ckpt, map_location=DEVICE)
    m = build_resnet50(num_classes=len(CLASSES), freeze_backbone=False)
    m.load_state_dict(checkpoint["model_state"])
    m.eval()
    model_resnet = m
    print(f"[OK] ResNet50 chargé sur {DEVICE}")


@app.on_event("startup")
async def startup():
    _load_model()


def _to_b64(path: str) -> Optional[str]:
    p = Path(path)
    if not p.exists():
        return None
    return base64.b64encode(p.read_bytes()).decode()


def _run_pipeline(image_path: str) -> dict:
    if model_resnet is None:
        raise HTTPException(503, "Modèle ResNet50 non chargé — vérifiez models/resnet50_gpr.pth")

    img_np  = preprocess_bscan(image_path)
    img_pil = PILImage.fromarray((img_np * 255).astype("uint8"))
    tensor  = VAL_TRANSFORMS(img_pil).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        probs     = torch.softmax(model_resnet(tensor), dim=1)
        class_idx = probs.argmax(dim=1).item()

    prediction = {
        "class_index": class_idx,
        "class_name":  CLASSES[class_idx],
        "confidence":  float(probs[0, class_idx]),
        "all_probs":   {CLASSES[i]: round(float(probs[0, i]), 4) for i in range(len(CLASSES))},
    }

    analysis = extract_all_features(image_path, model_resnet, prediction)

    api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    result = interpret_with_agent(
        image_path=analysis["image_path"],
        gradcam_path=analysis.get("gradcam_path"),
        prediction=prediction,
        features=analysis["features"],
        api_key=api_key,
    )

    return {
        "prediction":     prediction,
        "interpretation": result["interpretation"],
        "iterations":     result["iterations"],
        "orig_img":       _to_b64(image_path),
        "gcam_img":       _to_b64(analysis.get("gradcam_path") or ""),
    }


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/images")
async def get_images():
    """Liste toutes les images du dataset avec leur classe."""
    images = []
    if not DATA_DIR.exists():
        return images
    for class_dir in sorted(DATA_DIR.iterdir()):
        if not class_dir.is_dir():
            continue
        cls = class_dir.name
        for img_path in sorted(class_dir.rglob("*")):
            if img_path.suffix.lower() in SUPPORTED_EXTS:
                images.append({"label": f"[{cls}] {img_path.name}", "path": str(img_path)})
    return images


class AnalyzeRequest(BaseModel):
    path: str


@app.post("/analyze")
async def analyze(req: AnalyzeRequest):
    """Analyse une image existante par son chemin absolu."""
    p = Path(req.path)
    if not p.exists() or p.suffix.lower() not in SUPPORTED_EXTS:
        raise HTTPException(404, f"Image introuvable ou format non supporté : {req.path}")
    return _run_pipeline(str(p))


@app.post("/upload_analyze")
async def upload_analyze(file: UploadFile = File(...)):
    """Upload une image et l'analyse immédiatement."""
    suffix = Path(file.filename).suffix.lower()
    if suffix not in SUPPORTED_EXTS:
        raise HTTPException(400, f"Format non supporté : {suffix}")

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=str(OUTPUTS_DIR))
    try:
        shutil.copyfileobj(file.file, tmp)
        tmp.close()
        result = _run_pipeline(tmp.name)
        result["path"] = tmp.name
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, str(e))
