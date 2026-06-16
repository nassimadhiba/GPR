"""
Base de connaissances ChromaDB — interface RAG GPR.
Compatible avec la base construite par rag.ipynb (Kaggle) :
  col_text   : 4965 docs SBERT (all-MiniLM-L6-v2, dim=384)
  col_images : 1267 docs CLIP  (ViT-B-32, dim=512)
  col_pairs  :  636 paires image↔texte
"""

import sys
from pathlib import Path
from typing import Optional, List, Dict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.common import OUTPUTS_DIR

# Chemins ChromaDB essayés dans l'ordre
_CHROMA_CANDIDATES = [
    Path('/content/chroma_db'),       # copie locale Colab (cellule RAG)
    OUTPUTS_DIR / 'chroma_gpr_v3',   # chemin général
]

_client   = None
_col_text = None
_col_img  = None
_built    = False

# Poids retrieval hybride (identiques à rag.ipynb)
_ALPHA_TEXT  = 0.6
_ALPHA_IMAGE = 0.4

# SBERT — chargé à la demande
_sbert_tok   = None
_sbert_model = None

# CLIP — chargé à la demande
_clip_model = None
_clip_tok   = None
_clip_dev   = None


# ─────────────────────────────────────────────
# Embeddings (même code que rag.ipynb)
# ─────────────────────────────────────────────

def _load_sbert():
    global _sbert_tok, _sbert_model
    if _sbert_model is not None:
        return
    from transformers import AutoTokenizer, AutoModel
    _sbert_tok   = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    _sbert_model = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    _sbert_model.eval()


def _emb_sbert(text: str) -> list:
    import torch
    import torch.nn.functional as F
    _load_sbert()
    enc = _sbert_tok(text, padding=True, truncation=True,
                     max_length=256, return_tensors="pt")
    with torch.no_grad():
        out = _sbert_model(**enc)
    mask   = enc["attention_mask"].unsqueeze(-1).expand(out[0].size()).float()
    pooled = torch.sum(out[0] * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)
    return F.normalize(pooled, p=2, dim=1)[0].tolist()


def _load_clip():
    global _clip_model, _clip_tok, _clip_dev
    if _clip_model is not None:
        return
    import torch, open_clip
    _clip_dev   = "cuda" if torch.cuda.is_available() else "cpu"
    _clip_model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai"
    )
    _clip_tok   = open_clip.get_tokenizer("ViT-B-32")
    _clip_model = _clip_model.to(_clip_dev).eval()


def _emb_clip_text(text: str) -> list:
    import torch
    import torch.nn.functional as F
    _load_clip()
    tokens = _clip_tok([text[:77]])
    with torch.no_grad():
        v = _clip_model.encode_text(tokens.to(_clip_dev)).squeeze()
    return F.normalize(v, dim=0).cpu().tolist()


# ─────────────────────────────────────────────
# Connexion ChromaDB
# ─────────────────────────────────────────────

def _try_load(path: Path) -> bool:
    global _client, _col_text, _col_img
    try:
        import chromadb
        client = chromadb.PersistentClient(path=str(path))
        names  = [c.name for c in client.list_collections()]
        if "gpr_text" not in names:
            return False
        _client   = client
        _col_text = client.get_collection("gpr_text")
        _col_img  = client.get_collection("gpr_images") if "gpr_images" in names else None
        n_img = _col_img.count() if _col_img else 0
        print(f"[RAG] Base chargée : {path.name} — "
              f"text:{_col_text.count()} | img:{n_img}")
        return True
    except Exception as e:
        print(f"[RAG] {path.name} inaccessible : {e}")
        return False


def build_knowledge_base(force_rebuild: bool = False) -> None:
    global _built
    if _built and not force_rebuild:
        return
    for p in _CHROMA_CANDIDATES:
        if p.exists() and _try_load(p):
            _built = True
            return
    print("[RAG] Aucune base ChromaDB trouvée — retrieval désactivé.")
    _built = True


# ─────────────────────────────────────────────
# Mapping filter_class → filtre ChromaDB
# (metadata Kaggle : folder="cavity"|"general")
# ─────────────────────────────────────────────

def _make_where(filter_class: Optional[str]) -> Optional[dict]:
    if not filter_class:
        return None
    mapping = {
        "cavity":    {"folder": "cavity"},
        "general":   {"folder": "general"},
        "intact":    {"source": "intact.txt"},
        "utilities": {"source": "utilities.txt"},
    }
    return mapping.get(filter_class)


# ─────────────────────────────────────────────
# retrieve_with_metadata  (SBERT + CLIP hybride)
# ─────────────────────────────────────────────

def retrieve_with_metadata(
    query: str,
    n_results: int = 3,
    filter_class: Optional[str] = None,
) -> List[Dict]:
    """
    Retourne une liste de dicts {text, source, class, type, score}.
    Requête hybride : SBERT sur col_text + CLIP sur col_images.
    """
    build_knowledge_base()
    if _col_text is None:
        return []

    where = _make_where(filter_class)
    hits: List[Dict] = []

    # ── Texte (SBERT) ──
    try:
        emb_t = _emb_sbert(query)
        n     = min(n_results, _col_text.count())
        if n > 0:
            kw = {
                "query_embeddings": [emb_t],
                "n_results":        n,
                "include":          ["documents", "metadatas", "distances"],
            }
            if where:
                kw["where"] = where
            res = _col_text.query(**kw)
            for d, m, dist in zip(res["documents"][0],
                                  res["metadatas"][0],
                                  res["distances"][0]):
                hits.append({
                    "text":   d,
                    "source": m.get("source", ""),
                    "class":  m.get("folder", "general"),
                    "type":   m.get("type", "text"),
                    "score":  _ALPHA_TEXT * (1 - dist),
                })
    except Exception as e:
        print(f"[RAG] text query error: {e}")
        if filter_class:
            return retrieve_with_metadata(query, n_results=n_results)

    # ── Image (CLIP) — optionnel ──
    if _col_img is not None:
        try:
            emb_c = _emb_clip_text(query)
            n_img = min(n_results, _col_img.count())
            if n_img > 0:
                kw_img = {
                    "query_embeddings": [emb_c],
                    "n_results":        n_img,
                    "include":          ["documents", "metadatas", "distances"],
                }
                if where:
                    kw_img["where"] = where
                res_img = _col_img.query(**kw_img)
                for d, m, dist in zip(res_img["documents"][0],
                                      res_img["metadatas"][0],
                                      res_img["distances"][0]):
                    hits.append({
                        "text":   d,
                        "source": m.get("source", ""),
                        "class":  m.get("folder", "general"),
                        "type":   "image",
                        "score":  _ALPHA_IMAGE * (1 - dist),
                    })
        except Exception:
            pass  # CLIP optionnel — ne bloque pas

    # Trier par score et dédupliquer
    hits.sort(key=lambda x: x["score"], reverse=True)
    seen, unique = set(), []
    for h in hits:
        key = h["text"][:60]
        if key not in seen:
            seen.add(key)
            unique.append(h)
            if len(unique) >= n_results:
                break

    return [{**h, "score": round(h["score"], 4)} for h in unique]


def retrieve(query: str, n_results: int = 3) -> List[str]:
    return [r["text"] for r in retrieve_with_metadata(query, n_results=n_results)]
