from __future__ import annotations

import os
import json
from typing import List, Optional, Dict, Any, Tuple

import numpy as np
import faiss
from fastapi import FastAPI, HTTPException
app = FastAPI()
from pydantic import BaseModel, Field

from .ctgov import search_studies, to_trial_card
from .vectorstore import init_db, upsert_trials
from .schemas import EligibilityScreen

# Optional: LLM screener
LLM_ENABLED = bool(os.getenv("OPENAI_API_KEY"))
try:
    from .eligibility_llm import screen_eligibility_llm
except Exception:
    screen_eligibility_llm = None
    LLM_ENABLED = False

# Embeddings model
from sentence_transformers import SentenceTransformer

app = FastAPI(title="Clinical Trial Matching Copilot", version="0.1.0")

DATA_DIR = os.getenv("DATA_DIR", "data")
DB_PATH = os.path.join(DATA_DIR, "trials.sqlite")
FAISS_PATH = os.path.join(DATA_DIR, "faiss.index")
META_PATH = os.path.join(DATA_DIR, "faiss_meta.json")

os.makedirs(DATA_DIR, exist_ok=True)

# In-memory runtime state (simple MVP)
_embedder: Optional[SentenceTransformer] = None
_index: Optional[faiss.Index] = None
_meta: Optional[List[Dict[str, Any]]] = None  # parallel array to FAISS vectors


# -------------------------
# Request/Response Schemas
# -------------------------
class IngestRequest(BaseModel):
    condition: str = Field(default="Non-Small Cell Lung Cancer")
    page_size: int = Field(default=200, ge=1, le=1000)


class IngestResponse(BaseModel):
    condition: str
    fetched: int
    stored: int


class MatchRequest(BaseModel):
    patient_summary: str
    top_k: int = Field(default=15, ge=1, le=50)
    screen_top_n: int = Field(default=7, ge=1, le=20)


class TrialMatch(BaseModel):
    nctId: str
    title: str
    overallStatus: str
    similarity: float
    screen: EligibilityScreen


class MatchResponse(BaseModel):
    patient_summary: str
    matches: List[TrialMatch]


# -------------------------
# Utilities
# -------------------------
def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _embedder


def trial_to_doc(t: Dict[str, Any]) -> str:
    # What we embed and retrieve on
    title = (t.get("title") or "").strip()
    status = (t.get("overallStatus") or "").strip()
    elig = (t.get("eligibilityText") or "").strip()
    return f"Title: {title}\nStatus: {status}\nEligibility: {elig}"


def build_index(trials: List[Dict[str, Any]]) -> Tuple[faiss.Index, List[Dict[str, Any]]]:
    """
    Build an in-memory FAISS index and metadata list aligned to vectors.
    """
    embedder = get_embedder()
    docs = [trial_to_doc(t) for t in trials]
    embs = embedder.encode(docs, normalize_embeddings=True, show_progress_bar=False)
    embs = np.asarray(embs, dtype=np.float32)

    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs)

    meta = [{"nctId": t["nctId"]} for t in trials]
    return index, meta


def search_index(query: str, top_k: int) -> List[Tuple[float, int]]:
    """
    Return list of (score, idx) into meta/trials.
    """
    if _index is None or _meta is None:
        raise RuntimeError("Index not built. Run /ingest first.")

    embedder = get_embedder()
    q = embedder.encode([query], normalize_embeddings=True, show_progress_bar=False)
    q = np.asarray(q, dtype=np.float32)

    scores, ids = _index.search(q, top_k)
    out: List[Tuple[float, int]] = []
    for s, i in zip(scores[0], ids[0]):
        if i == -1:
            continue
        out.append((float(s), int(i)))
    return out


def conservative_fallback_screen() -> EligibilityScreen:
    return EligibilityScreen(
        verdict="UNCLEAR",
        confidence=0.35,
        reasons=["Insufficient information to determine eligibility (fallback)."],
        missing_info_questions=["Confirm key inclusion/exclusion criteria manually."],
        hard_exclusions_found=[],
        evidence_quotes=[],
    )


def screen_trial(patient_summary: str, trial: Dict[str, Any]) -> EligibilityScreen:
    """
    Uses LLM if configured, otherwise returns a conservative fallback.
    You can later plug in rules-based screening here too.
    """
    if LLM_ENABLED and screen_eligibility_llm is not None:
        return screen_eligibility_llm(
            patient_summary=patient_summary,
            trial_title=trial.get("title") or "",
            eligibility_text=trial.get("eligibilityText") or "",
        )
    return conservative_fallback_screen()


def load_trials_from_db() -> List[Dict[str, Any]]:
    """
    Load stored trials from SQLite.
    We stored raw_json in vectorstore.py; we’ll read it back.
    """
    import sqlite3

    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    cur.execute("SELECT raw_json FROM trials")
    rows = cur.fetchall()
    con.close()

    trials: List[Dict[str, Any]] = []
    for (raw,) in rows:
        try:
            trials.append(json.loads(raw))
        except Exception:
            continue

    # Keep only those with eligibility text
    trials = [t for t in trials if (t.get("eligibilityText") or "").strip()]
    return trials


def persist_index(index: faiss.Index, meta: List[Dict[str, Any]]) -> None:
    faiss.write_index(index, FAISS_PATH)
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f)


def load_index_if_exists() -> None:
    global _index, _meta
    if os.path.exists(FAISS_PATH) and os.path.exists(META_PATH):
        _index = faiss.read_index(FAISS_PATH)
        with open(META_PATH, "r", encoding="utf-8") as f:
            _meta = json.load(f)


# -------------------------
# Startup
# -------------------------
@app.on_event("startup")
def startup():
    init_db(DB_PATH)
    load_index_if_exists()


# -------------------------
# Routes
# -------------------------
@app.get("/health")
def health():
    return {
        "ok": True,
        "llm_enabled": LLM_ENABLED,
        "index_loaded": _index is not None,
    }


@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest):
    # 1) fetch studies
    studies = search_studies(condition=req.condition, page_size=req.page_size)
    trials = [to_trial_card(s) for s in studies]
    trials = [t for t in trials if t.get("nctId") and (t.get("eligibilityText") or "").strip()]

    if not trials:
        raise HTTPException(status_code=404, detail="No trials found with eligibility text.")

    # 2) store in sqlite
    upsert_trials(DB_PATH, trials)

    # 3) build FAISS index from DB (single source of truth)
    all_trials = load_trials_from_db()
    index, meta = build_index(all_trials)

    global _index, _meta
    _index, _meta = index, meta

    persist_index(index, meta)

    return IngestResponse(condition=req.condition, fetched=len(studies), stored=len(trials))


@app.post("/match", response_model=MatchResponse)
def match(req: MatchRequest):
    if not req.patient_summary.strip():
        raise HTTPException(status_code=400, detail="patient_summary is required.")

    # Load trials list from DB so we can map index hits → actual trial data
    trials = load_trials_from_db()
    if not trials:
        raise HTTPException(status_code=400, detail="No trials stored. Run /ingest first.")

    hits = search_index(req.patient_summary, req.top_k)
    if not hits:
        return MatchResponse(patient_summary=req.patient_summary, matches=[])

    # Screen top N
    screen_n = min(req.screen_top_n, len(hits))
    matches: List[TrialMatch] = []

    for sim, idx in hits[:screen_n]:
        trial = trials[idx]  # assumes trials order matches index build order
        try:
            screen = screen_trial(req.patient_summary, trial)
        except Exception:
            screen = conservative_fallback_screen()

        matches.append(
            TrialMatch(
                nctId=trial["nctId"],
                title=trial.get("title") or "",
                overallStatus=trial.get("overallStatus") or "",
                similarity=sim,
                screen=screen,
            )
        )

    # sort: verdict then similarity
    order = {"LIKELY_ELIGIBLE": 0, "UNCLEAR": 1, "LIKELY_INELIGIBLE": 2}
    matches.sort(key=lambda m: (order.get(m.screen.verdict, 9), -m.similarity, -m.screen.confidence))

    return MatchResponse(patient_summary=req.patient_summary, matches=matches)