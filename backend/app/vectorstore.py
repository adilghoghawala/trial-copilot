from typing import List, Dict
import faiss
import numpy as np
import sqlite3
import json
import os

def _connect(db_path: str):
    return sqlite3.connect(db_path)

def init_db(db_path: str):
    with _connect(db_path) as con:
        con.execute("""
        CREATE TABLE IF NOT EXISTS trials (
            nctId TEXT PRIMARY KEY,
            title TEXT,
            overallStatus TEXT,
            eligibilityText TEXT,
            raw_json TEXT
        )""")
        con.commit()

def upsert_trials(db_path: str, trials: List[Dict]):
    with _connect(db_path) as con:
        for t in trials:
            con.execute("""
            INSERT INTO trials (nctId, title, overallStatus, eligibilityText, raw_json)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(nctId) DO UPDATE SET
              title=excluded.title,
              overallStatus=excluded.overallStatus,
              eligibilityText=excluded.eligibilityText,
              raw_json=excluded.raw_json
            """, (t["nctId"], t["title"], t["overallStatus"], t["eligibilityText"], json.dumps(t)))
        con.commit()

def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    d = embeddings.shape[1]
    index = faiss.IndexFlatIP(d)
    faiss.normalize_L2(embeddings)
    index.add(embeddings.astype(np.float32))
    return index