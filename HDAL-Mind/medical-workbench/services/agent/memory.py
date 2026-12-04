"""Local vector and lexical retrieval helpers for HDAL-Mind memory."""
from __future__ import annotations

import hashlib
import math
import re
import json
import uuid
from collections import Counter
from datetime import datetime, timezone
from typing import Any


VECTORIZER = "hdal-hash-tf-chargram-v1"
VECTOR_SIZE = 512
_WORD = re.compile(r"[a-z0-9][a-z0-9.+_-]*|[\u4e00-\u9fff]+", re.IGNORECASE)
_SENTENCE = re.compile(r"(?<=[。！？!?；;\n])")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def tokens(text: str) -> list[str]:
    """Tokenize English terms and overlapping Chinese 2/3-character grams."""
    result: list[str] = []
    for match in _WORD.finditer(text.casefold()):
        term = match.group()
        if "\u4e00" <= term[0] <= "\u9fff":
            if len(term) == 1:
                result.append(term)
            result.extend(term[index:index + 2] for index in range(len(term) - 1))
            result.extend(term[index:index + 3] for index in range(len(term) - 2))
        else:
            result.append(term)
    return result


def chunk_text(text: str, size: int = 900, overlap: int = 120) -> list[str]:
    """Split source text near sentence boundaries, retaining a small context overlap."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    if size < 10 or overlap < 0 or overlap >= size:
        raise ValueError("chunk size must be at least 10 and overlap must be smaller than size")
    sentences = [part.strip() for part in _SENTENCE.split(text) if part.strip()]
    chunks: list[str] = []
    current = ""

    def append_long(sentence: str) -> None:
        step = size - overlap
        for start in range(0, len(sentence), step):
            part = sentence[start:start + size].strip()
            if part:
                chunks.append(part)
            if start + size >= len(sentence):
                break

    for sentence in sentences:
        if len(sentence) > size:
            if current:
                chunks.append(current)
                current = ""
            append_long(sentence)
            continue
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            prefix = current[-overlap:] if overlap else ""
            candidate = f"{prefix} {sentence}".strip() if prefix else sentence
            if len(candidate) <= size:
                current = candidate
            else:
                append_long(candidate)
                current = ""
    if current and (not chunks or current != chunks[-1]):
        chunks.append(current[:size])
    return chunks


def vectorize(text: str, dimensions: int = VECTOR_SIZE) -> list[float]:
    """Build a deterministic, signed feature-hashing TF vector and L2-normalize it."""
    if dimensions < 32:
        raise ValueError("vector dimensions must be at least 32")
    counts = Counter(tokens(text))
    vector = [0.0] * dimensions
    for term, count in counts.items():
        digest = hashlib.sha256((VECTORIZER + ":" + term).encode("utf-8")).digest()
        slot = int.from_bytes(digest[:4], "big") % dimensions
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[slot] += sign * (1.0 + math.log(count))
    norm = math.sqrt(sum(value * value for value in vector))
    if norm:
        vector = [value / norm for value in vector]
    return vector


def cosine(left: list[float], right: list[float]) -> float:
    if not left or len(left) != len(right):
        return 0.0
    return sum(a * b for a, b in zip(left, right))


def _bm25(query: str, texts: list[str]) -> list[float]:
    query_terms = set(tokens(query))
    documents = [Counter(tokens(text)) for text in texts]
    if not query_terms or not documents:
        return [0.0] * len(texts)
    average_length = sum(sum(item.values()) for item in documents) / len(documents) or 1
    scores = []
    for document in documents:
        length = sum(document.values())
        score = 0.0
        for term in query_terms:
            frequency = document.get(term, 0)
            if not frequency:
                continue
            document_frequency = sum(term in item for item in documents)
            inverse_frequency = math.log(1 + (len(documents) - document_frequency + 0.5) / (document_frequency + 0.5))
            score += inverse_frequency * frequency * 2.2 / (frequency + 1.2 * (0.25 + 0.75 * length / average_length))
        scores.append(score)
    return scores


def hybrid_search(query: str, rows: list[dict[str, Any]], limit: int = 5) -> list[dict[str, Any]]:
    """Fuse BM25 and hashing-vector ranks with reciprocal-rank fusion."""
    if not query.strip() or not rows or limit < 1:
        return []
    texts = [str(row.get("text", "")) for row in rows]
    lexical_scores = _bm25(query, texts)
    lexical_order = sorted(range(len(rows)), key=lambda index: (-lexical_scores[index], index))
    lexical_rank = {index: rank for rank, index in enumerate((i for i in lexical_order if lexical_scores[i] > 0), 1)}

    query_vector = vectorize(query)
    similarities = [cosine(query_vector, row.get("vector") or vectorize(text)) for row, text in zip(rows, texts)]
    vector_order = sorted(range(len(rows)), key=lambda index: (-similarities[index], index))
    vector_rank = {index: rank for rank, index in enumerate((i for i in vector_order if similarities[i] > 0.08), 1)}

    ranked = []
    for index, row in enumerate(rows):
        lr, vr = lexical_rank.get(index), vector_rank.get(index)
        if lr is None and vr is None:
            continue
        fused = (1 / (60 + lr) if lr else 0) + (1 / (60 + vr) if vr else 0)
        ranked.append((fused, index, lr, vr))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    result = []
    for score, index, lr, vr in ranked[:limit]:
        result.append({**rows[index], "score": round(score, 6), "lexical_rank": lr,
                       "vector_rank": vr, "retrieval_method": "bm25+hashing-vector+rrf"})
    return result


def create_episode(db: Any, case_id: str, run_id: str, summary: str, citations: list[dict[str, Any]]) -> dict[str, Any]:
    """Store a completed run as a case-local memory candidate awaiting review."""
    text = re.sub(r"\s+", " ", summary).strip()[:6000]
    if not case_id or not run_id or len(text) < 20:
        raise ValueError("case, source run, and a 20-character summary are required")
    memory = {
        "id": "mem-" + uuid.uuid4().hex[:12],
        "case_id": case_id,
        "source_run_id": run_id,
        "status": "pending_review",
        "summary": text,
        "citations": json.dumps(citations, ensure_ascii=False),
        "vector": json.dumps(vectorize(text)),
        "vectorizer": VECTORIZER,
        "created_at": _now(),
    }
    db.execute(
        """INSERT INTO case_memories(id,case_id,source_run_id,status,summary,citations,vector,vectorizer,created_at)
           VALUES(?,?,?,?,?,?,?,?,?)""",
        tuple(memory.values()),
    )
    return {key: value for key, value in memory.items() if key not in {"vector", "vectorizer", "citations"}} | {"citations": citations}


def review_episode(db: Any, memory_id: str, status: str, note: str = "") -> dict[str, Any]:
    if status not in {"approved", "rejected", "archived"}:
        raise ValueError("memory status must be approved, rejected, or archived")
    reviewed_at = _now()
    changed = db.execute(
        "UPDATE case_memories SET status=?,reviewed_at=?,review_note=? WHERE id=?",
        (status, reviewed_at, note.strip()[:1200], memory_id),
    ).rowcount
    if not changed:
        raise ValueError("memory item does not exist")
    row = dict(db.execute("SELECT * FROM case_memories WHERE id=?", (memory_id,)).fetchone())
    row["citations"] = json.loads(row["citations"])
    row.pop("vector", None)
    row.pop("vectorizer", None)
    return row


def search_episodes(db: Any, case_id: str, query: str, limit: int = 3) -> list[dict[str, Any]]:
    if not case_id or not query.strip():
        return []
    rows = [dict(row) for row in db.execute(
        "SELECT * FROM case_memories WHERE case_id=? AND status='approved' ORDER BY reviewed_at DESC",
        (case_id,),
    ).fetchall()]
    for row in rows:
        row["vector"] = json.loads(row["vector"])
    found = hybrid_search(query, rows, limit)
    temporal_query = any(term in query.casefold() for term in ("最近", "最新", "当前", "latest", "most recent", "current"))
    if temporal_query:
        found.sort(key=lambda row: (row.get("created_at", ""), row.get("score", 0)), reverse=True)
        for rank, row in enumerate(found, 1):
            row["temporal_rank"] = rank
            row["retrieval_method"] = "case-memory:bm25+hashing-vector+rrf+recency"
    if found:
        stamp = _now()
        for row in found:
            db.execute("UPDATE case_memories SET usage_count=usage_count+1,last_accessed=? WHERE id=?", (stamp, row["id"]))
            row["citations"] = json.loads(row["citations"])
            row.pop("vector", None)
            row.pop("vectorizer", None)
            row.setdefault("retrieval_method", "case-memory:bm25+hashing-vector+rrf")
    return found
