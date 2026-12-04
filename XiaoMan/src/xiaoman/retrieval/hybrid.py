from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

import httpx

_AGRICULTURE_QUERY_ALIASES = {
    "药液": ("农药",),
    "溅到": ("接触", "暴露"),
    "眼睛": ("眼部",),
    "急救": ("应急", "处置"),
}


@dataclass(slots=True, frozen=True)
class KnowledgeDocument:
    id: str
    title: str
    content: str
    tenant_id: str
    kind: str = "knowledge"
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class SearchHit:
    document: KnowledgeDocument
    score: float
    lexical_score: float
    semantic_score: float
    citation: str
    embedding_mode: str = "hashed-bow"


class OpenAICompatibleEmbeddingProvider:
    """Batched OpenAI-compatible embeddings with a bounded process-local text cache."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 10.0,
        transport: httpx.BaseTransport | None = None,
        cache_size: int = 4096,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.transport = transport
        self.cache_size = max(1, cache_size)
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._lock = Lock()

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        with self._lock:
            missing = list(dict.fromkeys(text for text in texts if text not in self._cache))
            if missing:
                headers = {"Accept": "application/json"}
                if self.api_key:
                    headers["Authorization"] = f"Bearer {self.api_key}"
                try:
                    with httpx.Client(
                        timeout=self.timeout_seconds, transport=self.transport
                    ) as client:
                        for start in range(0, len(missing), 64):
                            batch = missing[start : start + 64]
                            response = client.post(
                                f"{self.base_url}/embeddings",
                                headers=headers,
                                json={"model": self.model, "input": batch},
                            )
                            response.raise_for_status()
                            rows = response.json()["data"]
                            rows.sort(key=lambda item: int(item["index"]))
                            if [int(row["index"]) for row in rows] != list(range(len(batch))):
                                raise ValueError("embedding_response_index_invalid")
                            for text, row in zip(batch, rows, strict=True):
                                vector = [float(value) for value in row["embedding"]]
                                if not vector or not all(math.isfinite(value) for value in vector):
                                    raise ValueError("embedding_vector_invalid")
                                self._cache[text] = vector
                                self._cache.move_to_end(text)
                    while len(self._cache) > self.cache_size:
                        self._cache.popitem(last=False)
                except (httpx.HTTPError, KeyError, TypeError, ValueError, IndexError) as exc:
                    raise RuntimeError(
                        f"embedding_provider_unavailable:{type(exc).__name__}"
                    ) from None
            result = []
            for text in texts:
                vector = self._cache[text]
                self._cache.move_to_end(text)
                result.append(vector.copy())
            return result


def _tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for part in re.findall(r"[A-Za-z0-9_]+|[\u3400-\u9fff]+", text.lower()):
        if re.fullmatch(r"[\u3400-\u9fff]+", part):
            if len(part) == 1:
                tokens.append(part)
            else:
                tokens.extend(part[i : i + 2] for i in range(len(part) - 1))
        else:
            tokens.append(part)
    return tokens


def _vector(tokens: list[str], dims: int = 192) -> list[float]:
    vec = [0.0] * dims
    for token, count in Counter(tokens).items():
        raw = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(raw[:4], "little") % dims
        sign = 1.0 if raw[4] & 1 else -1.0
        vec[index] += sign * (1.0 + math.log(count))
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def _cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def _normalize(values: list[float]) -> list[float]:
    vector = [float(value) for value in values]
    if not vector or not all(math.isfinite(value) for value in vector):
        raise ValueError("embedding_vector_invalid")
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        raise ValueError("embedding_vector_zero")
    return [value / norm for value in vector]


def hybrid_search(
    query: str,
    documents: list[KnowledgeDocument],
    *,
    tenant_id: str,
    top_k: int = 5,
    rrf_k: int = 60,
    semantic_embedder: Any | None = None,
) -> list[SearchHit]:
    """Fuse lexical and embedding rankings; fall back to deterministic hashed vectors offline."""
    candidates = [doc for doc in documents if doc.tenant_id == tenant_id and doc.content.strip()]
    if not query.strip() or not candidates or top_k < 1:
        return []
    q_tokens = _tokens(query)
    for phrase, aliases in _AGRICULTURE_QUERY_ALIASES.items():
        if phrase in query:
            for alias in aliases:
                q_tokens.extend(_tokens(alias))
    if not q_tokens:
        return []

    tokenized = [_tokens(f"{doc.title} {doc.content}") for doc in candidates]
    q_counts = Counter(q_tokens)
    df = Counter(token for row in tokenized for token in set(row))
    avgdl = sum(map(len, tokenized)) / max(len(tokenized), 1)
    lexical: list[tuple[float, int]] = []
    semantic: list[tuple[float, int]] = []
    embedding_mode = "hashed-bow"
    q_vec = _vector(q_tokens)
    document_vectors = [_vector(row) for row in tokenized]
    if semantic_embedder is not None:
        try:
            encoded = semantic_embedder.encode(
                [query, *[f"{doc.title}\n{doc.content}" for doc in candidates]]
            )
            if len(encoded) != len(candidates) + 1 or not encoded[0]:
                raise ValueError("embedding_response_shape_invalid")
            dimensions = len(encoded[0])
            if any(len(vector) != dimensions for vector in encoded):
                raise ValueError("embedding_dimension_mismatch")
            q_vec = _normalize(encoded[0])
            document_vectors = [_normalize(vector) for vector in encoded[1:]]
            embedding_mode = str(getattr(semantic_embedder, "model", "configured-embedding"))
        except (RuntimeError, ValueError, TypeError, OSError):
            embedding_mode = "hashed-bow-fallback"
    for i, row in enumerate(tokenized):
        counts = Counter(row)
        length = len(row)
        score = 0.0
        for token, q_count in q_counts.items():
            tf = counts[token]
            if tf:
                idf = math.log(1 + (len(candidates) - df[token] + 0.5) / (df[token] + 0.5))
                score += idf * (tf * 2.2) / (tf + 1.2 * (0.25 + 0.75 * length / max(avgdl, 1)))
                score *= 1 + min(q_count - 1, 2) * 0.05
        lexical.append((score, i))
        semantic.append((_cosine(q_vec, document_vectors[i]), i))

    lexical.sort(reverse=True)
    semantic.sort(reverse=True)
    lex_rank = {index: rank for rank, (_, index) in enumerate(lexical, 1)}
    sem_rank = {index: rank for rank, (_, index) in enumerate(semantic, 1)}
    lex_raw = dict((index, score) for score, index in lexical)
    sem_raw = dict((index, score) for score, index in semantic)
    fused = []
    for index, doc in enumerate(candidates):
        rrf = 1 / (rrf_k + lex_rank[index]) + 1 / (rrf_k + sem_rank[index])
        # Small title match bonus makes short labels useful without displacing evidence.
        title_tokens = set(_tokens(doc.title))
        title_bonus = 0.001 if title_tokens.intersection(q_counts) else 0.0
        fused.append((rrf + title_bonus, index))
    fused.sort(reverse=True)
    return [
        SearchHit(
            document=candidates[index],
            score=round(score, 6),
            lexical_score=round(lex_raw[index], 6),
            semantic_score=round(sem_raw[index], 6),
            citation=f"[kb:{candidates[index].id}]",
            embedding_mode=embedding_mode,
        )
        for score, index in fused[:top_k]
        if lex_raw[index] > 0 or sem_raw[index] > 0.05
    ]
