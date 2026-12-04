from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from xiaoman.config import get_settings
from xiaoman.demo_data import seed_agriculture
from xiaoman.retrieval.hybrid import (
    KnowledgeDocument,
    OpenAICompatibleEmbeddingProvider,
    hybrid_search,
)
from xiaoman.storage import Store

RETRIEVAL_CASES: tuple[dict[str, Any], ...] = (
    {
        "id": "machine-safety",
        "query": "维修前怎样停机并隔离动力",
        "relevant_ids": ["kb-agri-machinery-precheck"],
    },
    {
        "id": "machine-intake",
        "query": "发动机温度报警报修需要记录什么",
        "relevant_ids": ["kb-agri-machinery-diagnosis"],
    },
    {
        "id": "pesticide-label",
        "query": "农药标签要核对哪些用量和作物信息",
        "relevant_ids": ["kb-agri-pesticide-label-fields"],
    },
    {
        "id": "pesticide-registration",
        "query": "如何查登记证状态和当前核准标签",
        "relevant_ids": ["kb-agri-pesticide-registration"],
    },
    {
        "id": "exposure-response",
        "query": "药液溅到眼睛后怎样紧急处理",
        "relevant_ids": ["kb-agri-exposure-response"],
    },
    {
        "id": "trial-record",
        "query": "修改田间观察数据要保留什么原始记录",
        "relevant_ids": ["kb-agri-trial-sample", "kb-agri-trial-records"],
    },
    {
        "id": "sprayer-calibration",
        "query": "喷头流量速度和间距如何换算喷液量",
        "relevant_ids": ["kb-agri-sprayer-calibration"],
    },
    {
        "id": "warranty-review",
        "query": "农机三包质量投诉需要准备哪些凭证",
        "relevant_ids": ["kb-agri-machinery-warranty"],
    },
)


def evaluate_retrieval(
    cases: tuple[dict[str, Any], ...] | list[dict[str, Any]],
    documents: list[KnowledgeDocument],
    *,
    tenant_id: str,
    semantic_embedder: Any | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Measure judged-source recall at K and reciprocal rank for a fixed query set."""
    if not cases:
        raise ValueError("retrieval_eval_cases_required")
    rows = []
    reciprocal_ranks = []
    recalls = {k: [] for k in (1, 3, 5) if k <= top_k}
    modes: set[str] = set()
    for case in cases:
        expected = set(case["relevant_ids"])
        hits = hybrid_search(
            case["query"],
            documents,
            tenant_id=tenant_id,
            top_k=top_k,
            semantic_embedder=semantic_embedder,
        )
        ranked = [hit.document.id for hit in hits]
        modes.update(hit.embedding_mode for hit in hits)
        first_rank = next((rank for rank, ident in enumerate(ranked, 1) if ident in expected), None)
        reciprocal_ranks.append(1 / first_rank if first_rank else 0.0)
        for k in recalls:
            retrieved = set(ranked[:k])
            recalls[k].append(len(retrieved & expected) / len(expected))
        rows.append(
            {
                "id": case["id"],
                "expected_ids": sorted(expected),
                "retrieved_ids": ranked,
                "first_relevant_rank": first_rank,
            }
        )
    metrics = {f"recall_at_{k}": round(sum(values) / len(values), 4) for k, values in recalls.items()}
    metrics["mrr"] = round(sum(reciprocal_ranks) / len(reciprocal_ranks), 4)
    return {
        "case_count": len(cases),
        "tenant_id": tenant_id,
        "embedding_modes": sorted(modes) or ["no_results"],
        "metrics": metrics,
        "cases": rows,
    }


def main() -> None:
    settings = get_settings()
    store = Store(settings.data_dir / "longshang.sqlite3")
    store.initialize()
    if not store.list_documents("demo-farm"):
        seed_agriculture(store)
    documents = [
        KnowledgeDocument(
            item["id"],
            item["title"],
            item["content"],
            item["tenant_id"],
            item["kind"],
            item.get("metadata", {}),
        )
        for item in store.list_documents("demo-farm")
    ]
    embedder = (
        OpenAICompatibleEmbeddingProvider(
            settings.model_base_url,
            settings.model_api_key,
            settings.embedding_model,
            settings.request_timeout_seconds,
        )
        if settings.embedding_model
        else None
    )
    report = evaluate_retrieval(
        RETRIEVAL_CASES, documents, tenant_id="demo-farm", semantic_embedder=embedder
    )
    timestamp = datetime.now(UTC)
    report_id = f"retrieval-{int(timestamp.timestamp())}"
    report.update(
        {
            "report_id": report_id,
            "dataset_version": "2026-12-02.1",
            "created_at": timestamp.isoformat(),
            "notes": ["固定农业演示资料与人工标注相关文档 ID；不代表线上查询效果。"],
        }
    )
    report_path = settings.data_dir / "reports" / f"{report_id}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
