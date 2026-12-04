import json

import httpx

from xiaoman.retrieval.benchmark import evaluate_retrieval
from xiaoman.retrieval.hybrid import (
    KnowledgeDocument,
    OpenAICompatibleEmbeddingProvider,
    hybrid_search,
)


def test_hybrid_search_returns_relevant_sources_and_supports_tenant_isolation() -> None:
    docs = [
        KnowledgeDocument("kb-1", "退货时效", "签收后七天内可申请退货退款", "shop-a", "policy"),
        KnowledgeDocument("kb-2", "物流签收", "查看承运商签收凭证和签收时间", "shop-a", "sop"),
        KnowledgeDocument("kb-3", "跨店退货", "该店铺的退货时限为十五天", "shop-b", "policy"),
    ]
    hits = hybrid_search("签收后能不能退货", docs, tenant_id="shop-a", top_k=2)
    assert hits
    assert hits[0].document.id == "kb-1"
    assert all(hit.document.tenant_id == "shop-a" for hit in hits)
    assert all(hit.citation.startswith("[kb:") for hit in hits)


def test_retrieval_returns_no_results_when_no_tenant_match() -> None:
    docs = [KnowledgeDocument("kb-3", "跨店退货", "退货时限十五天", "shop-b", "policy")]
    assert hybrid_search("退货", docs, tenant_id="shop-a") == []


def test_hybrid_search_uses_configured_embedding_and_reports_mode() -> None:
    docs = [
        KnowledgeDocument("repair", "engine repair", "engine cooling system", "farm-a"),
        KnowledgeDocument("spray", "engine spray", "engine nozzle flow rate", "farm-a"),
    ]

    class SemanticEmbedder:
        model = "test-semantic-v1"

        @staticmethod
        def encode(texts):
            vectors = []
            for text in texts:
                    vectors.append([10.0, 0.0] if "cooling" in text or text == "engine overheating" else [0.0, 20.0])
            return vectors

    hits = hybrid_search(
        "engine overheating", docs, tenant_id="farm-a", semantic_embedder=SemanticEmbedder()
    )

    assert hits[0].semantic_score > next(hit for hit in hits if hit.document.id == "spray").semantic_score
    assert hits[0].semantic_score == 1.0
    assert hits[0].embedding_mode == "test-semantic-v1"


def test_openai_embedding_adapter_batches_caches_and_restores_input_order() -> None:
    requests = []

    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0]},
                    {"index": 0, "embedding": [1.0, 0.0]},
                ]
            },
        )

    provider = OpenAICompatibleEmbeddingProvider(
        "https://embed.example/v1",
        "token",
        "embed-test",
        transport=httpx.MockTransport(respond),
    )

    vectors = provider.encode(["first", "second", "first"])
    repeated = provider.encode(["second"])

    assert vectors == [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]
    assert repeated == [[0.0, 1.0]]
    assert len(requests) == 1
    assert requests[0]["input"] == ["first", "second"]


def test_openai_embedding_adapter_splits_large_requests_into_bounded_batches() -> None:
    batch_sizes = []

    def respond(request):
        body = json.loads(request.content)
        batch_sizes.append(len(body["input"]))
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": index, "embedding": [1.0, float(index + 1)]}
                    for index in range(len(body["input"]))
                ]
            },
        )

    provider = OpenAICompatibleEmbeddingProvider(
        "https://embed.example/v1",
        "",
        "embed-test",
        transport=httpx.MockTransport(respond),
    )

    vectors = provider.encode([f"document-{index}" for index in range(65)])

    assert len(vectors) == 65
    assert batch_sizes == [64, 1]


def test_hybrid_search_falls_back_to_hash_vectors_when_embedding_service_fails() -> None:
    class BrokenEmbedder:
        model = "remote-embedding"

        @staticmethod
        def encode(_texts):
            raise RuntimeError("offline")

    hits = hybrid_search(
        "维修流程",
        [KnowledgeDocument("repair", "维修流程", "发动机检查", "farm-a")],
        tenant_id="farm-a",
        semantic_embedder=BrokenEmbedder(),
    )

    assert hits[0].embedding_mode == "hashed-bow-fallback"


def test_retrieval_benchmark_reports_recall_and_mrr() -> None:
    docs = [
        KnowledgeDocument("repair", "维修前检查", "维修前停机并切断动力", "farm-a"),
        KnowledgeDocument("trial", "田间记录", "记录试验方案版本", "farm-a"),
    ]
    cases = [
        {"id": "repair-case", "query": "维修前停机切断动力", "relevant_ids": ["repair"]},
        {"id": "trial-case", "query": "试验方案版本记录", "relevant_ids": ["trial"]},
    ]

    report = evaluate_retrieval(cases, docs, tenant_id="farm-a")

    assert report["case_count"] == 2
    assert report["metrics"]["recall_at_1"] == 1.0
    assert report["metrics"]["recall_at_3"] == 1.0
    assert report["metrics"]["mrr"] == 1.0
