from __future__ import annotations

import asyncio
import hmac
import json
import logging
import time
from collections import defaultdict, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, FiniteFloat, field_validator

from xiaoman.agent.agriculture import AgricultureAgent
from xiaoman.agent.engine import AgentEngine
from xiaoman.agent.provider import DemoProvider, OpenAICompatibleProvider
from xiaoman.agent.tools import ToolRegistry
from xiaoman.config import Settings, get_settings
from xiaoman.demo_data import seed_agriculture
from xiaoman.domain.agriculture import calculate_spray_rate
from xiaoman.domain.skills import resolve_skill
from xiaoman.integrations.agriculture import DemoAgricultureBackend, HttpAgricultureBackend
from xiaoman.integrations.commerce import HttpCommerceBackend
from xiaoman.retrieval.hybrid import (
    KnowledgeDocument,
    OpenAICompatibleEmbeddingProvider,
    hybrid_search,
)
from xiaoman.storage import Store

logger = logging.getLogger("longshang")
STATIC_DIR = Path(__file__).parent / "static"


class ConversationCreate(BaseModel):
    platform: str = Field(pattern=r"^(taobao|tmall|douyin|jd)$")
    customer_id: str = Field(min_length=1, max_length=80)
    tenant_id: str = Field(default="demo-shop", min_length=1, max_length=80)


class SuggestionRequest(BaseModel):
    message: str = Field(min_length=1, max_length=5000)


class DocumentRequest(BaseModel):
    id: str | None = Field(default=None, max_length=100)
    tenant_id: str = Field(default="demo-shop", max_length=80)
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=20000)
    kind: str = Field(default="knowledge", max_length=40)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgricultureAssistRequest(BaseModel):
    message: str = Field(min_length=1, max_length=5000)
    tenant_id: str = Field(default="demo-farm", min_length=1, max_length=80)
    conversation_id: str | None = Field(default=None, min_length=1, max_length=100)


class TrialObservationRequest(BaseModel):
    tenant_id: str = Field(default="demo-farm", min_length=1, max_length=80)
    plot_id: str = Field(min_length=1, max_length=100)
    observed_at: str = Field(min_length=10, max_length=40)
    metric: str = Field(min_length=1, max_length=100)
    value: FiniteFloat
    unit: str = Field(min_length=1, max_length=32)
    note: str = Field(default="", max_length=2000)

    @field_validator("observed_at")
    @classmethod
    def validate_observed_at(cls, value: str) -> str:
        from datetime import datetime

        datetime.fromisoformat(value.replace("Z", "+00:00"))
        return value


class SprayerCalibrationRequest(BaseModel):
    flow_l_min_per_nozzle: FiniteFloat = Field(gt=0)
    speed_kmh: FiniteFloat = Field(gt=0)
    spacing_m: FiniteFloat = Field(gt=0)
    target_rate_l_ha: FiniteFloat | None = Field(default=None, gt=0)
    tolerance_percent: FiniteFloat = Field(default=10, gt=0, lt=100)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    tenant_id: str = "demo-shop"
    top_k: int = Field(default=5, ge=1, le=20)


class PolicyRequest(BaseModel):
    tenant_id: str = "demo-shop"
    name: str = Field(min_length=1, max_length=100)
    version: str = Field(min_length=1, max_length=40)
    enabled: bool = True
    content: dict[str, Any]


class FeedbackRequest(BaseModel):
    action: str = Field(pattern=r"^(adopted|edited|rejected|flagged)$")
    rating: int | None = Field(default=None, ge=1, le=5)
    comment: str = Field(default="", max_length=2000)


class RateLimiter:
    def __init__(self, limit: int = 90, window: int = 60):
        self.limit, self.window = limit, window
        self.calls: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        calls = self.calls[key]
        while calls and calls[0] < now - self.window:
            calls.popleft()
        if len(calls) >= self.limit:
            return False
        calls.append(now)
        return True


def create_app(settings: Settings | None = None) -> FastAPI:
    config = settings or get_settings()
    if not config.demo_mode and (
        config.model_provider != "openai"
        or not config.model_api_key
        or not (config.agriculture_api_base_url or config.commerce_api_base_url)
    ):
        raise RuntimeError(
            "non-demo mode requires an OpenAI-compatible model and an agriculture or commerce API"
        )
    db_path = config.data_dir / "longshang.sqlite3"
    store = Store(db_path)
    backend = (
        HttpCommerceBackend(config.commerce_api_base_url, config.commerce_api_token)
        if config.commerce_api_base_url
        else None
    )
    tools = ToolRegistry(backend)
    agriculture_backend = (
        HttpAgricultureBackend(
            config.agriculture_api_base_url,
            config.agriculture_api_token,
            config.request_timeout_seconds,
        )
        if config.agriculture_api_base_url
        else DemoAgricultureBackend()
    )
    if config.model_provider == "openai" and config.model_api_key:
        provider = OpenAICompatibleProvider(
            config.model_base_url,
            config.model_api_key,
            config.model_name,
            config.request_timeout_seconds,
        )
    else:
        provider = DemoProvider()
    embedding_provider = (
        OpenAICompatibleEmbeddingProvider(
            config.model_base_url,
            config.model_api_key,
            config.embedding_model,
            config.request_timeout_seconds,
        )
        if config.embedding_model
        else None
    )
    engine = AgentEngine(
        store, provider, tools, config.max_context_chars, semantic_embedder=embedding_provider
    )
    agriculture_agent = AgricultureAgent(
        store,
        provider,
        agriculture_backend,
        config.max_context_chars,
        semantic_embedder=embedding_provider,
    )
    limiter = RateLimiter()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        store.initialize()
        if not store.list_documents("demo-farm"):
            seed_agriculture(store)
        yield

    app = FastAPI(
        title="垄上农业服务台 API",
        version="0.1.0",
        description="Agricultural equipment, crop-protection, R&D and after-sales service agent.",
        lifespan=lifespan,
    )
    app.state.store, app.state.engine, app.state.tools, app.state.settings = (
        store,
        engine,
        tools,
        config,
    )
    app.state.agriculture_agent = agriculture_agent
    app.state.agriculture_backend = agriculture_backend
    app.state.embedding_provider = embedding_provider
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(config.cors_origins),
        allow_methods=["*"],
        allow_headers=["*"],
        allow_credentials=False,
    )

    @app.middleware("http")
    async def guard_api(request: Request, call_next):
        if request.url.path.startswith("/api/") and request.url.path != "/api/v1/health":
            if not limiter.allow(request.client.host if request.client else "unknown"):
                return _json_response(
                    429,
                    {"error": {"code": "rate_limited", "message": "请求过于频繁，请稍后重试。"}},
                )
            if config.api_token or config.agent_api_token:
                supplied = request.headers.get("authorization", "").removeprefix("Bearer ")
                if config.api_token and hmac.compare_digest(supplied, config.api_token):
                    role = "admin"
                elif config.agent_api_token and hmac.compare_digest(
                    supplied, config.agent_api_token
                ):
                    role = "agent"
                else:
                    return _json_response(
                        401,
                        {"error": {"code": "unauthorized", "message": "需要有效的 Bearer Token。"}},
                    )
                request.state.role = role
                admin_only = request.url.path in {
                    "/api/v1/knowledge",
                    "/api/v1/policies",
                    "/api/v1/evals/run",
                    "/api/v1/audit",
                } or request.url.path.endswith("/observations")
                if role == "agent" and (
                    admin_only and request.method != "GET" or request.url.path == "/api/v1/audit"
                ):
                    return _json_response(
                        403,
                        {"error": {"code": "forbidden", "message": "当前角色无权执行此管理操作。"}},
                    )
            else:
                request.state.role = "local-admin"
        return await call_next(request)

    @app.exception_handler(ValueError)
    async def value_error_handler(request: Request, exc: ValueError):
        status, code = (404, "not_found") if "not_found" in str(exc) else (400, "invalid_request")
        return _json_response(status, {"error": {"code": code, "message": str(exc)}})

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(STATIC_DIR / "index.html")

    if STATIC_DIR.exists():
        app.mount("/assets", StaticFiles(directory=STATIC_DIR), name="assets")

    @app.get("/api/v1/health")
    async def health():
        return {
            "status": "ok",
            "version": "0.1.0",
            "storage": "sqlite",
            "model_provider": provider.__class__.__name__,
            "retrieval_mode": config.embedding_model or "hashed-bow",
            "agriculture_backend": "http" if config.agriculture_api_base_url else "demo",
        }

    @app.get("/api/v1/meta")
    async def meta():
        return {
            "app": "垄上农业服务台",
            "mode": "demo" if isinstance(provider, DemoProvider) else "live-model",
            "safety": {
                "external_customer_messages": False,
                "trial_observations": "audited_write",
                "service_case_sync": "explicit_intent_with_idempotency",
            },
            "features": [
                "human-review",
                "hybrid-rag",
                "trace-replay",
                "offline-evals",
                "mcp-readonly",
                "agriculture-equipment-service",
                "machine-maintenance-planning",
                "warranty-intake",
                "sprayer-calibration",
                "batch-traceability",
                "sales-return-intake",
                "pesticide-label-verification",
                "field-trial-records",
                "versioned-domain-skills",
                "optional-real-embeddings",
                "tenant-scoped-conversations",
                "conversation-memory",
                "schema-constrained-function-calling",
                "tool-call-tracing",
            ],
        }

    @app.post("/api/v1/agri/assist")
    async def agriculture_assist(payload: AgricultureAssistRequest):
        try:
            return await agriculture_agent.run(
                payload.message, payload.tenant_id, payload.conversation_id
            )
        except ValueError as exc:
            if str(exc) == "conversation_not_found_or_tenant_mismatch":
                raise HTTPException(status_code=404, detail="conversation_not_found") from exc
            raise

    @app.post("/api/v1/agri/sprayer/calibration")
    async def calibrate_sprayer(payload: SprayerCalibrationRequest):
        result = calculate_spray_rate(
            payload.flow_l_min_per_nozzle,
            payload.speed_kmh,
            payload.spacing_m,
            payload.target_rate_l_ha,
            payload.tolerance_percent,
        )
        return {
            **result,
            "formula": "600 × 单喷头流量（L/min）÷ [作业速度（km/h）× 喷头间距（m）]",
            "skill": resolve_skill("sprayer_calibration", "low", []),
        }

    @app.get("/api/v1/agri/overview")
    async def agriculture_overview(tenant_id: str = "demo-farm"):
        cases = store.list_agri_cases(tenant_id, 500)
        try:
            assets = await asyncio.to_thread(agriculture_backend.list_assets, tenant_id)
            asset_status, equipment_count, trial_count, parts_count = (
                "ok",
                len(assets.get("equipment", [])),
                len(assets.get("trials", [])),
                len(assets.get("parts", [])),
            )
        except (RuntimeError, TimeoutError) as exc:
            asset_status, equipment_count, trial_count, parts_count = (
                type(exc).__name__,
                None,
                None,
                None,
            )
        return {
            "tenant_id": tenant_id,
            "equipment_count": equipment_count,
            "open_cases": sum(item["status"] == "open" for item in cases),
            "urgent_cases": sum(item["priority"] == "urgent" for item in cases),
            "trial_count": trial_count,
            "parts_skus": parts_count,
            "asset_status": asset_status,
            "data_mode": "external" if config.agriculture_api_base_url else "synthetic_demo",
        }

    @app.get("/api/v1/agri/assets")
    async def agriculture_assets(tenant_id: str = "demo-farm"):
        try:
            items = await asyncio.to_thread(agriculture_backend.list_assets, tenant_id)
        except (RuntimeError, TimeoutError) as exc:
            return {"items": {}, "status": "unavailable", "error_type": type(exc).__name__}
        return {
            "items": items,
            "status": "ok",
            "data_mode": "external" if config.agriculture_api_base_url else "synthetic_demo",
        }

    @app.get("/api/v1/agri/cases")
    async def agriculture_cases(tenant_id: str = "demo-farm", limit: int = 100):
        return {"items": store.list_agri_cases(tenant_id, limit)}

    @app.get("/api/v1/agri/trials")
    async def agriculture_trials(tenant_id: str = "demo-farm"):
        assets = await asyncio.to_thread(agriculture_backend.list_assets, tenant_id)
        items = assets.get("trials", [])
        for item in items:
            item["observations"] = list(
                item.get("observations", [])
            ) + store.list_trial_observations(tenant_id, item["id"])
        return {"items": items}

    @app.post("/api/v1/agri/trials/{trial_id}/observations", status_code=201)
    async def create_trial_observation(trial_id: str, payload: TrialObservationRequest):
        try:
            trial = await asyncio.to_thread(
                agriculture_backend.get_trial, trial_id, payload.tenant_id
            )
        except (RuntimeError, TimeoutError) as exc:
            raise HTTPException(
                503,
                detail={"code": "agriculture_backend_unavailable", "type": type(exc).__name__},
            ) from None
        if not trial:
            raise HTTPException(404, detail={"code": "trial_not_found"})
        observation = store.create_trial_observation(
            tenant_id=payload.tenant_id,
            trial_id=trial_id,
            plot_id=payload.plot_id,
            observed_at=payload.observed_at,
            metric=payload.metric,
            value=payload.value,
            unit=payload.unit,
            note=payload.note,
        )
        store.append_audit_event(
            "demo-user",
            "trial.observation.created",
            observation["id"],
            {"tenant_id": payload.tenant_id, "trial_id": trial_id, "plot_id": payload.plot_id},
        )
        return observation

    @app.get("/api/v1/agri/registrations/{registration_id}")
    async def pesticide_registration(registration_id: str, tenant_id: str = "demo-farm"):
        try:
            item = await asyncio.to_thread(
                agriculture_backend.get_pesticide_registration, registration_id, tenant_id
            )
        except (RuntimeError, TimeoutError) as exc:
            raise HTTPException(
                503,
                detail={"code": "agriculture_backend_unavailable", "type": type(exc).__name__},
            ) from None
        if not item:
            raise HTTPException(404, detail={"code": "registration_not_found"})
        return {"item": item}

    @app.get("/api/v1/agri/tools")
    async def list_agriculture_tools():
        return {
            "items": [
                {
                    "name": "get_equipment",
                    "permission": "read",
                    "description": "查询机具型号、工时、保修与设备状态",
                },
                {
                    "name": "get_service_history",
                    "permission": "read",
                    "description": "查询历史工单与维护记录",
                },
                {
                    "name": "get_part",
                    "permission": "read",
                    "description": "核对配件兼容机型与仓库库存",
                },
                {
                    "name": "get_pesticide_registration",
                    "permission": "read",
                    "description": "查询登记状态与标签版本",
                },
                {
                    "name": "get_trial",
                    "permission": "read",
                    "description": "读取试验项目、方案版本与观察记录",
                },
                {
                    "name": "get_sales_order",
                    "permission": "read",
                    "description": "查询订单行项目、履约状态与销售退换申请依据",
                },
                {
                    "name": "get_product_batch",
                    "permission": "read",
                    "description": "按租户查询批次库存、更新时间和关联订单",
                },
                {
                    "name": "calculate_spray_rate",
                    "permission": "read",
                    "description": "根据实测流量、速度和喷头间距计算喷液量",
                },
                {
                    "name": "create_service_case",
                    "permission": "write_on_explicit_request",
                    "description": "报修请求触发本地工单并按幂等键同步企业工单",
                },
            ]
        }

    @app.get("/api/v1/agri/skills")
    async def list_agriculture_skills():
        from xiaoman.domain.skills import list_skills

        return {"items": list_skills()}

    @app.post("/api/v1/conversations", status_code=201)
    async def create_conversation(payload: ConversationCreate):
        return store.create_conversation(payload.tenant_id, payload.platform, payload.customer_id)

    @app.get("/api/v1/conversations")
    async def conversations(tenant_id: str = "demo-shop"):
        return {"items": store.list_conversations(tenant_id)}

    @app.get("/api/v1/conversations/{conversation_id}")
    async def get_conversation(conversation_id: str):
        conversation = store.get_conversation(conversation_id)
        if not conversation:
            raise HTTPException(404, detail={"code": "conversation_not_found"})
        return {"conversation": conversation, "messages": store.list_messages(conversation_id)}

    @app.post("/api/v1/conversations/{conversation_id}/suggest")
    async def suggest(conversation_id: str, payload: SuggestionRequest):
        result = await engine.run(conversation_id, payload.message)
        return result

    @app.post("/api/v1/conversations/{conversation_id}/suggest/stream")
    async def suggest_stream(conversation_id: str, payload: SuggestionRequest):
        async def stream():
            task = asyncio.create_task(engine.run(conversation_id, payload.message))
            run_id = None
            sent = 0
            try:
                while not task.done():
                    if run_id is None:
                        active = [
                            run
                            for run in store.list_runs(20)
                            if run.get("conversation_id") == conversation_id
                            and run.get("status") == "running"
                        ]
                        if active:
                            run_id = active[0]["id"]
                    if run_id:
                        events = store.get_events(run_id)
                        for event in events[sent:]:
                            sent += 1
                            yield f"event: {event['kind']}\ndata: {json.dumps(event['payload'], ensure_ascii=False)}\n\n"
                    else:
                        yield ": waiting for run initialization\n\n"
                    await asyncio.sleep(0.05)
                result = await task
                run_id = run_id or result["run_id"]
                for event in store.get_events(run_id)[sent:]:
                    yield f"event: {event['kind']}\ndata: {json.dumps(event['payload'], ensure_ascii=False)}\n\n"
                yield f"event: result\ndata: {json.dumps(result, ensure_ascii=False)}\n\n"
            except Exception as exc:
                yield f"event: error\ndata: {json.dumps({'error_type': type(exc).__name__})}\n\n"

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/v1/runs")
    async def runs(limit: int = 100):
        return {"items": store.list_runs(limit)}

    @app.get("/api/v1/runs/{run_id}")
    async def get_run(run_id: str):
        run = store.get_run(run_id)
        if not run:
            raise HTTPException(404, detail={"code": "run_not_found"})
        return run

    @app.get("/api/v1/runs/{run_id}/events")
    async def run_events(run_id: str):
        if not store.get_run(run_id):
            raise HTTPException(404, detail={"code": "run_not_found"})
        return {"events": store.get_events(run_id)}

    @app.get("/api/v1/runs/{run_id}/stream")
    async def run_event_stream(run_id: str):
        if not store.get_run(run_id):
            raise HTTPException(404, detail={"code": "run_not_found"})

        async def stream():
            sent = 0
            for _ in range(120):
                events = store.get_events(run_id)
                for event in events[sent:]:
                    sent += 1
                    yield f"event: {event['kind']}\ndata: {json.dumps(event['payload'], ensure_ascii=False)}\n\n"
                run = store.get_run(run_id)
                if run and run["status"] != "running":
                    yield "event: done\ndata: {}\n\n"
                    return
                yield ": keep-alive\n\n"
                await asyncio.sleep(0.5)

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    @app.post("/api/v1/runs/{run_id}/feedback", status_code=201)
    async def feedback(run_id: str, payload: FeedbackRequest):
        if not store.get_run(run_id):
            raise HTTPException(404, detail={"code": "run_not_found"})
        return store.record_feedback(run_id, payload.action, payload.comment, payload.rating)

    @app.get("/api/v1/feedback")
    async def list_feedback(limit: int = 100):
        return {"items": store.list_feedback(limit)}

    @app.get("/api/v1/tools")
    async def list_tools():
        return {"items": tools.list_tools(), "write_capabilities": []}

    @app.get("/api/v1/knowledge")
    async def list_knowledge(tenant_id: str = "demo-shop", kind: str | None = None):
        return {"items": store.list_documents(tenant_id, kind)}

    @app.post("/api/v1/knowledge", status_code=201)
    async def upsert_knowledge(payload: DocumentRequest):
        return store.upsert_document(
            payload.tenant_id,
            payload.title,
            payload.content,
            payload.kind,
            payload.id,
            payload.metadata,
        )

    @app.post("/api/v1/knowledge/search")
    async def search_knowledge(payload: SearchRequest):
        docs = [
            KnowledgeDocument(
                d["id"],
                d["title"],
                d["content"],
                d["tenant_id"],
                d["kind"],
                d.get("metadata", {}),
            )
            for d in store.list_documents(payload.tenant_id)
        ]
        hits = await asyncio.to_thread(
            hybrid_search,
            payload.query,
            docs,
            tenant_id=payload.tenant_id,
            top_k=payload.top_k,
            semantic_embedder=embedding_provider,
        )
        return {
            "items": [
                {
                    "id": hit.document.id,
                    "title": hit.document.title,
                    "kind": hit.document.kind,
                    "snippet": hit.document.content[:240],
                    "citation": hit.citation,
                    "source": hit.document.metadata,
                    "score": hit.score,
                    "lexical_score": hit.lexical_score,
                    "semantic_score": hit.semantic_score,
                    "embedding_mode": hit.embedding_mode,
                }
                for hit in hits
            ]
        }

    @app.get("/api/v1/policies")
    async def list_policies(tenant_id: str = "demo-shop"):
        return {"items": store.list_policies(tenant_id)}

    @app.post("/api/v1/policies", status_code=201)
    async def upsert_policy(payload: PolicyRequest):
        return store.upsert_policy(
            payload.tenant_id, payload.name, payload.version, payload.content, payload.enabled
        )

    @app.get("/api/v1/metrics")
    async def metrics():
        return store.metrics()

    @app.get("/api/v1/audit")
    async def audit(limit: int = 100):
        return {"items": store.list_audit_events(limit)}

    @app.post("/api/v1/runs/{run_id}/replay")
    async def replay(run_id: str):
        old = store.get_run(run_id)
        if not old:
            raise HTTPException(404, detail={"code": "run_not_found"})
        snapshots = [event for event in store.get_events(run_id) if event["kind"] == "run.snapshot"]
        if not snapshots:
            raise HTTPException(
                409,
                detail={
                    "code": "snapshot_not_available",
                    "message": "该旧运行没有可回放的数据快照。",
                },
            )
        return await engine.run(
            old["conversation_id"],
            old["input"].get("message", ""),
            replay_snapshot=snapshots[-1]["payload"],
        )

    @app.get("/api/v1/evals/datasets")
    async def eval_datasets():
        from xiaoman.evaluation import list_datasets

        return {
            "items": [item for item in list_datasets() if item["name"].startswith("agriculture-")]
        }

    @app.post("/api/v1/evals/run")
    async def run_evals(dataset: str = "core", limit: int = 100):
        from xiaoman.evaluation import run_agriculture_evaluation, run_evaluation

        if dataset.startswith("agriculture-"):
            return await run_agriculture_evaluation(agriculture_agent, dataset, limit)

        return await run_evaluation(store, engine, dataset, limit)

    return app


def _json_response(status_code: int, content: dict[str, Any]):
    from fastapi.responses import JSONResponse

    return JSONResponse(status_code=status_code, content=content)


app = create_app()
