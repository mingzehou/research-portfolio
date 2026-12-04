import asyncio
import json

from xiaoman.agent.engine import AgentEngine
from xiaoman.agent.provider import DemoProvider, OpenAICompatibleProvider
from xiaoman.agent.tools import ToolRegistry
from xiaoman.demo_data import seed_demo
from xiaoman.storage import Store


def test_openai_compatible_provider_parses_schema_tool_calls(monkeypatch) -> None:
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        @staticmethod
        def json():
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "lookup_equipment",
                                        "arguments": json.dumps({"equipment_id": "MAQ-001"}),
                                    }
                                }
                            ]
                        }
                    }
                ]
            }

    class FakeAsyncClient:
        def __init__(self, *, timeout):
            captured["timeout"] = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, url, *, headers, json):
            captured.update(url=url, headers=headers, body=json)
            return FakeResponse()

    monkeypatch.setattr("xiaoman.agent.provider.httpx.AsyncClient", FakeAsyncClient)
    provider = OpenAICompatibleProvider("https://model.example/v1", "secret", "test-model")
    tools = [
        {
            "name": "lookup_equipment",
            "parameters": {
                "type": "object",
                "properties": {"equipment_id": {"type": "string", "enum": ["MAQ-001"]}},
                "required": ["equipment_id"],
            },
        }
    ]
    calls = asyncio.run(
        provider.select_tool_calls(system="selector", user="maintenance", tools=tools)
    )

    assert captured["url"] == "https://model.example/v1/chat/completions"
    assert captured["body"]["parallel_tool_calls"] is False
    assert calls[0].name == "lookup_equipment"
    assert calls[0].arguments == {"equipment_id": "MAQ-001"}


def test_agent_returns_grounded_human_reviewed_suggestion_and_trace(tmp_path) -> None:
    store = Store(tmp_path / "agent.sqlite3")
    store.initialize()
    seed_demo(store)
    conversation = store.create_conversation("demo-shop", "taobao", "customer-01")
    engine = AgentEngine(store, DemoProvider())

    result = asyncio.run(
        engine.run(
            conversation["id"], "订单 TM202611230001 收到时已经破损了，我上传了照片，能退吗？"
        )
    )

    assert result["decision"] == "merchant_responsible"
    assert result["requires_human"] is True
    assert result["auto_sent"] is False
    assert result["suggested_reply"]
    assert result["evidence"]
    assert result["run_id"]
    assert [event["kind"] for event in store.get_events(result["run_id"])][-1] == "run.completed"


def test_agent_does_not_guess_when_platform_receipt_is_not_delivery_evidence(tmp_path) -> None:
    store = Store(tmp_path / "agent.sqlite3")
    store.initialize()
    seed_demo(store)
    conversation = store.create_conversation("demo-shop", "douyin", "customer-02")
    engine = AgentEngine(store, DemoProvider())

    result = asyncio.run(
        engine.run(conversation["id"], "DY202611230002 显示已收货，但我没有拿到包裹")
    )

    assert result["decision"] == "needs_human"
    assert result["recommendation"] == "verify_delivery_evidence"
    assert result["requires_human"] is True
    assert result["refund_estimate"] is None


def test_order_id_is_detected_before_chinese_punctuation(tmp_path) -> None:
    store = Store(tmp_path / "agent.sqlite3")
    store.initialize()
    seed_demo(store)
    conversation = store.create_conversation("demo-shop", "douyin", "customer-02")

    result = asyncio.run(
        AgentEngine(store, DemoProvider()).run(
            conversation["id"], "抖音已收货但物流还在派送，我没有收到货，订单号DY202611230002。"
        )
    )

    assert result["decision"] == "needs_human"
    assert result["recommendation"] == "verify_delivery_evidence"
    assert result["evidence"]


def test_agent_uses_latest_enabled_tenant_policy_version(tmp_path) -> None:
    store = Store(tmp_path / "agent.sqlite3")
    store.initialize()
    seed_demo(store)
    store.upsert_policy("demo-shop", "standard-after-sales", "v2", {"return_days": 1}, enabled=True)
    conversation = store.create_conversation("demo-shop", "taobao", "customer-01")

    result = asyncio.run(
        AgentEngine(store, DemoProvider()).run(
            conversation["id"], "订单 TM202611230001 到货破损，我有照片，请退货"
        )
    )

    assert result["decision"] == "needs_human"
    assert result["recommendation"] == "check_shop_exception_policy"


def test_replay_uses_recorded_tool_and_retrieval_snapshots(tmp_path) -> None:
    store = Store(tmp_path / "agent.sqlite3")
    store.initialize()
    seed_demo(store)
    conversation = store.create_conversation("demo-shop", "taobao", "customer-01")
    engine = AgentEngine(store, DemoProvider())
    original = asyncio.run(
        engine.run(conversation["id"], "订单 TM202611230001 收到时破损了，我有照片")
    )
    snapshot_event = next(
        event for event in store.get_events(original["run_id"]) if event["kind"] == "run.snapshot"
    )
    store.upsert_document("demo-shop", "后来修改的规则", "演示用文本", "policy", "kb-return-window")

    class EmptyBackend:
        def get_order(self, order_id, tenant_id):
            return None

        def get_logistics(self, order_id, tenant_id):
            return []

        def get_product(self, sku_id, tenant_id):
            return None

        def get_customer_history(self, customer_id, tenant_id):
            return []

    replayed = asyncio.run(
        AgentEngine(store, DemoProvider(), ToolRegistry(EmptyBackend())).run(
            conversation["id"],
            "订单 TM202611230001 收到时破损了，我有照片",
            replay_snapshot=snapshot_event["payload"],
        )
    )
    assert replayed["decision"] == original["decision"]
    assert replayed["evidence"] == original["evidence"]
    assert replayed["replay_mode"] is True


def test_phone_numbers_are_redacted_before_persisting_messages_and_run_inputs(tmp_path) -> None:
    store = Store(tmp_path / "agent.sqlite3")
    store.initialize()
    seed_demo(store)
    conversation = store.create_conversation("demo-shop", "taobao", "customer-01")
    message = "我的手机号 13812345678，订单 TM202611230001 到货破损"
    result = asyncio.run(AgentEngine(store, DemoProvider()).run(conversation["id"], message))
    persisted = store.get_run(result["run_id"])["input"]["message"]
    history = " ".join(item["content"] for item in store.list_messages(conversation["id"]))
    assert "13812345678" not in persisted
    assert "13812345678" not in history
    assert "13812345678" not in result["suggested_reply"]
