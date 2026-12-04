import asyncio

import httpx
import pytest

from xiaoman.api import create_app
from xiaoman.config import Settings


def settings_for(tmp_path):
    return Settings(
        tmp_path,
        True,
        "demo",
        "https://api.openai.com/v1",
        "gpt-4.1-mini",
        "",
        "",
        "",
        2,
        8,
        5,
        16000,
        "",
        "",
        ("*",),
    )


async def client_for(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver")


def test_api_end_to_end_keeps_customer_send_out_of_scope(tmp_path) -> None:
    async def scenario():
        app = create_app(settings_for(tmp_path))
        async with app.router.lifespan_context(app):
            async with await client_for(app) as client:
                created = await client.post(
                    "/api/v1/conversations",
                    json={"platform": "taobao", "customer_id": "customer-01"},
                )
                assert created.status_code == 201
                conversation_id = created.json()["id"]
                run = await client.post(
                    f"/api/v1/conversations/{conversation_id}/suggest",
                    json={"message": "订单 TM202611230001 收到时破损了，我有照片"},
                )
                assert run.status_code == 200
                payload = run.json()
                assert payload["auto_sent"] is False
                assert payload["decision"] == "merchant_responsible"
                feedback = await client.post(
                    f"/api/v1/runs/{payload['run_id']}/feedback",
                    json={"action": "adopted", "rating": 5},
                )
                assert feedback.status_code == 201
                assert (await client.get(f"/api/v1/runs/{payload['run_id']}/events")).json()[
                    "events"
                ]
                assert (await client.get("/api/v1/metrics")).json()["run_count"] == 1

                streamed = await client.post(
                    f"/api/v1/conversations/{conversation_id}/suggest/stream",
                    json={"message": "订单 TM202611230001 到货破损，我有照片"},
                )
                assert streamed.status_code == 200
                assert "event: run.completed" in streamed.text
                assert "event: result" in streamed.text

    asyncio.run(scenario())


def test_api_requires_bearer_token_when_configured(tmp_path) -> None:
    settings = Settings(
        tmp_path,
        True,
        "demo",
        "https://api.openai.com/v1",
        "gpt-4.1-mini",
        "",
        "",
        "",
        2,
        8,
        5,
        16000,
        "a-long-demo-token",
        "",
        ("*",),
    )

    async def scenario():
        app = create_app(settings)
        async with app.router.lifespan_context(app):
            async with await client_for(app) as client:
                assert (await client.get("/api/v1/tools")).status_code == 401
                assert (
                    await client.get(
                        "/api/v1/tools", headers={"Authorization": "Bearer a-long-demo-token"}
                    )
                ).status_code == 200

    asyncio.run(scenario())


def test_agent_role_can_work_cases_but_cannot_edit_policies(tmp_path) -> None:
    settings = Settings(
        tmp_path,
        True,
        "demo",
        "https://api.openai.com/v1",
        "gpt-4.1-mini",
        "",
        "",
        "",
        2,
        8,
        5,
        16000,
        "",
        "agent-secret",
        ("*",),
    )

    async def scenario():
        app = create_app(settings)
        async with app.router.lifespan_context(app):
            async with await client_for(app) as client:
                headers = {"Authorization": "Bearer agent-secret"}
                assert (await client.get("/api/v1/tools", headers=headers)).status_code == 200
                denied = await client.post(
                    "/api/v1/policies",
                    headers=headers,
                    json={"name": "test", "version": "v1", "content": {}},
                )
                assert denied.status_code == 403
                assert (await client.get("/api/v1/audit", headers=headers)).status_code == 403

    asyncio.run(scenario())


def test_non_demo_mode_refuses_to_start_with_demo_backends(tmp_path) -> None:
    settings = Settings(
        tmp_path,
        False,
        "demo",
        "https://api.openai.com/v1",
        "gpt-4.1-mini",
        "",
        "",
        "",
        2,
        8,
        5,
        16000,
        "",
        "",
        ("*",),
    )
    with pytest.raises(
        RuntimeError, match="OpenAI-compatible model and an agriculture or commerce API"
    ):
        create_app(settings)
