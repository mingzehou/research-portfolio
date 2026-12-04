from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx


@dataclass(slots=True)
class Generation:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    model: str
    estimated_cost_usd: float


@dataclass(slots=True, frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]


class ModelProvider(Protocol):
    async def generate(self, *, system: str, user: str) -> Generation: ...

    async def select_tool_calls(
        self, *, system: str, user: str, tools: list[dict[str, Any]]
    ) -> list[ToolCall]: ...


class DemoProvider:
    """Deterministic response generator for offline demos and repeatable evaluation."""

    async def generate(self, *, system: str, user: str) -> Generation:
        started = time.perf_counter()
        data: dict[str, Any] = json.loads(user)
        if data.get("workflow") == "agriculture":
            facts = data.get("facts", {})
            steps = data.get("next_steps", [])
            citations = " ".join(data.get("citations", [])[:3])
            intent = data.get("intent")
            if intent == "machine_service" and facts.get("equipment"):
                machine = facts["equipment"]
                opening = f"已查到{machine.get('model', '该机具')}档案，累计工作 {machine.get('engine_hours', '—')} 小时。"
            elif intent == "parts_sales" and facts.get("available_quantity") is not None:
                opening = f"库存快照显示可用数量为 {facts['available_quantity']}。"
            elif intent == "trial_record" and facts.get("trial"):
                opening = f"已打开试验项目“{facts['trial'].get('title', '')}”和方案版本。"
            elif intent == "sales_support" and facts.get("sales_order"):
                opening = f"已查到销售订单 {facts['sales_order'].get('id', '')}。"
            else:
                opening = "已整理这条农业服务请求。"
            text = f"{opening}{' '.join(steps[:2])} {citations}".strip()
            await asyncio.sleep(0)
            return Generation(
                text,
                len(system + user) // 2,
                len(text) // 2,
                (time.perf_counter() - started) * 1000,
                "demo-agriculture-deterministic",
                0.0,
            )
        decision = data["decision"]
        docs = data.get("knowledge", [])
        citations = " ".join(item["citation"] for item in docs[:2])
        if decision == "merchant_responsible":
            text = f"很抱歉商品出现破损。我已根据订单和您提供的照片完成初步核对，建议按店铺售后规则为您处理退货退款，具体方案还需坐席确认。{citations}"
        elif decision == "high_risk_escalation":
            text = (
                "我理解您现在的担忧，已经为您记录并升级给售后主管核实，确认后会尽快与您沟通下一步。"
            )
        elif decision == "needs_human":
            text = f"我先帮您核实物流签收凭证和平台规则，确认信息后再为您说明处理方案。{citations}"
        else:
            text = f"我已查到相关信息，会按核实结果为您继续处理。{citations}"
        await asyncio.sleep(0)
        return Generation(
            text,
            len(system + user) // 2,
            len(text) // 2,
            (time.perf_counter() - started) * 1000,
            "demo-deterministic",
            0.0,
        )

    async def select_tool_calls(
        self, *, system: str, user: str, tools: list[dict[str, Any]]
    ) -> list[ToolCall]:
        """The offline provider leaves tool choice to deterministic domain routing."""
        await asyncio.sleep(0)
        return []


class OpenAICompatibleProvider:
    def __init__(
        self, base_url: str, api_key: str, model: str, timeout_seconds: float = 20.0
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds

    async def generate(self, *, system: str, user: str) -> Generation:
        started = time.perf_counter()
        body = {
            "model": self.model,
            "temperature": 0.2,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                    response = await client.post(
                        f"{self.base_url}/chat/completions", headers=headers, json=body
                    )
                response.raise_for_status()
                payload = response.json()
                text = payload["choices"][0]["message"]["content"]
                usage = payload.get("usage", {})
                prompt_tokens = int(usage.get("prompt_tokens", len(system + user) // 3))
                completion_tokens = int(usage.get("completion_tokens", len(text) // 3))
                # Rates are intentionally configurable in a future provider; report a labeled estimate.
                estimated_cost = prompt_tokens * 0.0000004 + completion_tokens * 0.0000016
                return Generation(
                    text,
                    prompt_tokens,
                    completion_tokens,
                    (time.perf_counter() - started) * 1000,
                    self.model,
                    estimated_cost,
                )
            except (httpx.HTTPError, KeyError, ValueError, IndexError) as exc:
                last_error = exc
                if attempt < 2:
                    await asyncio.sleep(0.2 * (2**attempt))
        raise RuntimeError(
            f"model_provider_unavailable: {type(last_error).__name__ if last_error else 'unknown'}"
        ) from last_error

    async def select_tool_calls(
        self, *, system: str, user: str, tools: list[dict[str, Any]]
    ) -> list[ToolCall]:
        if not tools:
            return []
        body = {
            "model": self.model,
            "temperature": 0,
            "tool_choice": "auto",
            "parallel_tool_calls": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "tools": [{"type": "function", "function": tool} for tool in tools],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(
                    f"{self.base_url}/chat/completions", headers=headers, json=body
                )
            response.raise_for_status()
            message = response.json()["choices"][0]["message"]
            calls = []
            for item in message.get("tool_calls", [])[:3]:
                function = item.get("function", {})
                name = str(function.get("name", ""))
                arguments = json.loads(function.get("arguments", "{}"))
                if isinstance(arguments, dict):
                    calls.append(ToolCall(name=name, arguments=arguments))
            return calls
        except (httpx.HTTPError, KeyError, ValueError, IndexError, TypeError) as exc:
            raise RuntimeError(f"model_tool_selection_unavailable:{type(exc).__name__}") from None
