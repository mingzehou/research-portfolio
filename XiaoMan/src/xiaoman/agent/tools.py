from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from xiaoman.demo_data import HISTORY, LOGISTICS, ORDERS, PRODUCTS


@dataclass(slots=True, frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    permission: str = "read"
    idempotent: bool = True


class DemoCommerceBackend:
    def get_order(self, order_id: str, tenant_id: str) -> dict[str, Any] | None:
        order = ORDERS.get(order_id)
        return dict(order) if order and order["tenant_id"] == tenant_id else None

    def get_logistics(self, order_id: str, tenant_id: str) -> list[dict[str, str]]:
        order = ORDERS.get(order_id)
        return LOGISTICS.get(order_id, []) if order and order["tenant_id"] == tenant_id else []

    def get_product(self, sku_id: str, tenant_id: str) -> dict[str, Any] | None:
        product = PRODUCTS.get(sku_id)
        return dict(product) if product else None

    def get_customer_history(self, customer_id: str, tenant_id: str) -> list[dict[str, str]]:
        return HISTORY.get(customer_id, [])


class ToolRegistry:
    """Explicit allow-list for read-only demo tools; no arbitrary code or write operation."""

    def __init__(self, backend: Any | None = None) -> None:
        self.backend = backend or DemoCommerceBackend()
        self.specs = [
            ToolSpec("get_order", "按订单号查询订单状态、商品和实付金额", {"order_id": "string"}),
            ToolSpec("get_logistics", "查询物流轨迹和承运商签收记录", {"order_id": "string"}),
            ToolSpec("get_product", "查询商品 SKU 的基础信息和退货时限", {"sku_id": "string"}),
            ToolSpec("get_customer_history", "查询脱敏后的近期客服摘要", {"customer_id": "string"}),
        ]
        self._handlers: dict[str, Callable[..., Any]] = {
            "get_order": self.backend.get_order,
            "get_logistics": self.backend.get_logistics,
            "get_product": self.backend.get_product,
            "get_customer_history": self.backend.get_customer_history,
        }

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": s.name,
                "description": s.description,
                "parameters": s.parameters,
                "permission": s.permission,
                "idempotent": s.idempotent,
            }
            for s in self.specs
        ]

    def call(self, name: str, arguments: dict[str, Any], *, tenant_id: str) -> dict[str, Any]:
        if name not in self._handlers:
            raise ValueError(f"tool_not_allowed: {name}")
        clean = {
            str(k): str(v)[:160]
            for k, v in arguments.items()
            if k in {"order_id", "sku_id", "customer_id"}
        }
        if name in {"get_order", "get_logistics"} and not clean.get("order_id"):
            return {"ok": False, "error": "invalid_tool_arguments", "hint": "缺少有效订单号。"}
        try:
            data = self._handlers[name](**clean, tenant_id=tenant_id)
        except (RuntimeError, TimeoutError) as exc:
            return {
                "ok": False,
                "error": "backend_unavailable",
                "hint": "订单数据暂时不可用，请稍后重试或人工核实。",
                "error_type": type(exc).__name__,
            }
        if name == "get_order" and (not data or data.get("tenant_id") != tenant_id):
            return {
                "ok": False,
                "error": "order_not_found",
                "hint": "未查到该店铺下的订单，请核实订单号。",
            }
        return {"ok": True, "data": data}

    @staticmethod
    def find_order_id(message: str) -> str | None:
        # Chinese text is considered a word by Python's Unicode regex engine, so use
        # ASCII alphanumeric guards instead of ``\b`` around identifiers.
        match = re.search(r"(?<![A-Z0-9])(?:TM|DY|JD)\d{12}(?![A-Z0-9])", message.upper())
        return match.group(0) if match else None
