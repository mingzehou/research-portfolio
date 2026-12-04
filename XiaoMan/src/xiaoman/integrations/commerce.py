from __future__ import annotations

from typing import Any
from urllib.parse import quote

import httpx


class HttpCommerceBackend:
    """Read-only connector contract for an existing commerce/order service."""

    def __init__(
        self,
        base_url: str,
        token: str = "",
        timeout_seconds: float = 5,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout_seconds = timeout_seconds
        self.transport = transport

    def _get(self, path: str) -> Any:
        headers = {"Accept": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        try:
            with httpx.Client(timeout=self.timeout_seconds, transport=self.transport) as client:
                response = client.get(f"{self.base_url}{path}", headers=headers)
            if response.status_code == 404:
                return None
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as exc:
            # Exclude URL, headers, and response body so bearer credentials and customer data stay private.
            raise RuntimeError(f"commerce_backend_unavailable:{type(exc).__name__}") from None

    @staticmethod
    def _tenant(tenant_id: str) -> str:
        return quote(tenant_id, safe="")

    @staticmethod
    def _id(value: str) -> str:
        return quote(value, safe="")

    def get_order(self, order_id: str, tenant_id: str) -> dict[str, Any] | None:
        value = self._get(f"/v1/tenants/{self._tenant(tenant_id)}/orders/{self._id(order_id)}")
        return value if isinstance(value, dict) else None

    def get_logistics(self, order_id: str, tenant_id: str) -> list[dict[str, Any]]:
        value = self._get(
            f"/v1/tenants/{self._tenant(tenant_id)}/orders/{self._id(order_id)}/logistics"
        )
        if isinstance(value, dict):
            value = value.get("items", [])
        return value if isinstance(value, list) else []

    def get_product(self, sku_id: str, tenant_id: str) -> dict[str, Any] | None:
        value = self._get(f"/v1/tenants/{self._tenant(tenant_id)}/products/{self._id(sku_id)}")
        return value if isinstance(value, dict) else None

    def get_customer_history(self, customer_id: str, tenant_id: str) -> list[dict[str, Any]]:
        value = self._get(
            f"/v1/tenants/{self._tenant(tenant_id)}/customers/{self._id(customer_id)}/history"
        )
        if isinstance(value, dict):
            value = value.get("items", [])
        return value if isinstance(value, list) else []
