from __future__ import annotations

import hashlib
from typing import Any
from urllib.parse import quote

import httpx

from xiaoman.agriculture_data import (
    BATCHES,
    EQUIPMENT,
    PARTS,
    PESTICIDE_RECORDS,
    SALES_ORDERS,
    SERVICE_HISTORY,
    TENANT_ID,
    TRIALS,
)


class DemoAgricultureBackend:
    """Tenant-scoped agricultural records for local demonstrations."""

    @staticmethod
    def _visible(tenant_id: str) -> bool:
        return tenant_id == TENANT_ID

    def get_equipment(self, equipment_id: str, tenant_id: str) -> dict[str, Any] | None:
        item = EQUIPMENT.get(equipment_id) if self._visible(tenant_id) else None
        return dict(item) if item else None

    def get_service_history(self, equipment_id: str, tenant_id: str) -> list[dict[str, Any]]:
        if not self._visible(tenant_id):
            return []
        return [dict(item) for item in SERVICE_HISTORY.get(equipment_id, [])]

    def get_part(self, part_id: str, tenant_id: str) -> dict[str, Any] | None:
        item = PARTS.get(part_id) if self._visible(tenant_id) else None
        return dict(item) if item else None

    def get_pesticide_registration(
        self, registration_id: str, tenant_id: str
    ) -> dict[str, Any] | None:
        item = PESTICIDE_RECORDS.get(registration_id) if self._visible(tenant_id) else None
        return dict(item) if item else None

    def get_trial(self, trial_id: str, tenant_id: str) -> dict[str, Any] | None:
        item = TRIALS.get(trial_id) if self._visible(tenant_id) else None
        return dict(item) if item else None

    def get_sales_order(self, sales_order_id: str, tenant_id: str) -> dict[str, Any] | None:
        item = SALES_ORDERS.get(sales_order_id) if self._visible(tenant_id) else None
        return dict(item) if item else None

    def get_product_batch(self, batch_id: str, tenant_id: str) -> dict[str, Any] | None:
        item = BATCHES.get(batch_id) if self._visible(tenant_id) else None
        return dict(item) if item else None

    def list_assets(self, tenant_id: str) -> dict[str, list[dict[str, Any]]]:
        if not self._visible(tenant_id):
            return {
                "equipment": [],
                "pesticides": [],
                "trials": [],
                "parts": [],
                "sales_orders": [],
                "batches": [],
            }
        return {
            "equipment": [dict(item) for item in EQUIPMENT.values()],
            "pesticides": [dict(item) for item in PESTICIDE_RECORDS.values()],
            "trials": [dict(item) for item in TRIALS.values()],
            "parts": [dict(item) for item in PARTS.values()],
            "sales_orders": [dict(item) for item in SALES_ORDERS.values()],
            "batches": [dict(item) for item in BATCHES.values()],
        }

    def create_service_case(self, case: dict[str, Any], tenant_id: str) -> dict[str, Any]:
        return {"accepted": self._visible(tenant_id), "external_id": case.get("id"), "mode": "demo"}


class HttpAgricultureBackend:
    """REST adapter for farm equipment, parts, registration, trial and sales systems."""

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

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        headers = {"Accept": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if payload is not None:
            headers["Content-Type"] = "application/json"
            key = str(payload.get("idempotency_key", ""))
            if key:
                headers["Idempotency-Key"] = key
        try:
            with httpx.Client(timeout=self.timeout_seconds, transport=self.transport) as client:
                response = client.request(
                    method, f"{self.base_url}{path}", headers=headers, json=payload
                )
            if response.status_code == 404:
                return None
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as exc:
            raise RuntimeError(f"agriculture_backend_unavailable:{type(exc).__name__}") from None

    @staticmethod
    def _tenant(tenant_id: str) -> str:
        return quote(tenant_id, safe="")

    @staticmethod
    def _id(value: str) -> str:
        return quote(value, safe="")

    def _tenant_path(self, tenant_id: str) -> str:
        return f"/v1/tenants/{self._tenant(tenant_id)}"

    def get_equipment(self, equipment_id: str, tenant_id: str) -> dict[str, Any] | None:
        value = self._request(
            "GET", f"{self._tenant_path(tenant_id)}/equipment/{self._id(equipment_id)}"
        )
        return value if isinstance(value, dict) else None

    def get_service_history(self, equipment_id: str, tenant_id: str) -> list[dict[str, Any]]:
        value = self._request(
            "GET",
            f"{self._tenant_path(tenant_id)}/equipment/{self._id(equipment_id)}/service-history",
        )
        if isinstance(value, dict):
            value = value.get("items", [])
        return value if isinstance(value, list) else []

    def get_part(self, part_id: str, tenant_id: str) -> dict[str, Any] | None:
        value = self._request(
            "GET", f"{self._tenant_path(tenant_id)}/parts/{self._id(part_id)}/inventory"
        )
        return value if isinstance(value, dict) else None

    def get_pesticide_registration(
        self, registration_id: str, tenant_id: str
    ) -> dict[str, Any] | None:
        value = self._request(
            "GET",
            f"{self._tenant_path(tenant_id)}/pesticide-registrations/{self._id(registration_id)}",
        )
        return value if isinstance(value, dict) else None

    def get_trial(self, trial_id: str, tenant_id: str) -> dict[str, Any] | None:
        value = self._request("GET", f"{self._tenant_path(tenant_id)}/trials/{self._id(trial_id)}")
        return value if isinstance(value, dict) else None

    def get_sales_order(self, sales_order_id: str, tenant_id: str) -> dict[str, Any] | None:
        value = self._request(
            "GET", f"{self._tenant_path(tenant_id)}/sales-orders/{self._id(sales_order_id)}"
        )
        return value if isinstance(value, dict) else None

    def get_product_batch(self, batch_id: str, tenant_id: str) -> dict[str, Any] | None:
        value = self._request(
            "GET", f"{self._tenant_path(tenant_id)}/product-batches/{self._id(batch_id)}"
        )
        return value if isinstance(value, dict) else None

    def list_assets(self, tenant_id: str) -> dict[str, list[dict[str, Any]]]:
        value = self._request("GET", f"{self._tenant_path(tenant_id)}/catalog")
        if not isinstance(value, dict):
            return {
                "equipment": [],
                "pesticides": [],
                "trials": [],
                "parts": [],
                "sales_orders": [],
                "batches": [],
            }
        return {
            key: item if isinstance(item, list) else []
            for key, item in value.items()
            if key in {"equipment", "pesticides", "trials", "parts", "sales_orders", "batches"}
        } | {
            key: []
            for key in ("equipment", "pesticides", "trials", "parts", "sales_orders", "batches")
            if key not in value
        }

    def create_service_case(self, case: dict[str, Any], tenant_id: str) -> dict[str, Any] | None:
        value = self._request("POST", f"{self._tenant_path(tenant_id)}/service-cases", case)
        return value if isinstance(value, dict) else None


def idempotency_key(tenant_id: str, case_id: str, intent: str) -> str:
    raw = f"{tenant_id}:{case_id}:{intent}".encode()
    return hashlib.sha256(raw).hexdigest()
