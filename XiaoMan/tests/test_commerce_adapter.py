import httpx

from xiaoman.integrations.commerce import HttpCommerceBackend


def test_http_commerce_adapter_uses_tenant_scoped_read_only_contract() -> None:
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200, json={"id": "TM202611230001", "tenant_id": "shop-a", "raw_status": "已签收"}
        )

    backend = HttpCommerceBackend(
        "https://commerce.example/api", "secret-token", transport=httpx.MockTransport(handler)
    )
    result = backend.get_order("TM202611230001", "shop-a")
    assert result["id"] == "TM202611230001"
    assert seen[0].method == "GET"
    assert seen[0].url.path.endswith("/v1/tenants/shop-a/orders/TM202611230001")
    assert seen[0].headers["authorization"] == "Bearer secret-token"


def test_http_commerce_adapter_returns_none_for_missing_orders() -> None:
    backend = HttpCommerceBackend(
        "https://commerce.example/api",
        "",
        transport=httpx.MockTransport(lambda request: httpx.Response(404)),
    )
    assert backend.get_order("missing", "shop-a") is None
