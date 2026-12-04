import httpx
import pytest

from xiaoman.integrations.agriculture import HttpAgricultureBackend, idempotency_key


def test_http_agriculture_adapter_scopes_and_authenticates_registration_lookup() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"registration_id": "PD12345678", "status": "active"})

    backend = HttpAgricultureBackend(
        "https://agri.example/api",
        "secret-token",
        transport=httpx.MockTransport(handler),
    )
    result = backend.get_pesticide_registration("PD12345678", "farm north")

    assert result["status"] == "active"
    assert requests[0].url.raw_path.endswith(
        b"/v1/tenants/farm%20north/pesticide-registrations/PD12345678"
    )
    assert requests[0].headers["authorization"] == "Bearer secret-token"


def test_http_service_case_write_uses_idempotency_key() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(201, json={"case_id": "remote-1", "status": "accepted"})

    backend = HttpAgricultureBackend(
        "https://agri.example/api", transport=httpx.MockTransport(handler)
    )
    key = idempotency_key("farm-a", "svc_123", "machine_service")
    result = backend.create_service_case({"id": "svc_123", "idempotency_key": key}, "farm-a")

    assert result["case_id"] == "remote-1"
    assert seen[0].method == "POST"
    assert seen[0].headers["idempotency-key"] == key
    assert seen[0].url.path.endswith("/v1/tenants/farm-a/service-cases")


def test_http_agriculture_adapter_does_not_expose_credentials_on_failure() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="sensitive upstream detail")

    backend = HttpAgricultureBackend(
        "https://agri.example/api",
        "secret-token",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(RuntimeError) as exc:
        backend.get_equipment("MAQ-001", "farm-a")
    assert "secret-token" not in str(exc.value)
    assert "sensitive upstream detail" not in str(exc.value)


def test_batch_lookup_uses_tenant_path_and_url_encodes_the_batch_identifier() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"id": "LOT/DEMO 7", "orders": []})

    backend = HttpAgricultureBackend(
        "https://agri.example/api", transport=httpx.MockTransport(handler)
    )
    result = backend.get_product_batch("LOT/DEMO 7", "farm north")

    assert result["id"] == "LOT/DEMO 7"
    assert requests[0].url.raw_path.endswith(
        b"/v1/tenants/farm%20north/product-batches/LOT%2FDEMO%207"
    )


def test_demo_batch_lookup_respects_tenant_boundary() -> None:
    from xiaoman.integrations.agriculture import DemoAgricultureBackend

    backend = DemoAgricultureBackend()

    assert backend.get_product_batch("L2026-071", "demo-farm")["synthetic"] is True
    assert backend.get_product_batch("L2026-071", "another-farm") is None
