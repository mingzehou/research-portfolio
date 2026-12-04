from datetime import UTC, datetime, timedelta

from xiaoman.domain.policy import CaseFacts, evaluate_case, normalize_platform_status


def test_platform_receipt_state_is_not_treated_as_delivery_confirmation() -> None:
    assert normalize_platform_status("douyin", "已收货") == "buyer_confirmed_receipt"
    assert normalize_platform_status("taobao", "已签收") == "delivered"
    assert normalize_platform_status("unknown", "已收货") == "unknown"


def test_insufficient_delivery_evidence_escalates_instead_of_blindly_assigning_blame() -> None:
    result = evaluate_case(
        CaseFacts(
            platform="douyin",
            issue="package_missing",
            order_status="buyer_confirmed_receipt",
            signed_at=None,
            amount="129.90",
            evidence=[],
        )
    )
    assert result.decision == "needs_human"
    assert result.confidence < 0.6
    assert "签收" in result.reason


def test_damage_with_photo_and_recent_delivery_returns_cited_recommendation() -> None:
    result = evaluate_case(
        CaseFacts(
            platform="taobao",
            issue="damaged_item",
            order_status="delivered",
            signed_at=(datetime.now(UTC) - timedelta(days=2)).isoformat(),
            amount="89.00",
            evidence=[{"type": "photo", "id": "evidence-photo-7"}],
        )
    )
    assert result.decision == "merchant_responsible"
    assert result.recommendation == "offer_return_or_refund"
    assert result.evidence_ids == ["evidence-photo-7"]
    assert result.refund_estimate == "89.00"


def test_high_risk_legal_threat_never_produces_compensation_promise() -> None:
    result = evaluate_case(
        CaseFacts(
            platform="taobao",
            issue="legal_threat",
            order_status="delivered",
            signed_at="2026-11-20T09:00:00+08:00",
            amount="89.00",
            evidence=[{"type": "photo", "id": "evidence-photo-7"}],
        )
    )
    assert result.decision == "high_risk_escalation"
    assert result.refund_estimate is None
    assert result.recommendation == "escalate_to_supervisor"
