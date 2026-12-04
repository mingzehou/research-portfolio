from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

_STATUS_MAP: dict[str, dict[str, str]] = {
    "taobao": {"待发货": "awaiting_shipment", "运输中": "in_transit", "已签收": "delivered"},
    "tmall": {"待发货": "awaiting_shipment", "运输中": "in_transit", "已签收": "delivered"},
    "douyin": {
        "待发货": "awaiting_shipment",
        "运输中": "in_transit",
        "已收货": "buyer_confirmed_receipt",
        "已签收": "delivered",
    },
    "jd": {"待出库": "awaiting_shipment", "配送中": "in_transit", "已签收": "delivered"},
}


@dataclass(slots=True)
class CaseFacts:
    platform: str
    issue: str
    order_status: str
    signed_at: str | None
    amount: str
    evidence: list[dict[str, Any]] = field(default_factory=list)
    customer_message: str = ""
    policy: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class PolicyDecision:
    decision: str
    recommendation: str
    reason: str
    confidence: float
    evidence_ids: list[str] = field(default_factory=list)
    refund_estimate: str | None = None
    policy_version: str = "policy-demo-1.0"
    requires_human: bool = True


def normalize_platform_status(platform: str, raw_status: str) -> str:
    """Normalize only known platform-specific states; never infer delivery from receipt wording."""
    return _STATUS_MAP.get(platform.lower().strip(), {}).get(raw_status.strip(), "unknown")


def _money(value: str) -> Decimal | None:
    try:
        amount = Decimal(value).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    except (InvalidOperation, ValueError):
        return None
    return amount if amount.is_finite() and amount >= 0 else None


def _signed_within_days(value: str | None, days: int) -> bool | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    now = datetime.now(UTC)
    age = (now - parsed).total_seconds() / 86400
    return 0 <= age <= days


def evaluate_case(facts: CaseFacts) -> PolicyDecision:
    """Conservative, deterministic decision support. Every outcome still requires an agent."""
    ids = [str(item["id"]) for item in facts.evidence if item.get("id")]
    policy_version = str(facts.policy.get("version", "policy-demo-1.0"))
    issue = facts.issue.lower().strip()
    status = facts.order_status

    if issue in {"legal_threat", "12315", "lawsuit", "威胁投诉", "人身伤害", "过敏"}:
        return PolicyDecision(
            decision="high_risk_escalation",
            recommendation="escalate_to_supervisor",
            reason="涉及法律、监管或人身安全风险，需主管核实后处理。",
            confidence=0.99,
            evidence_ids=ids,
            policy_version=policy_version,
        )

    if status == "buyer_confirmed_receipt":
        return PolicyDecision(
            decision="needs_human",
            recommendation="verify_delivery_evidence",
            reason="平台确认收货已记录。承运商签收时间请以物流轨迹为准。",
            confidence=0.42,
            evidence_ids=ids,
            policy_version=policy_version,
        )

    if status not in {"delivered", "merchant_responsible", "in_transit", "awaiting_shipment"}:
        return PolicyDecision(
            decision="needs_human",
            recommendation="request_order_or_logistics_evidence",
            reason="请补充订单状态或相关凭证，核实后再判断责任。",
            confidence=0.25,
            evidence_ids=ids,
            policy_version=policy_version,
        )

    if issue in {"package_missing", "未收到", "missing_package"}:
        return PolicyDecision(
            decision="needs_human",
            recommendation="verify_delivery_evidence",
            reason="请提供承运商签收凭证，核验后再判断妥投情况与责任归属。",
            confidence=0.45,
            evidence_ids=ids,
            policy_version=policy_version,
        )

    if issue in {"damaged_item", "商品破损", "quality_issue", "质量问题"}:
        has_photo = any(
            item.get("type") in {"photo", "image", "damage_photo"} for item in facts.evidence
        )
        delivered_recently = _signed_within_days(
            facts.signed_at, int(facts.policy.get("return_days", 7))
        )
        if status != "delivered" or not has_photo or delivered_recently is None:
            return PolicyDecision(
                decision="needs_human",
                recommendation="collect_damage_and_delivery_evidence",
                reason="请补充签收时间和商品破损凭证，以便核对售后时效与处理方案。",
                confidence=0.48,
                evidence_ids=ids,
                policy_version=policy_version,
            )
        if not delivered_recently:
            return PolicyDecision(
                decision="needs_human",
                recommendation="check_shop_exception_policy",
                reason="已超出示例规则的退货时限，需按店铺规则人工复核。",
                confidence=0.62,
                evidence_ids=ids,
                policy_version=policy_version,
            )
        amount = _money(facts.amount)
        refund_estimate = f"{amount:.2f}" if amount is not None else None
        return PolicyDecision(
            decision="merchant_responsible",
            recommendation="offer_return_or_refund",
            reason="物流已签收且有商品破损凭证，建议按店铺退货规则处理并由坐席确认。",
            confidence=0.82,
            evidence_ids=ids,
            policy_version=policy_version,
            refund_estimate=refund_estimate,
        )

    return PolicyDecision(
        decision="needs_human",
        recommendation="review_case_manually",
        reason="当前问题暂未覆盖在现有规则中，建议人工核实后处理。",
        confidence=0.4,
        evidence_ids=ids,
        policy_version=policy_version,
    )
