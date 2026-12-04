"""Synthetic demo records. No customer or employer data is embedded in this project."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from xiaoman.agriculture_data import public_reference_documents
from xiaoman.storage import Store

_demo_delivery = datetime.now(UTC) - timedelta(days=2)

ORDERS: dict[str, dict[str, Any]] = {
    "TM202611230001": {
        "id": "TM202611230001",
        "tenant_id": "demo-shop",
        "platform": "taobao",
        "customer_id": "customer-01",
        "raw_status": "已签收",
        "order_status": "delivered",
        "signed_at": _demo_delivery.isoformat(),
        "amount": "89.00",
        "sku_id": "SKU-DRESS-01",
        "item_name": "简约通勤连衣裙",
        "evidence": [
            {
                "id": "ev-photo-001",
                "type": "photo",
                "label": "买家上传的破损照片",
                "source": "conversation_attachment",
            }
        ],
    },
    "DY202611230002": {
        "id": "DY202611230002",
        "tenant_id": "demo-shop",
        "platform": "douyin",
        "customer_id": "customer-02",
        "raw_status": "已收货",
        "order_status": "buyer_confirmed_receipt",
        "signed_at": None,
        "amount": "129.90",
        "sku_id": "SKU-SWEATER-02",
        "item_name": "羊毛混纺套头衫",
        "evidence": [],
    },
    "JD202611230003": {
        "id": "JD202611230003",
        "tenant_id": "demo-shop",
        "platform": "jd",
        "customer_id": "customer-03",
        "raw_status": "配送中",
        "order_status": "in_transit",
        "signed_at": None,
        "amount": "59.90",
        "sku_id": "SKU-SHOES-03",
        "item_name": "轻便休闲鞋",
        "evidence": [],
    },
}

LOGISTICS: dict[str, list[dict[str, str]]] = {
    "TM202611230001": [
        {"at": (_demo_delivery - timedelta(hours=15)).isoformat(), "status": "运输中", "detail": "武汉转运中心发出"},
        {"at": _demo_delivery.isoformat(), "status": "已签收", "detail": "本人签收"},
    ],
    "DY202611230002": [
        {"at": "2026-11-21T13:20:00+08:00", "status": "派送中", "detail": "正在派送"}
    ],
    "JD202611230003": [
        {"at": "2026-11-23T10:10:00+08:00", "status": "配送中", "detail": "配送站点处理中"}
    ],
}

PRODUCTS: dict[str, dict[str, Any]] = {
    "SKU-DRESS-01": {
        "id": "SKU-DRESS-01",
        "name": "简约通勤连衣裙",
        "material": "聚酯纤维混纺",
        "size_note": "尺码表见商品页",
        "return_days": 7,
    },
    "SKU-SWEATER-02": {
        "id": "SKU-SWEATER-02",
        "name": "羊毛混纺套头衫",
        "material": "羊毛混纺",
        "care": "建议冷水轻柔洗涤",
        "return_days": 7,
    },
    "SKU-SHOES-03": {
        "id": "SKU-SHOES-03",
        "name": "轻便休闲鞋",
        "material": "合成革/橡胶底",
        "return_days": 7,
    },
}

HISTORY: dict[str, list[dict[str, str]]] = {
    "customer-01": [{"date": "2026-08-02", "summary": "咨询过尺码，已正常解决。", "risk": "low"}],
    "customer-02": [],
    "customer-03": [{"date": "2026-10-12", "summary": "咨询过配送进度。", "risk": "low"}],
}


def seed_demo(store: Store) -> None:
    docs = [
        (
            "kb-return-window",
            "退货时效",
            "商品签收后七天内，可按店铺售后政策申请退货退款。超过时限时转人工复核，再按授权确定处理方案。",
            "policy",
        ),
        (
            "kb-damage-proof",
            "商品破损凭证",
            "商品破损问题依次核对订单、物流签收时间和清晰照片；凭证齐全后按店铺规则确定处理方案。",
            "sop",
        ),
        (
            "kb-platform-status",
            "平台状态口径",
            "抖音订单的‘已收货’记录买家确认；承运商签收时间以物流轨迹为准，轨迹显示‘已签收’后再记录送达时间。",
            "platform_rule",
        ),
        (
            "kb-refund-estimate",
            "退款金额口径",
            "退款参考额按订单实付金额和店铺规则计算；退款与赔付方案由有权限的坐席确认。",
            "policy",
        ),
        (
            "kb-injury-escalation",
            "人身安全与监管投诉升级",
            "遇到过敏、人身伤害、假货指控、12315、律师函或平台仲裁，转主管核实并统一回复。",
            "risk",
        ),
        (
            "kb-missing-package",
            "未收到货处理",
            "买家反馈未收到包裹时，先核对物流公司、签收凭证、签收人和地址；将平台确认状态与承运商轨迹分别记录。",
            "sop",
        ),
        (
            "kb-tone",
            "建议话术语气",
            "先回应买家感受，再说明已核实事实，并提出清楚的下一步。处理方案按已核实的店铺规则说明。",
            "tone",
        ),
        (
            "kb-return-shipping",
            "质量问题退货运费",
            "质量问题经人工核实后，按店铺规则确定退货运费承担方；核对订单和凭证后再告知买家。",
            "policy",
        ),
        (
            "kb-privacy",
            "客户隐私处理",
            "运行记录保留脱敏后的客户信息，仅记录处理所需字段；密钥、完整手机号、地址和支付凭证由受控数据源管理。",
            "security",
        ),
    ]
    for ident, title, content, kind in docs:
        store.upsert_document("demo-shop", title, content, kind, ident)
    store.upsert_policy(
        "demo-shop",
        "standard-after-sales",
        "v1",
        {"return_days": 7, "auto_send": False, "max_auto_refund": "0.00"},
    )
    seed_agriculture(store)


def seed_agriculture(store: Store) -> None:
    for document in public_reference_documents():
        store.upsert_document(
            "demo-farm",
            document["title"],
            document["content"],
            document["kind"],
            document["id"],
            document["metadata"],
        )
    store.upsert_policy(
        "demo-farm",
        "agri-service-routing",
        "2026.1",
        {
            "source_policy": "label_and_manual_first",
            "external_message_requires_review": True,
            "pesticide_use_requires_verified_label": True,
            "safety_incident_escalation": "urgent",
            "research_records_are_versioned": True,
        },
    )
