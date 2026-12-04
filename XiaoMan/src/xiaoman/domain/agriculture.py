from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Literal

Intent = Literal[
    "safety_incident",
    "machine_service",
    "pesticide_label",
    "trial_record",
    "parts_sales",
    "sales_support",
    "product_complaint",
    "maintenance_planning",
    "warranty_intake",
    "sprayer_calibration",
    "batch_traceability",
    "sales_return",
    "general_agriculture",
]


@dataclass(slots=True, frozen=True)
class RiskAssessment:
    level: Literal["low", "medium", "high", "critical"]
    code: str
    queue: str
    rationale: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


_MACHINE_INJURY = re.compile(r"(受伤|压伤|卷入|翻车|起火|着火|漏电|爆炸|人员伤害)")
_PESTICIDE_EXPOSURE = re.compile(
    r"(中毒|误服|误喝|喝下|吞服|吞下|吸入.{0,8}(药|农药|药液)|溅.{0,8}(眼|眼睛)|眼睛.{0,8}(药|药液))"
)
_PESTICIDE_SPILL = re.compile(
    r"(药害|飘移|漂移|鱼虾.{0,6}(死|异常)|水源.{0,8}(污染|进药)|污染.{0,8}(水源|河|鱼))"
)
_MACHINE_FAULT = re.compile(
    r"(过热|高温|温度偏高|水温.{0,5}(报警|偏高)|异响|刹车失灵|制动失灵|液压.{0,5}(爆管|管裂|裂开|破裂)|油喷出来)"
)


def detect_risk(message: str) -> RiskAssessment:
    text = message.lower()
    if _PESTICIDE_EXPOSURE.search(text):
        return RiskAssessment(
            "critical", "pesticide_exposure", "应急与植保主管", "出现疑似农药暴露或急性不适描述"
        )
    if _MACHINE_INJURY.search(text):
        return RiskAssessment(
            "critical", "machine_safety_event", "应急与质量负责人", "出现人身伤害或设备火灾描述"
        )
    if _PESTICIDE_SPILL.search(text):
        return RiskAssessment(
            "high",
            "environmental_or_crop_incident",
            "植保与环境合规",
            "出现药害、漂移或环境影响描述",
        )
    if any(word in text for word in ("监管", "12315", "律师函", "集体投诉", "事故报告")):
        return RiskAssessment(
            "high", "regulatory_complaint", "质量与合规负责人", "需按投诉流程留痕核查"
        )
    if _MACHINE_FAULT.search(text):
        return RiskAssessment("high", "machine_fault", "农机技术支持", "故障可能影响作业或人员安全")
    return RiskAssessment("low", "routine_support", "农业服务坐席", "常规咨询与服务请求")


def classify_intent(message: str) -> Intent:
    text = message.lower()
    risk = detect_risk(text)
    if risk.level in {"critical", "high"} and risk.code != "machine_fault":
        return "safety_incident"
    if any(word in text for word in ("校准喷头", "喷头校准", "喷量校准", "喷雾校准", "校准喷雾")):
        return "sprayer_calibration"
    if any(word in text for word in ("申请退货", "申请退款", "申请换货", "退换货", "退货申请")):
        return "sales_return"
    if any(word in text for word in ("三包", "保修申请", "申请保修", "保修期", "保修到期")):
        return "warranty_intake"
    if any(word in text for word in ("保养计划", "下次保养", "保养到期", "保养周期", "保养工时")):
        return "maintenance_planning"
    if any(word in text for word in ("质量投诉", "质量问题", "瓶盖漏", "包装漏", "批次异常")):
        return "product_complaint"
    if any(word in text for word in ("追溯批次", "批次追溯", "批次流向", "销售去向", "批号追溯")):
        return "batch_traceability"
    if any(
        word in text
        for word in (
            "登记证",
            "标签",
            "安全间隔期",
            "农药",
            "除草剂",
            "杀菌剂",
            "杀虫剂",
            "适用作物",
        )
    ):
        return "pesticide_label"
    if re.search(r"\btrial-[a-z0-9-]+\b", text) or any(
        word in text
        for word in ("试验", "小区", "处理组", "样品批次", "观察记录", "药效数据", "残留数据")
    ):
        return "trial_record"
    if any(word in text for word in ("备件", "配件", "滤芯", "喷嘴库存", "库存")):
        return "parts_sales"
    if re.search(r"\b(?:MAQ|EQ)-[A-Z0-9-]+\b", text) or any(
        word in text
        for word in (
            "报修",
            "维修",
            "保养",
            "故障",
            "发动机",
            "拖拉机",
            "收割机",
            "播种机",
            "植保机",
            "水温报警",
            "机具",
            "液压",
        )
    ):
        return "machine_service"
    if any(word in text for word in ("订单", "发货", "报价", "购买", "销售", "到货")):
        return "sales_support"
    if any(word in text for word in ("投诉",)):
        return "product_complaint"
    return "general_agriculture"


def extract_identifiers(message: str) -> dict[str, str]:
    patterns = {
        "equipment_id": r"(?<![A-Z0-9])(?:MAQ|EQ)-[A-Z0-9-]{2,24}(?![A-Z0-9])",
        "registration_id": r"(?<![A-Z0-9])(?:DEMO-REG-[A-Z0-9-]{3,24}|(?:PD|WP|LS|GH)\d{5,12})(?![A-Z0-9])",
        "trial_id": r"(?<![A-Z0-9])TRIAL-[A-Z0-9-]{4,32}(?![A-Z0-9])",
        "part_id": r"(?<![A-Z0-9])PRT-[A-Z0-9-]{3,24}(?![A-Z0-9])",
        "sales_order_id": r"(?<![A-Z0-9])SO-[A-Z0-9-]{4,24}(?![A-Z0-9])",
        "batch_id": r"(?<![A-Z0-9])(?:L|LOT)[A-Z0-9-]{4,30}(?![A-Z0-9])",
    }
    result: dict[str, str] = {}
    upper = message.upper()
    for name, pattern in patterns.items():
        match = re.search(pattern, upper)
        if match:
            result[name] = match.group(0)
    return result


def calculate_spray_rate(
    flow_l_min_per_nozzle: float,
    speed_kmh: float,
    spacing_m: float,
    target_rate_l_ha: float | None = None,
    tolerance_percent: float = 10.0,
) -> dict[str, float | str | None]:
    """Calculate measured carrier volume in L/ha from nozzle output and travel geometry."""
    values = [flow_l_min_per_nozzle, speed_kmh, spacing_m, tolerance_percent]
    if target_rate_l_ha is not None:
        values.append(target_rate_l_ha)
    if any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("calibration_inputs_must_be_positive_and_finite")
    if tolerance_percent >= 100:
        raise ValueError("tolerance_must_be_less_than_100")

    rate = 600 * flow_l_min_per_nozzle / (speed_kmh * spacing_m)
    deviation = (
        (rate - target_rate_l_ha) / target_rate_l_ha * 100 if target_rate_l_ha is not None else None
    )
    status = (
        "measured"
        if deviation is None
        else "within_target"
        if abs(deviation) <= tolerance_percent
        else "outside_target"
    )
    return {
        "rate_l_ha": round(rate, 2),
        "target_rate_l_ha": target_rate_l_ha,
        "deviation_percent": round(deviation, 2) if deviation is not None else None,
        "tolerance_percent": tolerance_percent,
        "status": status,
    }


def extract_sprayer_calibration_values(message: str) -> dict[str, float]:
    number = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))"
    patterns = {
        "flow_l_min_per_nozzle": rf"(?:单喷头)?(?:流量|流速)\s*[:：=]?\s*{number}\s*(?:l\s*/\s*min|升\s*/\s*分钟)",
        "speed_kmh": rf"(?:车速|速度)\s*[:：=]?\s*{number}\s*(?:km\s*/\s*h|公里\s*/\s*小时)",
        "spacing_m": rf"(?:喷头)?(?:间距|行距)\s*[:：=]?\s*{number}\s*(?:m\b|米)",
        "target_rate_l_ha": rf"(?:目标喷液量|目标喷量|目标用水量)\s*[:：=]?\s*{number}\s*(?:l\s*/\s*ha|升\s*/\s*公顷)",
    }
    values: dict[str, float] = {}
    for field, pattern in patterns.items():
        match = re.search(pattern, message, re.IGNORECASE)
        if match:
            values[field] = float(match.group(1))
    return values
