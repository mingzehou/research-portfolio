from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_ORDER_ID = re.compile(r"\b(?:TM|DY|JD)\d{12}\b", re.I)
_PHONE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_TOPICS = {
    "未收到货": ("未收到", "没收到", "没有收到", "丢件"),
    "商品破损": ("破损", "损坏", "破了"),
    "退货退款": ("退款", "退货"),
    "物流查询": ("物流", "签收", "派送"),
    "风险升级": ("12315", "投诉", "律师", "过敏", "受伤"),
    "农机维修": ("维修", "报修", "故障", "报警", "保养"),
    "植保核验": ("农药", "登记证", "标签", "剂量"),
    "田间试验": ("试验", "小区", "观察记录"),
    "批次追溯": ("批次", "追溯", "销售去向"),
}
_EQUIPMENT_ID = re.compile(r"\b[A-Z]{2,8}-\d{2,8}\b", re.I)
_TRIAL_ID = re.compile(r"\bTRIAL-[A-Z0-9-]+\b", re.I)


@dataclass(slots=True, frozen=True)
class WorkingMemory:
    summary: str
    recent_messages: list[dict[str, str]]
    total_chars: int


def build_memory(
    messages: list[dict[str, Any]], *, max_chars: int = 4000, recent_turns: int = 8
) -> WorkingMemory:
    """Extract only explicit order/topic facts, then retain the newest turns within a hard budget."""
    limit = max(0, max_chars)
    order_ids: list[str] = []
    topics: list[str] = []
    equipment_ids: list[str] = []
    trial_ids: list[str] = []
    for message in messages:
        content = str(message.get("content", ""))
        order_ids.extend(_ORDER_ID.findall(content.upper()))
        equipment_ids.extend(_EQUIPMENT_ID.findall(content.upper()))
        trial_ids.extend(_TRIAL_ID.findall(content.upper()))
        for label, words in _TOPICS.items():
            if any(word in content for word in words) and label not in topics:
                topics.append(label)
    ids = list(dict.fromkeys(order_ids))
    parts = []
    if ids:
        parts.append("关联订单：" + "、".join(ids[:5]))
    if equipment_ids:
        parts.append("关联机具：" + "、".join(dict.fromkeys(equipment_ids[:5])))
    if trial_ids:
        parts.append("关联试验：" + "、".join(dict.fromkeys(trial_ids[:5])))
    if topics:
        parts.append("已提及问题：" + "、".join(topics[:5]))
    summary = "；".join(parts)
    if len(summary) > limit:
        summary = summary[:limit]

    budget = max(0, limit - len(summary))
    kept: list[dict[str, str]] = []
    for message in reversed(messages[-max(recent_turns, 0) :] if recent_turns else []):
        role = str(message.get("role", "user"))
        content = _PHONE.sub("[手机号已隐藏]", str(message.get("content", "")))
        if not content or budget <= 0:
            continue
        # Recent turns have priority; trim long content from the left while keeping the latest request.
        content = content[-budget:]
        kept.append({"role": role, "content": content})
        budget -= len(content)
    kept.reverse()
    total = len(summary) + sum(len(item["content"]) for item in kept)
    return WorkingMemory(summary, kept, min(total, limit))
