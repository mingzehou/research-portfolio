from __future__ import annotations

import re
from dataclasses import dataclass

_PHONE = re.compile(r"(?<!\d)(1[3-9]\d)\d{4}(\d{4})(?!\d)")
_UNSAFE = re.compile(
    r"(保证.{0,8}(退款|赔偿|赔付)|马上给您(退款|赔偿|赔付)|给您赔付|承诺.{0,8}(退款|赔偿|赔付)|"
    r"百分之百|全网最|绝对没问题|一定给您退)",
    re.IGNORECASE,
)
_CITATION = re.compile(r"\[(?:kb|order|data):([A-Za-z0-9_.:-]+)\]")


@dataclass(slots=True, frozen=True)
class GuardrailResult:
    text: str
    blocked: bool
    flags: tuple[str, ...]


def validate_suggestion(text: str, *, allowed_citations: list[str]) -> GuardrailResult:
    cleaned = (text or "").strip()
    flags: list[str] = []
    if not cleaned:
        return GuardrailResult(
            "查证信息不足，建议先核实订单和平台规则后再回复。", True, ("empty_output",)
        )

    if _UNSAFE.search(cleaned):
        flags.append("unauthorized_promise")
    permitted = set(allowed_citations)

    def keep_citation(match: re.Match[str]) -> str:
        marker = match.group(0)
        if marker in permitted:
            return marker
        flags.append("unsupported_citation")
        return ""

    cleaned = _CITATION.sub(keep_citation, cleaned)
    if flags and "unauthorized_promise" in flags:
        return GuardrailResult(
            "我先为您核实订单和相关凭证，确认处理方案后再回复您。具体处理以店铺规则和人工核实结果为准。",
            True,
            tuple(dict.fromkeys(flags)),
        )
    cleaned = _PHONE.sub(r"\1****\2", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    if not cleaned:
        cleaned = "查证信息不足，建议先核实订单和平台规则后再回复。"
        flags.append("empty_after_filter")
    return GuardrailResult(
        cleaned, bool(flags and flags[-1] == "empty_after_filter"), tuple(dict.fromkeys(flags))
    )
