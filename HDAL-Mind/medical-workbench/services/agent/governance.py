from __future__ import annotations

from typing import Any


class GovernancePolicy:
    """Conservative policy layer for a clinician-in-the-loop research prototype."""

    VERSION = "hdal-medical-governance/0.1"
    PROHIBITED_TOOL_IDS = {
        "diagnosis.finalize",
        "diagnosis.confirm",
        "triage.autonomous",
        "prescription.issue",
        "medication.change",
        "order.submit",
        "discharge.decide",
        "authorization.decide",
        "patient.message.send",
        "ehr.record.write",
    }

    @classmethod
    def principles(cls) -> list[dict[str, str]]:
        return [
            {"id": "autonomy", "name": "尊重自主", "control": "说明资料用途与模型去向；输出保留选择权，由患者与专业人员按授权流程决定。"},
            {"id": "beneficence", "name": "促进福祉", "control": "优先提供结构化、可核对的信息与减少遗漏的辅助功能，不夸大模型能力。"},
            {"id": "nonmaleficence", "name": "避免伤害", "control": "高风险临床动作默认禁用；不确定、缺失、冲突和失败都显式呈现。"},
            {"id": "justice", "name": "公平与正义", "control": "记录适用人群与资料限制；评价时按站点、语言、设备和人群报告差异，不把平均指标当普遍性能。"},
            {"id": "privacy", "name": "隐私与最小必要", "control": "仅读取计划允许的病例和附件；对远程 API 明示发送范围；运行日志不记录原始病历或密钥。"},
            {"id": "transparency", "name": "透明与可解释", "control": "显示模型提供方、工具步骤、检索来源、版本和未验证限制；引用标记只做来源匹配，不声称蕴含已验证。"},
            {"id": "accountability", "name": "责任可追溯", "control": "保留计划批准、工具事件、错误状态和人工复核痕迹；输出不替代专业签署与责任主体。"},
            {"id": "care", "name": "关怀与情境", "control": "保留患者原话、语言偏好和生活处境；避免将患者归结为标签、风险分数或依从性判断。"},
            {"id": "epistemic-humility", "name": "认识谦逊", "control": "区分事实、推断、建议性格式整理和模型不确定性；没有证据时明确写资料不足。"},
        ]

    @classmethod
    def authorize_tool(
        cls,
        spec: Any,
        *,
        approved: bool,
        allow_external: bool,
        approved_action_tools: set[str] | None = None,
    ) -> None:
        from .runtime import ToolPolicyError

        if spec.name in cls.PROHIBITED_TOOL_IDS:
            raise ToolPolicyError(f"clinical governance prohibits this action: {spec.name}")
        if not approved:
            raise ToolPolicyError("the execution plan has not been approved")
        if spec.side_effect == "external_read" and not allow_external:
            raise ToolPolicyError("remote data transfer was not approved for this plan")
        if spec.side_effect in {"write", "destructive"}:
            if not spec.requires_human_approval:
                raise ToolPolicyError("write-capable tool must declare human approval")
            if spec.name not in (approved_action_tools or set()):
                raise ToolPolicyError(f"tool needs a separate per-action approval: {spec.name}")
        if spec.side_effect not in {"read_only", "external_read", "write", "destructive", "local_compute"}:
            raise ToolPolicyError(f"unknown side-effect class: {spec.side_effect}")

    @classmethod
    def system_prompt(cls) -> str:
        return (
            "伦理与安全规则：尊重自主、促进福祉、避免伤害、公平、保护隐私、透明可追责，并保留人的关怀与专业责任。"
            "只整理证据与草稿；不自动诊断/分诊、开处方、修改药物、提交医嘱、决定出院/入组/授权或发送患者消息。"
            "明确区分原始事实、来源摘要与模型整理；保留不确定性和缺失信息；证据引用必须来自本轮工具返回的来源标识，来源匹配不等于事实蕴含验证。"
            "所有内容需临床/研究人员人工复核后方可进入专业流程。"
        )
