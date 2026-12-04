from __future__ import annotations

import uuid
from datetime import datetime, timezone


TOOL_CATALOG = {
    "case.read": {"label": "读取本病例经授权的文本上下文", "side_effect": "read-only", "requires_external_service": False},
    "knowledge.search": {"label": "检索本地知识库并记录来源", "side_effect": "read-only", "requires_external_service": False},
    "memory.search": {"label": "检索本病例已复核的历史运行记忆", "side_effect": "read-only", "requires_external_service": False},
    "document.extract": {"label": "提取本轮选中文档文本", "side_effect": "read-only", "requires_external_service": False},
    "image.inspect": {"label": "调用已配置多模态模型观察本轮已选图片", "side_effect": "external-request", "requires_external_service": True},
    "evidence.list": {"label": "核对本轮实际检索到的证据来源", "side_effect": "read-only", "requires_external_service": False},
    "llm.draft": {"label": "运行有轮数/工具数上限的 Agent 模型闭环", "side_effect": "external-request", "requires_external_service": True},
    "hdal.segment": {"label": "调用本地 HDAL 3D 分割权重", "side_effect": "local-compute", "requires_external_service": False},
}


def build_plan(skill: dict, attachments: list[dict], question: str) -> dict:
    kinds = {item["kind"] for item in attachments}
    skill_id = skill["id"]
    if skill_id == "mri-observation" and "image" not in kinds:
        raise ValueError("MRI 影像观察 Skill 至少需要一张已选择的 2D 图片")
    if skill_id == "mri-segmentation" and "nifti" not in kinds:
        raise ValueError("HDAL 分割 Skill 需要已选择的 NIfTI 体数据")
    if skill_id == "mri-segmentation":
        tools = ["hdal.segment"]
        tool_allowlist = ["hdal.segment"]
        executor = "hdal"
    else:
        tool_allowlist = ["case.read", "memory.search", "knowledge.search", "evidence.list"]
        if "document" in kinds:
            tool_allowlist.append("document.extract")
        if "image" in kinds:
            tool_allowlist.append("image.inspect")
        tools = [*tool_allowlist, "llm.draft"]
        executor = "agent-loop"
    return {
        "id": "plan-" + uuid.uuid4().hex[:12],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "case_id": "",
        "skill_id": skill_id,
        "skill_name": skill.get("name", skill_id),
        "question": question[:6000],
        "attachment_ids": [item["id"] for item in attachments],
        "attachments": [{"id": item["id"], "name": item["name"], "kind": item["kind"]} for item in attachments],
        "tools": tools,
        "tool_allowlist": tool_allowlist,
        "steps": [TOOL_CATALOG[key]["label"] for key in tools],
        "external_request": any(TOOL_CATALOG[key]["requires_external_service"] for key in tools),
        "requires_human_approval": True,
        "executor": executor,
        "status": "pending-human-approval",
    }
