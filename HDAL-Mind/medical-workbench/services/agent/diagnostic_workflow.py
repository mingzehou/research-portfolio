"""Segmentation -> MCP measurements -> GraphRAG -> reviewable draft."""
from __future__ import annotations

from typing import Any, Callable

from .graphrag import GraphRAG
from .mcp_medical import MockMCPClient


def build_assistive_report(
    segmentation: dict[str, Any],
    retrieve: Callable[[str, int], list[dict[str, Any]]],
    mcp: MockMCPClient | None = None,
) -> dict[str, Any]:
    """Compose traceable research assistance from a standardized mask result."""
    client = mcp or MockMCPClient()
    geometry = segmentation.get("geometry", {})
    tool_inputs = {"regions": segmentation.get("regions", {}),
                   "voxel_spacing_mm": geometry.get("voxel_spacing_mm", [1.0, 1.0, 1.0])}
    measurements = client.call_tool("segmentation.measure_regions", tool_inputs)
    quality = client.call_tool("segmentation.check_metadata", {"regions": segmentation.get("regions", {})})
    reasoning = GraphRAG(retrieve).reason({"segmentation": segmentation, "measurements": measurements})

    region_names = {"WT": "全肿瘤区域（WT）", "TC": "肿瘤核心（TC）", "ET": "强化肿瘤区域（ET）"}
    metric_lines = []
    for code, item in measurements["regions"].items():
        metric_lines.append(
            f"- {region_names.get(code, code)}：{item['volume_cm3']:.4f} cm³ "
            f"（{item['volume_mm3']:.3f} mm³；{item['positive_voxels']} voxels）；"
            f"平均概率 {item['mean_probability']:.4f}。"
        )
    if not metric_lines:
        metric_lines.append("- 没有可汇总的区域统计。")

    source_lines = []
    for index, item in enumerate(reasoning["evidence"], 1):
        title = item.get("title") or item.get("document_id", "本地图谱资料")
        source = item.get("source", "HDAL-Mind 本地知识图谱")
        url = item.get("source_url", "")
        source_lines.append(f"[{index}] {title}｜{source}" + (f"｜{url}" if url else ""))
    if not source_lines:
        source_lines.append("未检索到带来源的知识片段；本次不能给出知识依据。")

    nonempty = [region_names.get(name, name) for name, item in measurements["regions"].items()
                if int(item["positive_voxels"]) > 0]
    opinion = (f"HDAL 分割在当前影像中标记了 { '、'.join(nonempty) if nonempty else '未见非空区域' }。"
               "这仅表示模型输出的候选区域，不构成肿瘤存在、类型、分级或进展判断。"
               "请结合原始 MRI 序列、临床病史、神经系统检查及必要的病理资料复核。")
    differential = [
        "若原始影像确认存在颅内占位，原发性中枢神经系统肿瘤与转移性病变等鉴别方向需结合既往肿瘤史、病灶分布及完整影像综合评估；单凭既往肿瘤史或本分割结果均不足以定性。",
        "肿瘤类型与分级不能由 WT/TC/ET 掩膜或体积推断；必要时依据临床流程进一步评估组织学/病理证据。",
    ]
    report = "\n".join([
        "HDAL-Mind 研究性辅助诊断草稿（待医生复核）",
        "",
        "一、量化结果（Mock MCP 几何工具）",
        *metric_lines,
        "",
        "二、初步辅助意见",
        opinion,
        "",
        "三、鉴别诊断提示",
        *[f"- {item}" for item in differential],
        "",
        "四、知识图谱与资料溯源",
        *[f"- {line}" for line in source_lines],
        "",
        "推理路径：" + " → ".join(f"第{step['hop']}跳 {step['from']} —{step['relation']}→ {step['to']}" for step in reasoning["reasoning_trace"][:8]),
        "",
        "边界：体积按标注体素数 × NIfTI 体素间距换算，Mock 工具只验证字段并计算几何量；不调用任何外部医学 API/CLI。GraphRAG 当前使用小型本地图谱与来源检索，不给出诊断概率。全部内容均须由专业人员对照原始影像和正式指南/资料核验。",
    ])
    return {
        "schema_version": "hdal-mind.assistive-report.v1",
        "status": "draft_for_clinician_review",
        "workflow": ["HDAL segmentation", "MCP mock medical measurements", "GraphRAG retrieval and 3-hop expansion", "reviewable report"],
        "mcp": {"server": "hdal-mind-medical-mock", "transport": "in-process; stdio MCP server also available",
                "external_services_called": False, "tools": ["segmentation.measure_regions", "segmentation.check_metadata"],
                "measurements": measurements, "quality_check": quality},
        "graphrag": reasoning,
        "sections": {"quantitative_summary": measurements, "preliminary_assistive_opinion": opinion,
                     "differential_diagnosis_prompts": differential,
                     "knowledge_sources": reasoning["evidence"], "reasoning_trace": reasoning["reasoning_trace"]},
        "report_text": report,
    }
