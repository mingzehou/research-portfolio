from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class AgricultureSkill:
    name: str
    version: str
    title: str
    description: str
    required_fields: tuple[str, ...]
    checklist: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["required_fields"] = list(self.required_fields)
        value["checklist"] = list(self.checklist)
        return value


SKILLS: dict[str, AgricultureSkill] = {
    "machine_service": AgricultureSkill(
        "equipment_diagnosis",
        "1.0.0",
        "农机故障受理",
        "采集机具、工况和故障特征，关联维修档案并分配技术队列。",
        ("设备型号", "机身编号", "累计小时", "故障表现", "发生时间"),
        ("设备身份与保修记录", "安全风险与现场隔离", "近期维修与兼容备件", "服务工单及回访节点"),
    ),
    "pesticide_label": AgricultureSkill(
        "pesticide_label_verification",
        "1.0.0",
        "农药登记标签核验",
        "按登记证号核对当前有效标签和适用范围。",
        ("登记证号", "当前核准标签", "作物", "防治对象"),
        ("登记状态", "标签版本与查询时间", "适用作物和防治对象", "剂量、安全间隔期与限制条款"),
    ),
    "safety_incident": AgricultureSkill(
        "pesticide_safety_triage",
        "1.0.0",
        "植保安全事件分流",
        "识别人员暴露、设备伤害和环境事件，优先通知应急与合规队列。",
        ("人员/环境影响", "发生时间", "地点", "产品或机具编号", "批次"),
        ("先处理紧急联络", "保留包装、标签和现场证据", "记录批次与暴露经过", "生成优先级工单"),
    ),
    "trial_record": AgricultureSkill(
        "trial_observation_capture",
        "1.0.0",
        "研发试验记录",
        "按方案版本记录可追溯的原始观察值。",
        ("项目编号", "方案版本", "地块/小区", "观察时间", "指标值和单位"),
        ("核对项目和方案", "关联样品批次与处理组", "保存原始值及现场备注", "将更正写入审计"),
    ),
    "parts_sales": AgricultureSkill(
        "parts_compatibility",
        "1.0.0",
        "农机配件适配",
        "按机型和配件编号核对兼容性、可用量与仓库。",
        ("机具型号", "配件编号"),
        ("适配机型", "现有量与预留量", "仓库位置", "调拨或发货确认"),
    ),
    "sales_support": AgricultureSkill(
        "sales_order_check",
        "1.0.0",
        "农资订单跟进",
        "读取订单行项目和交付状态，整理客户跟进节点。",
        ("销售订单号",),
        ("产品与数量", "仓库状态", "物流节点", "预计交付时间"),
    ),
    "maintenance_planning": AgricultureSkill(
        "equipment_maintenance_planning",
        "1.0.0",
        "农机保养计划",
        "依据机具档案中的厂家保养节点和当前工时整理下次维护安排。",
        ("机身编号", "当前工作小时", "厂家保养计划"),
        ("读取型号与当前工时", "匹配档案中的保养节点", "计算剩余工时", "列出厂家手册要求的项目"),
    ),
    "warranty_intake": AgricultureSkill(
        "warranty_case_intake",
        "1.0.0",
        "农机保修材料受理",
        "整理机具身份、购机凭证、三包凭证和维修记录，建立待核工单。",
        ("机身编号", "购机发票", "三包凭证", "故障与维修记录"),
        ("核对机具身份", "收集购机日期与凭证", "关联既往维修", "转交销售/服务负责人核验条款"),
    ),
    "sprayer_calibration": AgricultureSkill(
        "sprayer_calibration",
        "1.0.0",
        "喷雾机流量校准",
        "用单喷头实测流量、作业速度与喷头间距计算喷液量。",
        ("单喷头流量 L/min", "作业速度 km/h", "喷头间距 m"),
        ("检查测量单位", "计算 L/ha", "与用户提供的目标值比较", "保存测量值与设备条件"),
    ),
    "batch_traceability": AgricultureSkill(
        "batch_traceability",
        "1.0.0",
        "产品批次追溯",
        "按批号查询产品档案、销售去向和关联的服务记录。",
        ("产品批号",),
        ("查询租户批次记录", "核对产品与入库信息", "列出关联订单和流向", "标明数据更新时间"),
    ),
    "sales_return": AgricultureSkill(
        "sales_return_intake",
        "1.0.0",
        "销售退换申请受理",
        "关联订单、商品和凭证，整理退换诉求交由销售人员处理。",
        ("销售订单号", "退换商品", "申请原因", "销售凭证"),
        ("核对订单行项目", "收集申请原因和凭证", "保留商品状态信息", "创建待审核售后工单"),
    ),
    "product_complaint": AgricultureSkill(
        "quality_complaint_intake",
        "1.0.0",
        "质量投诉受理",
        "把批次、凭证、现场现象和时间整理给质量负责人。",
        ("产品编号", "生产批次", "购买凭证", "问题时间", "现场证据"),
        ("保存包装与现场照片", "关联销售渠道和订单", "记录产品批次", "转交质量负责人"),
    ),
    "general_agriculture": AgricultureSkill(
        "agriculture_general_intake",
        "1.0.0",
        "农业服务需求分流",
        "补齐地区、作物或机具、作业阶段等上下文并检索对应资料。",
        ("地区", "作物/机具", "作业阶段", "目标问题"),
        ("识别服务主题", "检索匹配资料", "确认未覆盖字段", "路由到适当业务队列"),
    ),
}


def resolve_skill(intent: str, risk_level: str, missing_fields: list[str]) -> dict[str, Any]:
    skill = SKILLS.get(intent, SKILLS["general_agriculture"])
    return {
        **skill.as_dict(),
        "risk_level": risk_level,
        "missing_fields": list(missing_fields),
        "execution": "completed_with_human_review"
        if risk_level in {"high", "critical"} or intent in {"warranty_intake", "sales_return"}
        else "completed",
    }


def list_skills() -> list[dict[str, Any]]:
    return [skill.as_dict() for skill in SKILLS.values()]
