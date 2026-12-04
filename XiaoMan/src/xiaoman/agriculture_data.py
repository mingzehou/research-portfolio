"""Curated public reference material and explicitly synthetic agricultural demo records."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

TENANT_ID = "demo-farm"
RETRIEVED_ON = datetime.now(UTC).date().isoformat()

EQUIPMENT: dict[str, dict[str, Any]] = {
    "MAQ-001": {
        "id": "MAQ-001",
        "synthetic": True,
        "model": "垄虎机械 LH-1204 拖拉机（演示机型）",
        "category": "拖拉机",
        "serial_number": "DEMO-LH12-0001",
        "engine_hours": 628,
        "warranty_until": "2027-03-15",
        "dealer": "江汉农机服务站（演示网点）",
        "last_service_at": "2026-05-28",
        "maintenance_plan": {
            "source": "synthetic_oem_demo_schedule",
            "next_service_hours": 650,
            "service_items": ["更换机油滤芯", "检查冷却系统"],
        },
        "reported_fault": "作业时水温报警、发动机温度偏高",
        "diagnostic_code": None,
        "status": "待技术人员检查",
    },
    "MAQ-002": {
        "id": "MAQ-002",
        "synthetic": True,
        "model": "田巡 3WZ-600 植保机（演示机型）",
        "category": "植保机械",
        "serial_number": "DEMO-TX60-0002",
        "engine_hours": 183,
        "warranty_until": "2027-08-02",
        "dealer": "江汉农机服务站（演示网点）",
        "last_service_at": "2026-04-16",
        "maintenance_plan": {
            "source": "synthetic_oem_demo_schedule",
            "next_service_hours": 200,
            "service_items": ["检查泵体密封", "测量各喷头流量"],
        },
        "reported_fault": "喷头压力不稳，分段喷量存在差异",
        "diagnostic_code": None,
        "status": "可预约检修",
    },
}

SERVICE_HISTORY: dict[str, list[dict[str, Any]]] = {
    "MAQ-001": [
        {
            "case_id": "SVC-DEMO-260528",
            "date": "2026-05-28",
            "work": "按演示保养计划完成机油、滤芯和冷却系统巡检",
            "parts": ["演示机油滤芯 PRT-FLT-001"],
            "source": "synthetic_demo_record",
        }
    ],
    "MAQ-002": [
        {
            "case_id": "SVC-DEMO-260416",
            "date": "2026-04-16",
            "work": "清洗吸液滤网并检查喷头磨损",
            "parts": ["演示喷头 PRT-NOZ-002"],
            "source": "synthetic_demo_record",
        }
    ],
}

PARTS: dict[str, dict[str, Any]] = {
    "PRT-FLT-001": {
        "id": "PRT-FLT-001",
        "name": "LH-1204 演示机油滤芯",
        "compatible_models": ["LH-1204"],
        "on_hand": 18,
        "reserved": 3,
        "warehouse": "江汉服务站演示仓",
        "unit": "件",
        "synthetic": True,
    },
    "PRT-NOZ-002": {
        "id": "PRT-NOZ-002",
        "name": "TX-600 演示扇形喷头",
        "compatible_models": ["TX-600"],
        "on_hand": 42,
        "reserved": 8,
        "warehouse": "江汉服务站演示仓",
        "unit": "个",
        "synthetic": True,
    },
}

PESTICIDE_RECORDS: dict[str, dict[str, Any]] = {
    "DEMO-REG-PL-001": {
        "registration_id": "DEMO-REG-PL-001",
        "name": "田试样品 A（合成演示记录）",
        "holder": "垄上研发样例企业（虚构）",
        "status": "demo_record",
        "synthetic": True,
        "allowed_uses": [],
        "approved_label_url": "https://www.chinapesticide.org.cn/",
        "label_verified_at": None,
        "warning": "此条目用于演示登记核验流程，不代表已登记农药；系统不提供作物、剂量或施用建议。",
    }
}

TRIALS: dict[str, dict[str, Any]] = {
    "TRIAL-RICE-26-01": {
        "id": "TRIAL-RICE-26-01",
        "title": "水稻田间药效观察（合成演示试验）",
        "crop": "水稻（演示字段）",
        "site": "湖北·试验田 DEMO-01",
        "stage": "观察中",
        "protocol_version": "SOP-DEMO-1.2",
        "sample_lot": "LOT-DEMO-2026-04",
        "treatments": ["空白对照（样例）", "处理组 A（样例）", "处理组 B（样例）"],
        "synthetic": True,
        "observations": [
            {
                "plot_id": "PLOT-A2",
                "observed_at": "2026-06-11T09:30:00+08:00",
                "metric": "leaf_injury_pct",
                "value": 3.0,
                "unit": "%",
                "note": "第七天观察（合成数据）",
            }
        ],
    }
}

SALES_ORDERS: dict[str, dict[str, Any]] = {
    "SO-DEMO-260618-014": {
        "id": "SO-DEMO-260618-014",
        "customer": "汉川示范合作社（虚构）",
        "items": [{"sku": "PRT-NOZ-002", "name": "TX-600 演示扇形喷头", "quantity": 12}],
        "status": "待确认发货",
        "created_at": "2026-06-18T09:15:00+08:00",
        "synthetic": True,
    }
}

BATCHES: dict[str, dict[str, Any]] = {
    "L2026-071": {
        "id": "L2026-071",
        "synthetic": True,
        "product_name": "田试样品 A（合成演示产品）",
        "registration_id": "DEMO-REG-PL-001",
        "manufactured_at": "2026-06-28",
        "quantity_received": 120,
        "quantity_shipped": 24,
        "warehouse": "江汉农资演示仓",
        "orders": ["SO-DEMO-260701-003"],
        "last_updated_at": "2026-07-03T14:20:00+08:00",
    }
}

SALES_ORDERS["SO-DEMO-260701-003"] = {
    "id": "SO-DEMO-260701-003",
    "customer": "汉川示范合作社（虚构）",
    "items": [
        {
            "sku": "DEMO-REG-PL-001",
            "name": "田试样品 A（合成演示产品）",
            "batch_id": "L2026-071",
            "quantity": 24,
        }
    ],
    "status": "演示订单已发货",
    "created_at": "2026-07-01T10:25:00+08:00",
    "synthetic": True,
}


def public_reference_documents() -> list[dict[str, Any]]:
    records = [
        {
            "id": "kb-agri-pesticide-label-fields",
            "title": "农药标签：核验字段与登记范围",
            "content": "核验农药名称、剂型、有效成分及含量、登记证号、毒性标识、适用作物与防治对象、施用方法和剂量、安全间隔期、最多使用次数、注意事项与急救措施。逐项以农业农村部核准标签为准；未取得对应标签时先查询登记信息，暂不生成剂量、扩大作物范围或施用处方。",
            "kind": "regulatory",
            "metadata": {
                "source_org": "农业农村部",
                "source_title": "农药管理条例",
                "source_url": "https://fgs.moa.gov.cn/flfg/202312/t20231205_6442161.htm",
                "source_published_at": "2023-12-05",
                "retrieved_at": RETRIEVED_ON,
                "topics": ["标签", "登记", "安全间隔期", "用量核验"],
                "source_type": "official_regulation",
            },
        },
        {
            "id": "kb-agri-pesticide-registration",
            "title": "农药登记信息与核准标签查询",
            "content": "通过农业农村部农药登记信息发布和中国农药信息网查询登记证核发、延续、变更、撤销、注销情况以及经核准标签。保存查询时间、登记证号、标签版本和来源链接；产品名称相同不能替代登记证号核对。",
            "kind": "regulatory",
            "metadata": {
                "source_org": "农业农村部农药管理司",
                "source_title": "农药登记信息（2024年第3期）",
                "source_url": "https://zzys.moa.gov.cn/gzjl/202401/t20240130_6446755.htm",
                "source_published_at": "2024-01-30",
                "retrieved_at": RETRIEVED_ON,
                "topics": ["登记查询", "核准标签", "变更"],
                "source_type": "official_database_guidance",
            },
        },
        {
            "id": "kb-agri-pesticide-sales",
            "title": "农药销售咨询记录要点",
            "content": "销售咨询先了解作物、生育期、病虫草害描述和发生情况，再检索对应登记标签，说明标签中的适用范围、用法用量、技术要求、安全间隔期和注意事项。标签未覆盖的作物、防治对象或使用方法交由植保技术人员核验。",
            "kind": "sales_sop",
            "metadata": {
                "source_org": "农业农村部",
                "source_title": "农药管理条例",
                "source_url": "https://fgs.moa.gov.cn/flfg/202312/t20231205_6442161.htm",
                "source_published_at": "2023-12-05",
                "retrieved_at": RETRIEVED_ON,
                "topics": ["农药销售", "使用指导", "标签核对"],
                "source_type": "official_regulation_summary",
            },
        },
        {
            "id": "kb-agri-exposure-response",
            "title": "农药疑似暴露：安全升级流程",
            "content": "出现误服、吸入、眼部或皮肤接触并伴随不适时，立即停止作业并联系当地急救服务；保留产品包装和标签，提供给医护人员。由应急负责人按该产品核准标签的急救措施继续处置并登记产品、批次、暴露时间、地点和人员情况。",
            "kind": "safety",
            "metadata": {
                "source_org": "农业农村部",
                "source_title": "农药管理条例（标签和使用安全要求）",
                "source_url": "https://fgs.moa.gov.cn/flfg/202312/t20231205_6442161.htm",
                "source_published_at": "2023-12-05",
                "retrieved_at": RETRIEVED_ON,
                "topics": ["疑似暴露", "急救措施", "安全升级"],
                "source_type": "official_regulation_summary",
            },
        },
        {
            "id": "kb-agri-machinery-precheck",
            "title": "农机报修：停机与隔离确认",
            "content": "进行清理、检查或维修前，按机具说明书停机、关闭发动机并拔下钥匙；切断动力输出。升起割台或其他作业部件时使用机械安全锁/支撑。液压管路、旋转部件、电气系统和机器底部维修转由具备相应技能的维修人员实施。",
            "kind": "machine_safety",
            "metadata": {
                "source_org": "农业农村部农业机械化总站",
                "source_title": "2022年‘三夏’‘双抢’农业生产农机检修技术指引",
                "source_url": "https://njhs.moa.gov.cn/qcjxhtjxd/202205/t20220513_6399114.htm",
                "source_published_at": "2022-05-13",
                "retrieved_at": RETRIEVED_ON,
                "topics": ["农机报修", "停机", "动力隔离", "维修安全"],
                "source_type": "official_technical_guidance_summary",
            },
        },
        {
            "id": "kb-agri-machinery-diagnosis",
            "title": "农机故障受理：症状与工况采集",
            "content": "报修时记录机具类别、品牌型号、铭牌/机身编号、累计小时、故障发生时间、作业工况、报警灯或代码、异常声响/气味/温度、近期维修和现场照片。先核对说明书及生产者服务资料，再由技术人员确定诊断步骤和配件。",
            "kind": "machine_sop",
            "metadata": {
                "source_org": "农业农村部农业机械化总站",
                "source_title": "2022年春耕生产农机检修技术指引",
                "source_url": "https://njhs.moa.gov.cn/qcjxhtjxd/202202/t20220222_6389190.htm",
                "source_published_at": "2022-02-22",
                "retrieved_at": RETRIEVED_ON,
                "topics": ["故障诊断", "报修", "拖拉机", "植保机械"],
                "source_type": "official_technical_guidance_summary",
            },
        },
        {
            "id": "kb-agri-machinery-warranty",
            "title": "农机质量投诉与三包核查",
            "content": "受理质量或维修争议时整理购机发票、三包凭证、机具型号与编号、故障时间、作业季节、维修工单、配件和往来记录。由售后主管对照产品适用的三包规定、生产者凭证和服务范围核定责任及响应时限，并记录协商过程。",
            "kind": "warranty_policy",
            "metadata": {
                "source_org": "国家市场监督管理总局等",
                "source_title": "农业机械产品修理、更换、退货责任规定",
                "source_url": "https://www.samr.gov.cn/zw/zfxxgk/fdzdgknr/zlfzs/art/2023/art_14714c0249544598955107236439af8d.html",
                "source_published_at": "2020-07-23",
                "source_effective_at": "2010-06-01",
                "retrieved_at": RETRIEVED_ON,
                "topics": ["三包", "质量投诉", "农忙响应"],
                "source_type": "official_regulation_summary",
            },
        },
        {
            "id": "kb-agri-trial-records",
            "title": "农药登记试验：数据完整性记录",
            "content": "登记试验应按批准的试验方案和标准操作规程开展。记录试验负责人、样品/批次、试验地点、材料与条件、设备状态、原始观察值、偏差和处理、数据修改及版本、审核人和归档位置。质量保证人员按项目计划核查过程记录与报告一致性。",
            "kind": "research_sop",
            "metadata": {
                "source_org": "农业农村部农药管理司",
                "source_title": "农药登记试验质量管理规范",
                "source_url": "https://zzys.moa.gov.cn/gsgg/202202/t20220216_6388835.htm",
                "source_published_at": "2022-02-16",
                "retrieved_at": RETRIEVED_ON,
                "topics": ["田间试验", "SOP", "原始数据", "质量保证"],
                "source_type": "official_technical_regulation_summary",
            },
        },
        {
            "id": "kb-agri-trial-sample",
            "title": "田间试验观察记录字段",
            "content": "每条观察值关联项目编号、方案版本、样品批次、地块/小区、处理组、观察时间、指标名称、数值和单位、观察人员及现场附件。更正记录保留原值、修订值、原因、操作者与时间；本项目的演示观察数据均为合成数据。",
            "kind": "research_sop",
            "metadata": {
                "source_org": "农业农村部农药管理司",
                "source_title": "农药登记试验质量管理规范（记录与档案要求）",
                "source_url": "https://zzys.moa.gov.cn/gsgg/202202/t20220216_6388835.htm",
                "source_published_at": "2022-02-16",
                "retrieved_at": RETRIEVED_ON,
                "topics": ["试验观察", "样品追溯", "数据修订"],
                "source_type": "official_technical_regulation_summary",
            },
        },
        {
            "id": "kb-agri-sprayer-calibration",
            "title": "喷雾机校准：按实测流量计算喷液量",
            "content": "喷杆喷雾可用单喷头实测流量 q（L/min）、作业速度 v（km/h）和喷头间距 d（m）估算喷液量：600q/(v×d) L/ha。测量前检查喷头型号、磨损、压力和管路；接水测流量时记录设备、压力和测量时间。计算结果用于核对设备输出，产品施用量与作业要求仍按当前核准标签、机型手册和现场条件分别确认。",
            "kind": "field_calibration",
            "metadata": {
                "source_org": "Colorado State University Extension；North Carolina State Extension",
                "source_title": "Pesticide Sprayer Calibration Fundamentals；Calibrating a Backpack Sprayer",
                "source_url": "https://extension.colostate.edu/resource/sprayer-calibration-fundamentals/",
                "related_source_url": "https://content.ces.ncsu.edu/calibrating-a-backpack-sprayer",
                "retrieved_at": RETRIEVED_ON,
                "topics": ["植保机械", "喷头流量", "喷液量", "校准"],
                "source_type": "university_extension_guidance_summary",
            },
        },
    ]
    return records
