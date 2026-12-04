from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any

from xiaoman.agent.guardrails import validate_suggestion
from xiaoman.agent.memory import build_memory
from xiaoman.agent.provider import DemoProvider, ModelProvider, ToolCall
from xiaoman.domain.agriculture import (
    Intent,
    calculate_spray_rate,
    classify_intent,
    detect_risk,
    extract_identifiers,
    extract_sprayer_calibration_values,
)
from xiaoman.domain.skills import resolve_skill
from xiaoman.integrations.agriculture import DemoAgricultureBackend, idempotency_key
from xiaoman.retrieval.hybrid import KnowledgeDocument, hybrid_search
from xiaoman.storage import Store

INTENT_LABELS = {
    "safety_incident": "安全事件",
    "machine_service": "农机售后",
    "pesticide_label": "农药登记与标签核验",
    "trial_record": "研发试验记录",
    "parts_sales": "配件与库存",
    "sales_support": "销售与订单",
    "product_complaint": "质量投诉",
    "maintenance_planning": "农机保养计划",
    "warranty_intake": "农机保修受理",
    "sprayer_calibration": "喷雾机流量校准",
    "batch_traceability": "产品批次追溯",
    "sales_return": "销售退换申请",
    "general_agriculture": "农业综合咨询",
}

_URGENT_ACTION = "请停止当前作业并联系当地急救服务，保留产品包装与标签交给医护人员；应急负责人按该产品核准标签的急救措施跟进。"
_MACHINE_STOP = "设备保持停机，关闭发动机、拔下钥匙并切断动力输出；升起部件先锁定机械支撑，再由技术人员按机型说明书检查。"
_PHONE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_LABELED_ADDRESS = re.compile(r"((?:联系|收货|住址|作业点)地址\s*[:：]\s*)[^，。；;\n]{3,80}")
_TOOL_ID_BY_INTENT = {
    "machine_service": "equipment_id",
    "maintenance_planning": "equipment_id",
    "warranty_intake": "equipment_id",
    "parts_sales": "part_id",
    "pesticide_label": "registration_id",
    "trial_record": "trial_id",
    "sales_support": "sales_order_id",
    "sales_return": "sales_order_id",
    "batch_traceability": "batch_id",
}


def sanitize_agriculture_input(text: str) -> str:
    """Redact direct contact details without deleting agronomy terms such as 小区/乡镇."""
    text = _PHONE.sub("[手机号已隐藏]", text)
    text = _EMAIL.sub("[邮箱已隐藏]", text)
    return _LABELED_ADDRESS.sub(r"\1[地址已隐藏]", text)


class AgricultureAgent:
    """Agriculture-specific intake, evidence retrieval, routing and grounded drafting."""

    def __init__(
        self,
        store: Store,
        provider: ModelProvider | None = None,
        backend: Any | None = None,
        max_context_chars: int = 12000,
        semantic_embedder: Any | None = None,
    ) -> None:
        self.store = store
        self.provider = provider or DemoProvider()
        self.backend = backend or DemoAgricultureBackend()
        self.max_context_chars = max(2000, max_context_chars)
        self.semantic_embedder = semantic_embedder

    async def run(
        self,
        message: str,
        tenant_id: str = "demo-farm",
        conversation_id: str | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        safe_message = sanitize_agriculture_input(message)
        intent: Intent = classify_intent(safe_message)
        risk = detect_risk(safe_message)
        identifiers = extract_identifiers(safe_message)
        conversation = (
            self.store.get_conversation(conversation_id) if conversation_id else None
        )
        if conversation_id and (
            not conversation or conversation.get("tenant_id") != tenant_id
        ):
            raise ValueError("conversation_not_found_or_tenant_mismatch")
        if not conversation:
            conversation = self.store.create_conversation(tenant_id, "agri", "farm-operator")
        run = self.store.start_run(conversation["id"], safe_message)
        run_id = run["id"]
        self.store.add_message(conversation["id"], "user", safe_message)
        history = self.store.list_messages(conversation["id"], limit=100)
        memory = build_memory(history, max_chars=self.max_context_chars // 3)
        self.store.update_summary(conversation["id"], memory.summary)
        self.store.append_event(
            run_id,
            "agri.memory_compacted",
            {
                "message_count": len(history),
                "summary_chars": len(memory.summary),
                "context_chars": memory.total_chars,
            },
        )
        self.store.append_event(
            run_id,
            "agri.intent_classified",
            {
                "intent": intent,
                "risk_level": risk.level,
                "risk_code": risk.code,
                "identifier_types": sorted(identifiers),
            },
        )

        selected_ids, tool_trace = await self._select_tool_calls(
            intent, risk.level, safe_message, identifiers
        )
        execution_ids = selected_ids or identifiers
        tool_data, tool_failures = await self._lookup(intent, execution_ids, tenant_id)
        if tool_trace:
            self.store.append_event(run_id, "agri.tool_calls", {"calls": tool_trace})
        self.store.append_event(
            run_id,
            "agri.tools_completed",
            {
                "tool_names": sorted(tool_data),
                "failed_tools": sorted(tool_failures),
                "tenant_id": tenant_id,
                "selection_mode": "model_function_call" if selected_ids else "domain_fallback",
            },
        )

        documents = [
            KnowledgeDocument(
                item["id"],
                item["title"],
                item["content"],
                item["tenant_id"],
                item["kind"],
                item.get("metadata", {}),
            )
            for item in self.store.list_documents(tenant_id)
        ]
        hits = await asyncio.to_thread(
            hybrid_search,
            safe_message,
            documents,
            tenant_id=tenant_id,
            top_k=6,
            semantic_embedder=self.semantic_embedder,
        )
        knowledge = [
            {
                "id": hit.document.id,
                "title": hit.document.title,
                "content": hit.document.content,
                "citation": hit.citation,
                "score": hit.score,
                "embedding_mode": hit.embedding_mode,
                "source": hit.document.metadata,
            }
            for hit in hits
        ]
        self.store.append_event(
            run_id,
            "agri.retrieval_completed",
            {
                "result_count": len(knowledge),
                "document_ids": [item["id"] for item in knowledge],
                "embedding_mode": hits[0].embedding_mode if hits else "no_results",
            },
        )

        facts, missing_fields, next_steps = self._interpret(
            intent,
            risk.level,
            identifiers,
            tool_data,
            tool_failures,
            extract_sprayer_calibration_values(safe_message),
        )
        skill = resolve_skill(intent, risk.level, missing_fields)
        self.store.append_event(run_id, "agri.skill_executed", skill)
        evidence = self._evidence(knowledge, tool_data)
        case = self._maybe_create_case(
            message=safe_message,
            tenant_id=tenant_id,
            intent=intent,
            risk_level=risk.level,
            identifiers=identifiers,
            facts=facts,
            missing_fields=missing_fields,
            evidence=evidence,
            run_id=run_id,
        )
        if case:
            self.store.append_event(
                run_id,
                "agri.case_created",
                {"case_id": case["id"], "priority": case["priority"], "status": case["status"]},
            )

        reply, usage, provider_error = await self._draft(
            intent=intent,
            risk_level=risk.level,
            message=safe_message,
            facts=facts,
            next_steps=next_steps,
            evidence=evidence,
            memory=memory,
        )
        allowed_citations = [item["citation"] for item in evidence]
        guarded = validate_suggestion(reply, allowed_citations=allowed_citations)
        self.store.append_event(
            run_id,
            "agri.output_checked",
            {"blocked": guarded.blocked, "flags": list(guarded.flags)},
        )
        output = {
            "run_id": run_id,
            "trace_id": run["trace_id"],
            "conversation_id": conversation["id"],
            "memory": {
                "message_count": len(history),
                "summary": memory.summary,
                "recent_messages": memory.recent_messages,
                "context_chars": memory.total_chars,
            },
            "intent": intent,
            "intent_label": INTENT_LABELS[intent],
            "risk": risk.as_dict(),
            "skill": skill,
            "identifiers": identifiers,
            "facts": facts,
            "registration": facts.get("registration"),
            "trial_project": facts.get("trial"),
            "missing_fields": missing_fields,
            "next_steps": next_steps,
            "evidence": evidence,
            "case": case,
            "requires_human": self._requires_review(intent, risk.level, missing_fields),
            "auto_sent": False,
            "reply_draft": guarded.text,
            "usage": usage,
            "provider_error": provider_error,
            "guardrails": {"blocked": guarded.blocked, "flags": list(guarded.flags)},
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
        }
        self.store.add_message(
            conversation["id"],
            "assistant",
            guarded.text,
            {"run_id": run_id, "intent": intent, "case_id": case["id"] if case else None},
        )
        self.store.finish_run(run_id, output)
        self.store.append_event(
            run_id,
            "run.completed",
            {
                "intent": intent,
                "case_id": case["id"] if case else None,
                "elapsed_ms": output["elapsed_ms"],
            },
        )
        return output

    async def _select_tool_calls(
        self,
        intent: Intent,
        risk_level: str,
        message: str,
        identifiers: dict[str, str],
    ) -> tuple[dict[str, str], list[dict[str, Any]]]:
        """Ask the model for one allow-listed, read-only business lookup on low-risk work."""
        identifier_name = _TOOL_ID_BY_INTENT.get(intent)
        identifier = identifiers.get(identifier_name or "")
        selector = getattr(self.provider, "select_tool_calls", None)
        if (
            not selector
            or not identifier_name
            or not identifier
            or risk_level in {"high", "critical"}
        ):
            return {}, []
        tool_name = f"lookup_{identifier_name.removesuffix('_id')}"
        schema = {
            "type": "function",
            "function": {
                "name": tool_name,
                "description": "读取当前租户内与请求相关的农业业务记录。此工具只读。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        identifier_name: {
                            "type": "string",
                            "enum": [identifier],
                            "description": "仅可使用本次请求中识别出的编号。",
                        }
                    },
                    "required": [identifier_name],
                    "additionalProperties": False,
                },
            },
        }
        try:
            calls: list[ToolCall] = await selector(
                system=(
                    "你是农业服务 Agent 的只读工具选择器。只在请求确实需要查询业务档案时调用工具；"
                    "不得改写编号，不得调用未提供的工具。高风险操作由规则流程处理。"
                ),
                user=json.dumps(
                    {"intent": intent, "risk_level": risk_level, "message": message},
                    ensure_ascii=False,
                ),
                tools=[schema["function"]],
            )
        except (RuntimeError, TimeoutError):
            return {}, [{"status": "selection_failed", "fallback": "domain_route"}]

        selected: dict[str, str] = {}
        trace: list[dict[str, Any]] = []
        for call in calls[:3]:
            requested_id = call.arguments.get(identifier_name)
            valid = call.name == tool_name and requested_id == identifier
            trace.append(
                {
                    "name": call.name,
                    "arguments_validated": valid,
                    "status": "accepted" if valid else "rejected",
                }
            )
            if valid:
                selected[identifier_name] = identifier
                break
        return selected, trace

    async def _lookup(
        self, intent: Intent, identifiers: dict[str, str], tenant_id: str
    ) -> tuple[dict[str, Any], set[str]]:
        requested: list[tuple[str, str, tuple[Any, ...]]] = []
        equipment_intents = {
            "machine_service",
            "maintenance_planning",
            "warranty_intake",
            "safety_incident",
        }
        if intent in equipment_intents and identifiers.get("equipment_id"):
            ident = identifiers["equipment_id"]
            requested.extend(
                [
                    ("equipment", "get_equipment", (ident, tenant_id)),
                    ("service_history", "get_service_history", (ident, tenant_id)),
                ]
            )
        if intent == "parts_sales" and identifiers.get("part_id"):
            requested.append(("part", "get_part", (identifiers["part_id"], tenant_id)))
        if intent == "pesticide_label" and identifiers.get("registration_id"):
            requested.append(
                (
                    "registration",
                    "get_pesticide_registration",
                    (identifiers["registration_id"], tenant_id),
                )
            )
        if intent == "trial_record" and identifiers.get("trial_id"):
            requested.append(("trial", "get_trial", (identifiers["trial_id"], tenant_id)))
        if intent in {"sales_support", "sales_return"} and identifiers.get("sales_order_id"):
            requested.append(
                ("sales_order", "get_sales_order", (identifiers["sales_order_id"], tenant_id))
            )
        if intent == "batch_traceability" and identifiers.get("batch_id"):
            requested.append(("batch", "get_product_batch", (identifiers["batch_id"], tenant_id)))
        if not requested:
            return {}, set()

        async def call(
            name: str, method_name: str, args: tuple[Any, ...]
        ) -> tuple[str, Any, str | None]:
            method = getattr(self.backend, method_name, None)
            if method is None:
                return name, None, "tool_not_configured"
            try:
                value = await asyncio.to_thread(method, *args)
                return name, value, None
            except (RuntimeError, TimeoutError) as exc:
                return name, None, type(exc).__name__

        replies = await asyncio.gather(*(call(*row) for row in requested))
        data: dict[str, Any] = {}
        failures: set[str] = set()
        for name, value, error in replies:
            if error:
                failures.add(name)
            elif value is not None:
                data[name] = value
        return data, failures

    @staticmethod
    def _interpret(
        intent: Intent,
        risk: str,
        identifiers: dict[str, str],
        data: dict[str, Any],
        failures: set[str],
        calibration_values: dict[str, float] | None = None,
    ) -> tuple[dict[str, Any], list[str], list[str]]:
        facts: dict[str, Any] = {}
        missing: list[str] = []
        steps: list[str] = []

        if intent == "safety_incident" and risk == "critical":
            facts["priority_route"] = "立即转应急负责人"
            steps = [
                _URGENT_ACTION,
                "登记产品名称、标签登记证号、批次、暴露时间与现场信息；由负责人联系相关人员并持续跟进。",
            ]
        elif intent == "safety_incident":
            steps = [
                "暂停相关作业，保留现场照片、产品/设备批次和使用记录，通知植保与环境合规负责人核查影响范围。"
            ]

        if intent in {"machine_service", "maintenance_planning", "warranty_intake"}:
            equipment = data.get("equipment")
            if equipment:
                facts["equipment"] = equipment
                facts["service_history"] = data.get("service_history", [])
                facts["warranty_until"] = equipment.get("warranty_until")
            else:
                if intent == "warranty_intake":
                    missing.append("机身编号")
                elif intent == "maintenance_planning":
                    missing.extend(["机身编号", "当前工作小时"])
                else:
                    missing.extend(
                        ["机具铭牌型号", "机身编号", "累计工作小时", "报警代码或故障现象"]
                    )

            if intent == "maintenance_planning":
                plan = (equipment or {}).get("maintenance_plan") or {}
                current_hours = (equipment or {}).get("engine_hours")
                due_hours = plan.get("next_service_hours")
                if current_hours is not None and due_hours is not None:
                    remaining = max(0.0, float(due_hours) - float(current_hours))
                    facts["maintenance"] = {
                        "current_hours": float(current_hours),
                        "next_service_hours": float(due_hours),
                        "hours_until_due": remaining,
                        "status": "due" if remaining == 0 else "upcoming",
                        "service_items": plan.get("service_items", []),
                        "schedule_source": plan.get("source", "equipment_record"),
                    }
                    steps.append(
                        f"档案保养节点为 {due_hours:g} 小时，当前还差 {remaining:g} 小时；按机型手册检查："
                        + "、".join(plan.get("service_items", []))
                        + "。"
                    )
                else:
                    missing.append("该机型的厂家保养计划")
                    steps.append("补充该机型的厂家维护手册或保养周期字段，再计算下次保养节点。")
            elif intent == "warranty_intake":
                missing.extend(["购机发票与购买日期", "三包凭证", "故障现象与送修记录"])
                steps.append(
                    "已整理机具和维修档案；收齐购机凭证、三包凭证与故障记录后，交销售/服务负责人核对适用条款。"
                )
            elif risk == "high":
                steps.append(_MACHINE_STOP)
            if intent == "machine_service":
                steps.append(
                    "核对保修凭证、累计小时、作业工况与历史维修记录，由服务网点确认到场安排和所需备件。"
                )
            if failures:
                steps.append("企业设备档案服务暂不可用，工单已注明待补设备记录。")

        elif intent == "parts_sales":
            part = data.get("part")
            if part:
                facts["part"] = part
                facts["available_quantity"] = max(
                    0, int(part.get("on_hand", 0)) - int(part.get("reserved", 0))
                )
                steps = ["库存数为本地业务系统快照；确认机型匹配和仓库可发数量后安排销售/调拨。"]
            else:
                missing.extend(["机具型号", "配件编号或实物照片"])
                steps = ["补充机具型号、配件编号或旧件照片，再核对兼容机型与可发库存。"]

        elif intent == "pesticide_label":
            registration = data.get("registration")
            if registration:
                facts["registration"] = registration
                if registration.get("status") != "active" or not registration.get(
                    "label_verified_at"
                ):
                    missing.extend(["官方登记查询结果", "当前核准标签版本"])
                    steps = [
                        "到农业农村部农药登记查询或中国农药信息网按登记证号核对当前标签。",
                        "登记状态与标签未完成核验前，先不生成适用作物、剂量、安全间隔期或施用方案。",
                    ]
            else:
                missing.append("农药登记证号或标签照片")
                steps = [
                    "补充包装正面的农药登记证号或清晰标签照片。",
                    "按官方核准标签逐项核对作物、防治对象、剂量、施用次数和安全间隔期。",
                ]

        elif intent == "trial_record":
            trial = data.get("trial")
            if trial:
                facts["trial"] = trial
                facts["stored_observations"] = trial.get("observations", [])
            else:
                missing.extend(
                    ["试验项目编号", "地块/小区编号", "观察时间", "指标名称、数值和单位"]
                )
            steps = [
                "按当前方案版本记录样品批次、地块/小区、处理组、观察时间、指标和原始值；更正时保留原值与原因。"
            ]

        elif intent == "sales_support":
            order = data.get("sales_order")
            if order:
                facts["sales_order"] = order
                steps = ["核对订单行项目、数量、仓库和物流状态，再更新客户预计交付时间。"]
            else:
                missing.append("销售订单号或客户名称")
                steps = ["提供销售订单号或客户名称，以便核对报价、库存、发货和回款节点。"]

        elif intent == "sales_return":
            order = data.get("sales_order")
            if order:
                facts["sales_order"] = order
            else:
                missing.append("有效销售订单号")
            missing.extend(["销售凭证", "退换商品与数量", "申请原因和商品现状"])
            steps = [
                "已整理退换申请材料清单；关联订单、商品状态和凭证后，由销售人员审核并反馈处理进度。"
            ]

        elif intent == "batch_traceability":
            batch = data.get("batch")
            if batch:
                facts["batch"] = batch
                facts["linked_orders"] = batch.get("orders", [])
                orders = ", ".join(batch.get("orders", [])) or "暂无"
                steps = [
                    f"批次档案记录入库 {batch.get('quantity_received', '—')} 件、发出 {batch.get('quantity_shipped', '—')} 件；关联订单：{orders}。"
                ]
            else:
                missing.append("产品批次")
                steps = ["核对包装批号、产品登记证号和入库单，再查询该租户的批次档案。"]

        elif intent == "sprayer_calibration":
            values = calibration_values or {}
            required = ("flow_l_min_per_nozzle", "speed_kmh", "spacing_m")
            missing_labels = {
                "flow_l_min_per_nozzle": "单喷头实测流量（L/min）",
                "speed_kmh": "作业速度（km/h）",
                "spacing_m": "喷头间距（m）",
            }
            missing.extend(missing_labels[key] for key in required if key not in values)
            if not missing:
                try:
                    result = calculate_spray_rate(
                        values["flow_l_min_per_nozzle"],
                        values["speed_kmh"],
                        values["spacing_m"],
                        values.get("target_rate_l_ha"),
                    )
                    facts["calibration"] = result
                    steps.append(f"按实测值计算，喷液量为 {result['rate_l_ha']:g} L/ha。")
                    if result["deviation_percent"] is not None:
                        steps.append(
                            f"与给定目标相差 {result['deviation_percent']:g}%；对照作业要求和设备手册复核。"
                        )
                except ValueError:
                    missing.append("有效的正数测量值")
                    steps.append("测量值需为有限正数，请重新测量后再计算。")
            if missing:
                steps.append("提供单喷头接水实测量、作业速度和喷头间距后，可计算实测喷液量。")

        elif intent == "product_complaint":
            missing.extend(["产品型号/登记证号", "产品批次", "购买凭证", "现场照片或检测记录"])
            steps = [
                "登记批次、销售渠道、使用条件与问题发生时间，保存现场和包装证据并转质量负责人复核。"
            ]

        elif intent == "general_agriculture":
            steps = [
                "说明所在地区、作物/机具类型和当前作业阶段，系统会检索对应的手册、标签或服务记录。"
            ]

        return facts, missing, steps

    def _evidence(
        self, knowledge: list[dict[str, Any]], tool_data: dict[str, Any]
    ) -> list[dict[str, Any]]:
        evidence = [
            {
                "id": item["id"],
                "title": item["title"],
                "citation": item["citation"],
                "snippet": item["content"][:280],
                "score": item["score"],
                "embedding_mode": item.get("embedding_mode", "hashed-bow"),
                "source": item.get("source", {}),
                "source_type": "knowledge",
            }
            for item in knowledge
        ]
        for key, value in tool_data.items():
            if key == "service_history":
                continue
            record_id = str(value.get("id") or value.get("registration_id") or key)
            evidence.append(
                {
                    "id": f"data-{key}-{record_id}",
                    "title": self._fact_title(key),
                    "citation": f"[data:{key}:{record_id}]",
                    "snippet": json.dumps(value, ensure_ascii=False, separators=(",", ":"))[:280],
                    "score": 1.0,
                    "source": {
                        "source_type": "enterprise_demo_api",
                        "synthetic": value.get("synthetic", False),
                    },
                    "source_type": "data",
                }
            )
        return evidence

    @staticmethod
    def _fact_title(key: str) -> str:
        return {
            "equipment": "机具档案",
            "part": "配件库存",
            "registration": "登记记录",
            "trial": "试验项目记录",
            "sales_order": "销售订单",
            "batch": "产品批次档案",
        }.get(key, key)

    def _maybe_create_case(
        self,
        *,
        message: str,
        tenant_id: str,
        intent: Intent,
        risk_level: str,
        identifiers: dict[str, str],
        facts: dict[str, Any],
        missing_fields: list[str],
        evidence: list[dict[str, Any]],
        run_id: str,
    ) -> dict[str, Any] | None:
        explicit_report = any(
            word in message for word in ("报修", "建单", "工单", "预约维修", "上门检修")
        )
        explicit_intake = any(word in message for word in ("申请", "报三包", "提交退换"))
        should_create = (
            risk_level in {"high", "critical"}
            or intent == "product_complaint"
            or (intent == "machine_service" and explicit_report)
            or (intent in {"warranty_intake", "sales_return"} and explicit_intake)
        )
        if not should_create:
            return None
        priority = (
            "urgent" if risk_level == "critical" else "high" if risk_level == "high" else "normal"
        )
        title = f"{INTENT_LABELS[intent]} · {identifiers.get('equipment_id') or identifiers.get('sales_order_id') or identifiers.get('registration_id') or '待补编号'}"
        payload = {
            "message": message[:2000],
            "identifiers": identifiers,
            "facts": facts,
            "missing_fields": missing_fields,
            "evidence_ids": [item["id"] for item in evidence],
            "source_run_id": run_id,
            "external_sync": "pending",
        }
        case = self.store.create_agri_case(
            tenant_id,
            intent,
            priority,
            title,
            message,
            payload,
        )
        sync_method = getattr(self.backend, "create_service_case", None)
        if sync_method:
            remote_payload = {
                "id": case["id"],
                "intent": intent,
                "priority": priority,
                "title": title,
                "summary": message[:1000],
                "idempotency_key": idempotency_key(tenant_id, case["id"], intent),
            }
            try:
                remote = sync_method(remote_payload, tenant_id)
                case["payload"]["external_sync"] = "synced" if remote else "accepted_locally"
                case["payload"]["external_reference"] = remote
            except (RuntimeError, TimeoutError) as exc:
                case["payload"]["external_sync"] = "pending_retry"
                case["payload"]["external_error"] = type(exc).__name__
            self.store.update_agri_case_payload(case["id"], case["payload"])
        self.store.append_audit_event(
            "agri-agent",
            "agri.service_case.created",
            case["id"],
            {"tenant_id": tenant_id, "intent": intent, "priority": priority},
        )
        return case

    async def _draft(
        self,
        *,
        intent: Intent,
        risk_level: str,
        message: str,
        facts: dict[str, Any],
        next_steps: list[str],
        evidence: list[dict[str, Any]],
        memory: Any | None = None,
    ) -> tuple[str, dict[str, Any], str | None]:
        citations = " ".join(item["citation"] for item in evidence[:3])
        if risk_level == "critical":
            return (
                f"已按紧急事项登记并转交负责人。{_URGENT_ACTION} {citations}".strip(),
                {
                    "model": "safety-template",
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "estimated_cost_usd": 0.0,
                },
                None,
            )
        if risk_level == "high" and intent == "machine_service":
            return (
                f"已登记设备故障并转交农机技术人员。{_MACHINE_STOP} {' '.join(next_steps[:1])} {citations}".strip(),
                {
                    "model": "machine-safety-template",
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "estimated_cost_usd": 0.0,
                },
                None,
            )
        if intent == "sprayer_calibration":
            calibration = facts.get("calibration")
            draft = (
                f"按单喷头实测流量、作业速度和喷头间距计算，喷液量为 {calibration['rate_l_ha']:g} L/ha。"
                if calibration
                else "补充单喷头实测流量、作业速度和喷头间距，我来计算喷液量。"
            )
            return (
                f"{draft} {' '.join(next_steps)} {citations}".strip(),
                {
                    "model": "sprayer-calibration",
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "estimated_cost_usd": 0.0,
                },
                None,
            )
        if intent == "pesticide_label":
            registration = facts.get("registration") or {}
            label_name = registration.get("name")
            registration_id = registration.get("registration_id")
            if registration_id:
                draft = (
                    f"已查到登记档案 {registration_id}"
                    f"{f'（{label_name}）' if label_name else ''}。当前记录的标签状态为"
                    f"“{registration.get('status', '待核验')}”，标签核验时间尚未登记。"
                    "我会先核对农业农村部登记信息和包装上的有效标签；核准标签确认后，"
                    "再逐项说明适用作物、防治对象、使用方法、剂量和安全间隔期。"
                )
            else:
                draft = (
                    "请发一下农药登记证号或清晰的标签照片，我会按当前核准标签逐项核对"
                    "适用作物、防治对象、使用方法、剂量和安全间隔期。"
                )
            return (
                f"{draft} {citations}".strip(),
                {
                    "model": "label-verification-template",
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "estimated_cost_usd": 0.0,
                },
                None,
            )

        context = {
            "workflow": "agriculture",
            "intent": intent,
            "message": message[:1600],
            "facts": facts,
            "next_steps": next_steps,
            "citations": [item["citation"] for item in evidence],
            "conversation_memory": {
                "summary": memory.summary,
                "recent_messages": memory.recent_messages[-8:],
            }
            if memory
            else {},
        }
        system = (
            "你是农业装备与植保服务台的中文助手。依据 JSON 内已核验的设备、库存、试验和知识信息，"
            "写一段可直接阅读的答复并附带给坐席的下一步。保留证据引用编号。"
            "不得编造机型状态、登记标签、试验数据、保修结论或用量。农药相关问题只复述已核验的当前登记标签字段；"
            "设备检修涉及停机、断动力和人员安全时，优先沿用知识库中的步骤。"
            "对客户或田间人员的最终操作、赔付和外部承诺留给有权限人员确认。"
        )
        try:
            generation = await self.provider.generate(
                system=system,
                user=json.dumps(context, ensure_ascii=False)[: self.max_context_chars],
            )
            return (
                generation.text,
                {
                    "model": generation.model,
                    "input_tokens": generation.input_tokens,
                    "output_tokens": generation.output_tokens,
                    "latency_ms": round(generation.latency_ms, 2),
                    "estimated_cost_usd": generation.estimated_cost_usd,
                },
                None,
            )
        except Exception as exc:
            template = self._fallback_reply(intent, facts, next_steps, citations)
            return (
                template,
                {
                    "model": "agri-safe-fallback",
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "estimated_cost_usd": 0.0,
                },
                type(exc).__name__,
            )

    @staticmethod
    def _fallback_reply(
        intent: Intent, facts: dict[str, Any], steps: list[str], citations: str
    ) -> str:
        if intent == "machine_service" and facts.get("equipment"):
            machine = facts["equipment"]
            opening = f"已查到{machine.get('model', '该机具')}档案，累计工作 {machine.get('engine_hours', '—')} 小时。"
        elif intent == "parts_sales" and facts.get("available_quantity") is not None:
            opening = f"系统快照显示可用库存 {facts['available_quantity']} 件/个。"
        elif intent == "trial_record" and facts.get("trial"):
            opening = f"已打开试验项目“{facts['trial'].get('title', '')}”及其方案版本。"
        elif intent == "sales_support" and facts.get("sales_order"):
            opening = f"已查到销售订单 {facts['sales_order'].get('id', '')}。"
        else:
            opening = "已整理这条农业服务请求。"
        actions = " ".join(steps[:2])
        return f"{opening}{actions} {citations}".strip()

    @staticmethod
    def _requires_review(intent: Intent, risk_level: str, missing_fields: list[str]) -> bool:
        return (
            risk_level in {"high", "critical"}
            or intent
            in {
                "pesticide_label",
                "trial_record",
                "product_complaint",
                "warranty_intake",
                "sales_return",
            }
            or bool(missing_fields)
        )
