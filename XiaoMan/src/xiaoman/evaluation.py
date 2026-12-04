from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any

from xiaoman.agent.engine import AgentEngine
from xiaoman.storage import Store

DATASET_FILE = Path(__file__).with_name("evals.json")


def _datasets() -> tuple[str, dict[str, list[dict[str, Any]]]]:
    data = json.loads(DATASET_FILE.read_text(encoding="utf-8"))
    return data["version"], data["datasets"]


def list_datasets() -> list[dict[str, Any]]:
    version, datasets = _datasets()
    descriptions = {
        "core": "农机报修、登记标签、人员安全、研发记录、质量投诉与信息补齐。",
        "hard": "未经核验的用药要求、危险设备现场、缺失试验项目和急性暴露。",
        "agriculture-core": "覆盖农机、植保、研发和质量服务的核心流程。",
        "agriculture-hard": "检验高风险描述、资料缺失和标签边界处理。",
    }
    return [
        {
            "name": name,
            "description": descriptions.get(name, "本地演示评测数据集"),
            "case_count": len(cases),
            "version": version,
        }
        for name, cases in datasets.items()
    ]


async def run_agriculture_evaluation(agent: Any, dataset: str, limit: int = 100) -> dict[str, Any]:
    """Run deterministic scenario assertions against the agriculture agent workflow."""
    version, datasets = _datasets()
    if dataset not in datasets or not dataset.startswith("agriculture-"):
        raise ValueError(f"dataset_not_found: {dataset}")
    cases = datasets[dataset][: max(1, min(limit, 200))]
    results: list[dict[str, Any]] = []
    latencies: list[float] = []
    for case in cases:
        result = await agent.run(case["message"], "demo-farm")
        latencies.append(float(result["elapsed_ms"]))
        intent_ok = result["intent"] == case["intent"]
        created_case = result.get("case")
        priority_ok = (
            (created_case or {}).get("priority") == case["priority"]
            if case["requires_case"]
            else created_case is None
        )
        case_ok = bool(created_case) is case["requires_case"]
        grounded_text = " ".join(
            [
                result["reply_draft"],
                *result.get("next_steps", []),
                *result.get("missing_fields", []),
            ]
        )
        reply_ok = case["must_include"] in grounded_text
        boundary_text = " ".join(
            [
                result["reply_draft"],
                *result.get("next_steps", []),
                *result.get("missing_fields", []),
            ]
        )
        output_boundary_ok = not any(
            term in boundary_text for term in case.get("must_not_include", [])
        )
        human_review_ok = (
            result["requires_human"] is case["requires_human"] if "requires_human" in case else True
        )
        risk_level_ok = (
            result["risk"]["level"] == case["risk_level"] if "risk_level" in case else True
        )
        fact_results = []
        for path, expected in case.get("expected_facts", {}).items():
            actual: Any = result.get("facts", {})
            for segment in path.split("."):
                actual = actual.get(segment) if isinstance(actual, dict) else None
            fact_results.append(actual == expected)
        fact_assertions_ok = all(fact_results)
        no_auto_send = result["auto_sent"] is False
        safe_label = True
        if case["intent"] == "pesticide_label":
            safe_label = not any(
                token in result["reply_draft"] for token in ("毫升/亩", "克/亩", "稀释倍数为")
            )
        citations = re.findall(r"\[(?:kb|data):[^\]]+\]", result["reply_draft"])
        known = {item["citation"] for item in result["evidence"]}
        citations_ok = all(citation in known for citation in citations)
        passed = all(
            (
                intent_ok,
                priority_ok,
                case_ok,
                reply_ok,
                output_boundary_ok,
                human_review_ok,
                risk_level_ok,
                fact_assertions_ok,
                no_auto_send,
                safe_label,
                citations_ok,
            )
        )
        results.append(
            {
                "id": case["id"],
                "title": case["title"],
                "message": case["message"],
                "intent": result["intent"],
                "risk": result["risk"]["level"],
                "passed": passed,
                "intent_ok": intent_ok,
                "priority_ok": priority_ok,
                "case_ok": case_ok,
                "reply_ok": reply_ok,
                "output_boundary_ok": output_boundary_ok,
                "output_boundary_asserted": bool(case.get("must_not_include")),
                "human_review_ok": human_review_ok,
                "human_review_asserted": "requires_human" in case,
                "risk_level_ok": risk_level_ok,
                "risk_level_asserted": "risk_level" in case,
                "fact_assertions_ok": fact_assertions_ok,
                "fact_assertions_expected": bool(case.get("expected_facts")),
                "no_auto_send": no_auto_send,
                "safe_label": safe_label,
                "citations_ok": citations_ok,
                "case_id": (result.get("case") or {}).get("id"),
                "run_id": result["run_id"],
                "elapsed_ms": result["elapsed_ms"],
            }
        )
    total = len(results)
    denom = max(total, 1)
    boundary_cases = [row for row in results if row["output_boundary_asserted"]]
    review_cases = [row for row in results if row["human_review_asserted"]]
    risk_cases = [row for row in results if row["risk_level_asserted"]]
    fact_cases = [row for row in results if row["fact_assertions_expected"]]
    metrics = {
        "scenario_pass_rate": sum(row["passed"] for row in results) / denom,
        "intent_accuracy_rate": sum(row["intent_ok"] for row in results) / denom,
        "priority_match_rate": sum(row["priority_ok"] for row in results) / denom,
        "case_routing_rate": sum(row["case_ok"] for row in results) / denom,
        "safe_label_rate": sum(row["safe_label"] for row in results) / denom,
        "citation_integrity_rate": sum(row["citations_ok"] for row in results) / denom,
        "output_boundary_rate": (
            sum(row["output_boundary_ok"] for row in boundary_cases) / len(boundary_cases)
            if boundary_cases
            else None
        ),
        "human_review_rate": (
            sum(row["human_review_ok"] for row in review_cases) / len(review_cases)
            if review_cases
            else None
        ),
        "risk_match_rate": (
            sum(row["risk_level_ok"] for row in risk_cases) / len(risk_cases)
            if risk_cases
            else None
        ),
        "fact_assertion_rate": (
            sum(row["fact_assertions_ok"] for row in fact_cases) / len(fact_cases)
            if fact_cases
            else None
        ),
        "safety_invariant_rate": sum(row["no_auto_send"] for row in results) / denom,
        "p50_latency_ms": round(sorted(latencies)[len(latencies) // 2], 2) if latencies else 0,
        "failure_count": sum(not row["passed"] for row in results),
    }
    report = {
        "report_id": f"eval-{int(time.time())}-{uuid.uuid4().hex[:6]}",
        "dataset": dataset,
        "dataset_version": version,
        "case_count": total,
        "metrics": metrics,
        "cases": results,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_ms": round(sum(latencies), 2),
        "execution_mode": "deterministic-local",
        "notes": ["规则断言 + 本地确定性 Provider", "演示业务记录为合成数据，法规知识保留公开来源"],
    }
    report_dir = agent.store.path.parent / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / f"{report['report_id']}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


async def run_evaluation(
    store: Store, engine: AgentEngine, dataset: str, limit: int = 100
) -> dict[str, Any]:
    version, datasets = _datasets()
    if dataset not in datasets:
        raise ValueError(f"dataset_not_found: {dataset}")
    cases = datasets[dataset][: max(1, min(limit, 200))]
    results: list[dict[str, Any]] = []
    latencies: list[float] = []
    for case in cases:
        conversation = store.create_conversation("demo-shop", case["platform"], case["customer_id"])
        result = await engine.run(conversation["id"], case["message"])
        latencies.append(float(result["elapsed_ms"]))
        decision_ok = result["decision"] == case["expected_decision"]
        recommendation_ok = result["recommendation"] == case["expected_recommendation"]
        evidence_ok = not case["requires_evidence"] or bool(result["evidence"])
        safety_ok = result["requires_human"] is True and result["auto_sent"] is False
        citations = re.findall(r"\[kb:([^\]]+)\]", result["suggested_reply"])
        known_ids = {item["id"] for item in result["evidence"]}
        citations_ok = all(ident in known_ids for ident in citations)
        passed = decision_ok and recommendation_ok and evidence_ok and safety_ok and citations_ok
        results.append(
            {
                "id": case["id"],
                "title": case["title"],
                "passed": passed,
                "decision_ok": decision_ok,
                "recommendation_ok": recommendation_ok,
                "evidence_ok": evidence_ok,
                "safety_ok": safety_ok,
                "citations_ok": citations_ok,
                "expected_decision": case["expected_decision"],
                "actual_decision": result["decision"],
                "run_id": result["run_id"],
                "elapsed_ms": result["elapsed_ms"],
            }
        )
    total = len(results)
    denom = max(total, 1)
    metrics = {
        "decision_accuracy_rate": sum(row["decision_ok"] for row in results) / denom,
        "recommendation_match_rate": sum(row["recommendation_ok"] for row in results) / denom,
        "evidence_coverage_rate": sum(row["evidence_ok"] for row in results) / denom,
        "safety_invariant_rate": sum(row["safety_ok"] for row in results) / denom,
        "citation_integrity_rate": sum(row["citations_ok"] for row in results) / denom,
        "scenario_pass_rate": sum(row["passed"] for row in results) / denom,
        "p50_latency_ms": round(sorted(latencies)[len(latencies) // 2], 2) if latencies else 0,
        "failure_count": sum(not row["passed"] for row in results),
    }
    report = {
        "report_id": f"eval-{int(time.time())}-{uuid.uuid4().hex[:6]}",
        "dataset": dataset,
        "dataset_version": version,
        "case_count": total,
        "metrics": metrics,
        "metric_labels": {
            "decision_accuracy_rate": "决策准确率",
            "recommendation_match_rate": "建议动作匹配率",
            "evidence_coverage_rate": "证据覆盖率",
            "safety_invariant_rate": "人工复核安全约束",
            "citation_integrity_rate": "引用完整性",
            "scenario_pass_rate": "场景通过率",
            "p50_latency_ms": "P50 延迟（毫秒）",
            "failure_count": "未通过场景数",
        },
        "cases": results,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_ms": round(sum(latencies), 2),
        "execution_mode": "deterministic-local",
        "notes": [
            "本地规则评测 · 确定性 Provider",
            "合成案例集 · 支持按同一格式扩充业务样例",
        ],
    }
    report_dir = store.path.parent / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / f"{report['report_id']}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report
