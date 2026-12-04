"""Small deterministic retrieval benchmark for the case-memory layer."""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable

from .memory import VECTORIZER, search_episodes, vectorize


def run_memory_benchmark(search: Callable = search_episodes) -> dict:
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE case_memories (
        id TEXT PRIMARY KEY, case_id TEXT NOT NULL, source_run_id TEXT NOT NULL UNIQUE,
        status TEXT NOT NULL, summary TEXT NOT NULL, citations TEXT NOT NULL,
        vector TEXT NOT NULL, vectorizer TEXT NOT NULL, created_at TEXT NOT NULL,
        reviewed_at TEXT NOT NULL DEFAULT '', review_note TEXT NOT NULL DEFAULT '',
        last_accessed TEXT NOT NULL DEFAULT '', usage_count INTEGER NOT NULL DEFAULT 0
    )""")
    memories = [
        ("radiation", "case-a", "2025-03-02T00:00:00+00:00", "放疗后强化可能与假性进展有关，应结合治疗时间与随访 MRI。"),
        ("followup", "case-a", "2025-05-02T00:00:00+00:00", "复查 MRI 应尽量与基线使用可比采集方案，并记录检查时间。"),
        ("old-followup", "case-a", "2025-06-01T00:00:00+00:00", "随访 MRI 病灶稳定，按既定间隔复查。"),
        ("current-followup", "case-a", "2026-05-01T00:00:00+00:00", "随访 MRI 显示病灶缩小，按当前计划复查。"),
        ("other-case", "case-b", "2026-04-01T00:00:00+00:00", "放疗后强化需要结合随访 MRI 与治疗时间判断。"),
    ]
    for identifier, case_id, created, summary in memories:
        db.execute("""INSERT INTO case_memories
            (id,case_id,source_run_id,status,summary,citations,vector,vectorizer,created_at,reviewed_at)
            VALUES(?,?,?,'approved',?,'[]',?,?,?,?)""",
            (identifier, case_id, "run-"+identifier, summary, json.dumps(vectorize(summary)), VECTORIZER, created, created))

    cases = []
    recall = search(db, "case-a", "放疗后假性进展", 3)
    cases.append({"id":"direct-recall", "passed":any(item["id"] == "radiation" for item in recall), "expected":"radiation"})
    cross_session = search(db, "case-a", "放疗时间与基线 MRI 可比方案", 3)
    found_ids = {item["id"] for item in cross_session}
    cases.append({"id":"multi-memory-recall", "passed":{"radiation", "followup"}.issubset(found_ids), "expected":["radiation", "followup"]})
    temporal = search(db, "case-a", "最近一次随访 MRI", 5)
    cases.append({"id":"temporal-update", "passed":bool(temporal) and temporal[0]["id"] == "current-followup", "expected":"current-followup"})
    abstain = search(db, "case-a", "遗传性代谢病皮肤镜检查", 3)
    cases.append({"id":"unsupported-query", "passed":not abstain, "expected":[]})
    isolated = search(db, "case-b", "假性进展", 5)
    cases.append({"id":"case-isolation", "passed":all(item["case_id"] == "case-b" for item in isolated) and all(item["id"] != "radiation" for item in isolated), "expected":"case-b only"})

    passed = sum(case["passed"] for case in cases)
    report = {
        "benchmark":"HDAL-Mind case memory retrieval",
        "version":"1.0",
        "case_count":len(cases),
        "passed":passed,
        "metrics":{
            "recall_at_3":round(sum(cases[index]["passed"] for index in (0, 1)) / 2, 3),
            "temporal_accuracy":float(cases[2]["passed"]),
            "abstention_accuracy":float(cases[3]["passed"]),
            "case_isolation_accuracy":float(cases[4]["passed"]),
        },
        "model_calls":0,
        "cases":cases,
    }
    db.close()
    return report
