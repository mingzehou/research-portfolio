"""Helpers for producing the BioClaw Skill Result 1.1 contract."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def log_entry(stage: str, title: str, detail: str, level: str = "info") -> dict[str, str]:
    return {"time": datetime.now(timezone.utc).isoformat(), "level": level, "stage": stage, "title": title, "detail": detail}


def artifact(path: Path, kind: str, label: str, media_type: str) -> dict[str, Any]:
    return {"kind": kind, "path": path.name, "bytes": path.stat().st_size, "label": label, "mediaType": media_type}


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def finish_result(*, output_dir: Path, skill_id: str, version: str, title: str, input_summary: dict[str, Any],
                  parameters: dict[str, Any], warnings: list[str], artifacts: list[dict[str, Any]],
                  views: list[dict[str, Any]], summary: str, facts: list[dict[str, str]], logs: list[dict[str, str]],
                  started_at: str, duration_ms: int, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    log_path = output_dir / "run.log.json"
    write_json(log_path, {"schemaVersion": "1.0", "entries": logs})
    artifacts.append(artifact(log_path, "log", "结构化运行日志", "application/json"))
    result = {
        "schemaVersion": "1.1", "status": "succeeded", "skill": {"id": skill_id, "version": version},
        "input": input_summary, "parameters": parameters, "warnings": warnings, "artifacts": artifacts,
        "presentation": {"title": title, "views": views + [{"id": "log", "label": "日志", "kind": "log", "artifact": log_path.name, "entries": logs}]},
        "interpretation": {"summary": summary, "facts": facts},
        "execution": {"startedAt": started_at, "finishedAt": datetime.now(timezone.utc).isoformat(), "durationMs": duration_ms,
                      "runtime": "python", "runtimeVersion": sys.version.split()[0]},
    }
    if extra:
        result.update(extra)
    result_path = output_dir / "result.json"
    write_json(result_path, result)
    return result
