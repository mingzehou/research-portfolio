from __future__ import annotations

import json
import re
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def utcnow() -> str:
    return datetime.now(UTC).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _loads(value: str | None, fallback: Any = None) -> Any:
    return json.loads(value) if value else fallback


def _redact(value: Any) -> Any:
    sensitive = re.compile(r"(api.?key|authorization|token|secret|password)", re.I)
    if isinstance(value, dict):
        return {
            key: "[REDACTED]" if sensitive.search(str(key)) else _redact(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


class Store:
    """Small SQLite repository. Connections are short-lived and every write is transactional."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=10000")
        return db

    def initialize(self) -> None:
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, platform TEXT NOT NULL,
                    customer_id TEXT NOT NULL, title TEXT NOT NULL, summary TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL REFERENCES conversations(id),
                    role TEXT NOT NULL, content TEXT NOT NULL, metadata TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS ix_messages_conversation ON messages(conversation_id, created_at);
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL REFERENCES conversations(id),
                    trace_id TEXT NOT NULL, status TEXT NOT NULL, input TEXT NOT NULL,
                    output TEXT NOT NULL DEFAULT '{}', config_version TEXT NOT NULL,
                    started_at TEXT NOT NULL, finished_at TEXT
                );
                CREATE INDEX IF NOT EXISTS ix_runs_conversation ON runs(conversation_id, started_at DESC);
                CREATE TABLE IF NOT EXISTS run_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL REFERENCES runs(id),
                    kind TEXT NOT NULL, payload TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS ix_events_run ON run_events(run_id, id);
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, title TEXT NOT NULL,
                    content TEXT NOT NULL, kind TEXT NOT NULL, metadata TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS ix_documents_tenant ON documents(tenant_id, kind);
                CREATE TABLE IF NOT EXISTS policies (
                    id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, name TEXT NOT NULL,
                    version TEXT NOT NULL, enabled INTEGER NOT NULL DEFAULT 1,
                    content TEXT NOT NULL, updated_at TEXT NOT NULL,
                    UNIQUE(tenant_id, name, version)
                );
                CREATE TABLE IF NOT EXISTS feedback (
                    id TEXT PRIMARY KEY, run_id TEXT NOT NULL, action TEXT NOT NULL,
                    rating INTEGER, comment TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, actor TEXT NOT NULL,
                    action TEXT NOT NULL, resource_id TEXT NOT NULL,
                    payload TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, kind TEXT NOT NULL, status TEXT NOT NULL,
                    payload TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
                    available_at TEXT NOT NULL, lease_until TEXT, last_error TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS agri_cases (
                    id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, intent TEXT NOT NULL,
                    status TEXT NOT NULL, priority TEXT NOT NULL, title TEXT NOT NULL,
                    summary TEXT NOT NULL, payload TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS ix_agri_cases_tenant_created
                    ON agri_cases(tenant_id, created_at DESC);
                CREATE TABLE IF NOT EXISTS trial_observations (
                    id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, trial_id TEXT NOT NULL,
                    plot_id TEXT NOT NULL, observed_at TEXT NOT NULL, metric TEXT NOT NULL,
                    value REAL NOT NULL, unit TEXT NOT NULL, note TEXT NOT NULL DEFAULT '',
                    created_by TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS ix_trial_observations_trial
                    ON trial_observations(tenant_id, trial_id, observed_at);
                """
            )

    def create_agri_case(
        self,
        tenant_id: str,
        intent: str,
        priority: str,
        title: str,
        summary: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        ident, now = new_id("svc"), utcnow()
        with self._connect() as db:
            db.execute(
                "INSERT INTO agri_cases(id,tenant_id,intent,status,priority,title,summary,payload,created_at,updated_at) "
                "VALUES(?,?,?,'open',?,?,?,?,?,?)",
                (
                    ident,
                    tenant_id,
                    intent,
                    priority,
                    title,
                    summary[:1000],
                    _json(payload),
                    now,
                    now,
                ),
            )
            row = db.execute("SELECT * FROM agri_cases WHERE id=?", (ident,)).fetchone()
        result = dict(row)
        result["payload"] = _loads(result["payload"], {})
        return result

    def list_agri_cases(self, tenant_id: str, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM agri_cases WHERE tenant_id=? ORDER BY created_at DESC LIMIT ?",
                (tenant_id, max(1, min(limit, 500))),
            ).fetchall()
        result = [dict(row) for row in rows]
        for item in result:
            item["payload"] = _loads(item["payload"], {})
        return result

    def update_agri_case_payload(self, case_id: str, payload: dict[str, Any]) -> None:
        with self._connect() as db:
            db.execute(
                "UPDATE agri_cases SET payload=?,updated_at=? WHERE id=?",
                (_json(_redact(payload)), utcnow(), case_id),
            )

    def create_trial_observation(
        self,
        *,
        tenant_id: str,
        trial_id: str,
        plot_id: str,
        observed_at: str,
        metric: str,
        value: float,
        unit: str,
        note: str,
        created_by: str = "demo-user",
    ) -> dict[str, Any]:
        ident, now = new_id("obs"), utcnow()
        with self._connect() as db:
            db.execute(
                "INSERT INTO trial_observations(id,tenant_id,trial_id,plot_id,observed_at,metric,value,unit,note,created_by,created_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (
                    ident,
                    tenant_id,
                    trial_id,
                    plot_id,
                    observed_at,
                    metric,
                    value,
                    unit,
                    note[:2000],
                    created_by,
                    now,
                ),
            )
            row = db.execute("SELECT * FROM trial_observations WHERE id=?", (ident,)).fetchone()
        return dict(row)

    def list_trial_observations(self, tenant_id: str, trial_id: str) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM trial_observations WHERE tenant_id=? AND trial_id=? ORDER BY observed_at",
                (tenant_id, trial_id),
            ).fetchall()
        return [dict(row) for row in rows]

    @staticmethod
    def _dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
        return dict(row) if row is not None else None

    def create_conversation(
        self, tenant_id: str, platform: str, customer_id: str
    ) -> dict[str, Any]:
        now, ident = utcnow(), new_id("conv")
        with self._connect() as db:
            db.execute(
                "INSERT INTO conversations(id,tenant_id,platform,customer_id,title,created_at,updated_at) VALUES(?,?,?,?,?,?,?)",
                (ident, tenant_id, platform, customer_id, "新售后会话", now, now),
            )
        return self.get_conversation(ident) or {}

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM conversations WHERE id=?", (conversation_id,)
            ).fetchone()
            return self._dict(row)

    def list_conversations(self, tenant_id: str, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM conversations WHERE tenant_id=? ORDER BY updated_at DESC LIMIT ?",
                (tenant_id, min(max(limit, 1), 200)),
            ).fetchall()
            return [dict(row) for row in rows]

    def add_message(
        self, conversation_id: str, role: str, content: str, metadata: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        now, ident = utcnow(), new_id("msg")
        with self._connect() as db:
            db.execute(
                "INSERT INTO messages(id,conversation_id,role,content,metadata,created_at) VALUES(?,?,?,?,?,?)",
                (ident, conversation_id, role, content, _json(metadata or {}), now),
            )
            if role == "user":
                db.execute(
                    "UPDATE conversations SET title=?,updated_at=? WHERE id=? AND title='新售后会话'",
                    (content[:48], now, conversation_id),
                )
            else:
                db.execute(
                    "UPDATE conversations SET updated_at=? WHERE id=?", (now, conversation_id)
                )
        return {
            "id": ident,
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "metadata": metadata or {},
            "created_at": now,
        }

    def list_messages(self, conversation_id: str, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM messages WHERE conversation_id=? ORDER BY created_at LIMIT ?",
                (conversation_id, min(max(limit, 1), 500)),
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["metadata"] = _loads(item["metadata"], {})
            result.append(item)
        return result

    def update_summary(self, conversation_id: str, summary: str) -> None:
        with self._connect() as db:
            db.execute(
                "UPDATE conversations SET summary=?,updated_at=? WHERE id=?",
                (summary[:4000], utcnow(), conversation_id),
            )

    def start_run(
        self, conversation_id: str, user_input: str, config_version: str = "demo-1"
    ) -> dict[str, Any]:
        now, ident, trace = utcnow(), new_id("run"), uuid.uuid4().hex
        with self._connect() as db:
            db.execute(
                "INSERT INTO runs(id,conversation_id,trace_id,status,input,config_version,started_at) VALUES(?,?,?,?,?,?,?)",
                (
                    ident,
                    conversation_id,
                    trace,
                    "running",
                    _json({"message": user_input}),
                    config_version,
                    now,
                ),
            )
        return self.get_run(ident) or {}

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            if not row:
                return None
            item = dict(row)
            item["input"] = _loads(item["input"], {})
            item["output"] = _loads(item["output"], {})
            return item

    def finish_run(self, run_id: str, output: dict[str, Any], status: str = "completed") -> None:
        with self._connect() as db:
            db.execute(
                "UPDATE runs SET output=?,status=?,finished_at=? WHERE id=?",
                (_json(_redact(output)), status, utcnow(), run_id),
            )

    def list_runs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM runs ORDER BY started_at DESC LIMIT ?", (min(limit, 500),)
            ).fetchall()
        return [self.get_run(row["id"]) or {} for row in rows]

    def append_event(self, run_id: str, kind: str, payload: dict[str, Any]) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT INTO run_events(run_id,kind,payload,created_at) VALUES(?,?,?,?)",
                (run_id, kind, _json(_redact(payload)), utcnow()),
            )

    def get_events(self, run_id: str) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM run_events WHERE run_id=? ORDER BY id", (run_id,)
            ).fetchall()
        return [{**dict(row), "payload": _loads(row["payload"], {})} for row in rows]

    def upsert_document(
        self,
        tenant_id: str,
        title: str,
        content: str,
        kind: str,
        document_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ident, now = document_id or new_id("kb"), utcnow()
        with self._connect() as db:
            db.execute(
                "INSERT INTO documents(id,tenant_id,title,content,kind,metadata,updated_at) "
                "VALUES(?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
                "tenant_id=excluded.tenant_id,title=excluded.title,content=excluded.content,"
                "kind=excluded.kind,metadata=excluded.metadata,updated_at=excluded.updated_at",
                (ident, tenant_id, title, content, kind, _json(metadata or {}), now),
            )
            row = db.execute("SELECT * FROM documents WHERE id=?", (ident,)).fetchone()
        result = dict(row)
        result["metadata"] = _loads(result.get("metadata"), {})
        return result

    def list_documents(self, tenant_id: str, kind: str | None = None) -> list[dict[str, Any]]:
        query, params = "SELECT * FROM documents WHERE tenant_id=?", [tenant_id]
        if kind:
            query += " AND kind=?"
            params.append(kind)
        query += " ORDER BY updated_at DESC"
        with self._connect() as db:
            result = [dict(row) for row in db.execute(query, params).fetchall()]
        for item in result:
            item["metadata"] = _loads(item.get("metadata"), {})
        return result

    def record_feedback(
        self,
        run_id: str,
        action: str,
        comment: str = "",
        rating: int | None = None,
        actor: str = "demo-user",
    ) -> dict[str, Any]:
        ident, now = new_id("fb"), utcnow()
        with self._connect() as db:
            db.execute(
                "INSERT INTO feedback(id,run_id,action,rating,comment,created_at) VALUES(?,?,?,?,?,?)",
                (ident, run_id, action, rating, comment[:2000], now),
            )
            db.execute(
                "INSERT INTO audit_events(actor,action,resource_id,payload,created_at) VALUES(?,?,?,?,?)",
                (
                    actor,
                    f"feedback.{action}",
                    run_id,
                    _json({"comment": comment[:2000], "rating": rating}),
                    now,
                ),
            )
        return {
            "id": ident,
            "run_id": run_id,
            "action": action,
            "rating": rating,
            "comment": comment,
            "created_at": now,
        }

    def list_feedback(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as db:
            return [
                dict(row)
                for row in db.execute(
                    "SELECT * FROM feedback ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
            ]

    def list_audit_events(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM audit_events ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [{**dict(row), "payload": _loads(row["payload"], {})} for row in rows]

    def append_audit_event(
        self, actor: str, action: str, resource_id: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        now = utcnow()
        safe_payload = _redact(payload)
        with self._connect() as db:
            cursor = db.execute(
                "INSERT INTO audit_events(actor,action,resource_id,payload,created_at) VALUES(?,?,?,?,?)",
                (actor[:100], action[:120], resource_id[:120], _json(safe_payload), now),
            )
            ident = cursor.lastrowid
        return {
            "id": ident,
            "actor": actor[:100],
            "action": action[:120],
            "resource_id": resource_id[:120],
            "payload": safe_payload,
            "created_at": now,
        }

    def upsert_policy(
        self, tenant_id: str, name: str, version: str, content: dict[str, Any], enabled: bool = True
    ) -> dict[str, Any]:
        ident, now = f"{tenant_id}:{name}:{version}", utcnow()
        with self._connect() as db:
            db.execute(
                "INSERT INTO policies(id,tenant_id,name,version,enabled,content,updated_at) VALUES(?,?,?,?,?,?,?) "
                "ON CONFLICT(tenant_id,name,version) DO UPDATE SET enabled=excluded.enabled,content=excluded.content,updated_at=excluded.updated_at",
                (ident, tenant_id, name, version, int(enabled), _json(content), now),
            )
            row = db.execute("SELECT * FROM policies WHERE id=?", (ident,)).fetchone()
        item = dict(row)
        item["content"] = _loads(item["content"], {})
        return item

    def list_policies(self, tenant_id: str) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM policies WHERE tenant_id=? ORDER BY updated_at DESC", (tenant_id,)
            ).fetchall()
        return [
            {**dict(row), "content": _loads(row["content"], {}), "enabled": bool(row["enabled"])}
            for row in rows
        ]

    def metrics(self) -> dict[str, Any]:
        with self._connect() as db:
            total = db.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
            counts = {
                row[0]: row[1]
                for row in db.execute("SELECT status,COUNT(*) FROM runs GROUP BY status")
            }
            feedback = {
                row[0]: row[1]
                for row in db.execute("SELECT action,COUNT(*) FROM feedback GROUP BY action")
            }
            recent = db.execute(
                "SELECT started_at,finished_at FROM runs WHERE finished_at IS NOT NULL ORDER BY started_at DESC LIMIT 200"
            ).fetchall()
        durations = []
        for row in recent:
            try:
                durations.append(
                    (
                        datetime.fromisoformat(row["finished_at"])
                        - datetime.fromisoformat(row["started_at"])
                    ).total_seconds()
                    * 1000
                )
            except (TypeError, ValueError):
                pass
        durations.sort()

        def percentile(p: float) -> float:
            if not durations:
                return 0
            index = min(int(len(durations) * p), len(durations) - 1)
            return round(durations[index], 1)

        return {
            "run_count": total,
            "status_counts": counts,
            "feedback_counts": feedback,
            "p50_ms": percentile(0.5),
            "p95_ms": percentile(0.95),
            "recent_durations_ms": durations[-30:],
        }
