from __future__ import annotations

import hashlib
from typing import Any, Callable

from .runtime import ToolRegistry, ToolSpec, ToolPolicyError


Service = Callable[..., Any]


def build_medical_registry(services: dict[str, Service]) -> ToolRegistry:
    """Build a request-scoped medical tool registry from trusted server services."""
    required = {"get_case", "search_knowledge", "read_document", "inspect_image"}
    missing = required - set(services)
    if missing:
        raise ValueError(f"missing medical tool service(s): {', '.join(sorted(missing))}")
    registry = ToolRegistry()

    def case_read(_args: dict, context: dict) -> dict:
        # Case ID is server-injected from the approved plan; never accept it from model arguments.
        case_id = str(context.get("case_id", ""))
        if not case_id:
            raise ToolPolicyError("case scope is missing")
        case = services["get_case"](case_id)
        return {key: case.get(key) for key in ("id", "title", "clinical_note", "updated_at")}

    def knowledge_search(args: dict, context: dict) -> dict:
        query = args["query"].strip()
        if not query:
            raise ToolPolicyError("knowledge query cannot be empty")
        limit = min(max(int(args.get("limit", 5)), 1), 8)
        rows = services["search_knowledge"](query, limit)
        ledger = context.setdefault("evidence_ledger", {})
        results = []
        for row in rows:
            text = str(row.get("text", ""))[:5000]
            document_id = str(row.get("document_id", "unknown"))
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
            ref_id = f"kb:{document_id}:{digest}"
            item = {
                "ref_id": ref_id,
                "document_id": document_id,
                "title": row.get("title", ""),
                "source": row.get("source", ""),
                "source_url": row.get("source_url", ""),
                "source_date": row.get("source_date", ""),
                "license": row.get("license", ""),
                "score": row.get("score"),
                "retrieval_method": row.get("retrieval_method", ""),
                "text": text,
            }
            ledger[ref_id] = {key: value for key, value in item.items() if key != "text"}
            results.append(item)
        return {"query": query[:400], "results": results, "result_count": len(results)}

    def document_extract(args: dict, context: dict) -> dict:
        attachment_id = args["attachment_id"]
        selected = context.get("selected_attachments", {})
        attachment = selected.get(attachment_id) if isinstance(selected, dict) else None
        if not attachment:
            raise ToolPolicyError("document is outside the user-selected attachment scope")
        if attachment.get("kind") != "document":
            raise ToolPolicyError("document.extract only accepts text/document attachments")
        text = str(services["read_document"](attachment))[:24_000]
        return {"attachment_id": attachment_id, "name": attachment.get("name", ""), "text": text, "warning": "Extracted text may be incomplete; verify against the original file."}

    def image_inspect(args: dict, context: dict) -> dict:
        attachment_id = args["attachment_id"]
        selected = context.get("selected_attachments", {})
        attachment = selected.get(attachment_id) if isinstance(selected, dict) else None
        if not attachment:
            raise ToolPolicyError("image is outside the user-selected attachment scope")
        if attachment.get("kind") != "image":
            raise ToolPolicyError("image.inspect only accepts selected 2D images")
        draft = services["inspect_image"](attachment, args["question"])
        return {"attachment_id": attachment_id, "name": attachment.get("name", ""), "draft": str(draft)[:12_000], "warning": "Model-generated image description; clinician must inspect the original image."}

    def evidence_list(_args: dict, context: dict) -> dict:
        ledger = context.get("evidence_ledger", {})
        return {"sources": list(ledger.values()), "count": len(ledger), "entailment_verified": False}

    def memory_search(args: dict, context: dict) -> dict:
        case_id = str(context.get("case_id", ""))
        search = services.get("search_case_memory")
        if not case_id or not search:
            return {"query": args["query"][:400], "results": [], "result_count": 0}
        query = args["query"].strip()
        if not query:
            raise ToolPolicyError("memory query cannot be empty")
        rows = search(case_id, query, min(max(int(args.get("limit", 3)), 1), 5))
        ledger = context.setdefault("memory_ledger", {})
        results = []
        for row in rows:
            ref_id = f"mem:{row['id']}"
            item = {"ref_id": ref_id, "memory_id": row["id"], "source_run_id": row["source_run_id"],
                    "summary": str(row["summary"])[:5000], "citations": row.get("citations", []),
                    "reviewed_at": row.get("reviewed_at", ""), "retrieval_method": row.get("retrieval_method", "")}
            ledger[ref_id] = {key: value for key, value in item.items() if key != "summary"}
            results.append(item)
        return {"query": query[:400], "results": results, "result_count": len(results), "scope": "current-case-only"}

    registry.register(ToolSpec(
        "case.read", "Read the current case note and title within the approved case scope.",
        {"type": "object", "properties": {}, "additionalProperties": False}, case_read,
    ))
    registry.register(ToolSpec(
        "knowledge.search", "Search the local, source-attributed medical knowledge collection.",
        {"type": "object", "properties": {"query": {"type": "string", "maxLength": 400}, "limit": {"type": "integer", "minimum": 1, "maximum": 8}}, "required": ["query"], "additionalProperties": False}, knowledge_search,
    ))
    registry.register(ToolSpec(
        "document.extract", "Extract text from one user-selected document attachment.",
        {"type": "object", "properties": {"attachment_id": {"type": "string", "maxLength": 80}}, "required": ["attachment_id"], "additionalProperties": False}, document_extract,
    ))
    image_side_effect = "external_read" if bool(services.get("external_model", True)) else "read_only"
    registry.register(ToolSpec(
        "image.inspect", "Ask the configured multimodal model to describe one user-selected 2D image.",
        {"type": "object", "properties": {"attachment_id": {"type": "string", "maxLength": 80}, "question": {"type": "string", "maxLength": 1200}}, "required": ["attachment_id", "question"], "additionalProperties": False}, image_inspect, side_effect=image_side_effect,
    ))
    registry.register(ToolSpec(
        "evidence.list", "List sources actually returned by knowledge.search in this run.",
        {"type": "object", "properties": {}, "additionalProperties": False}, evidence_list,
    ))
    if services.get("search_case_memory"):
        registry.register(ToolSpec(
            "memory.search", "Search reviewed prior run memories within the current case only.",
            {"type": "object", "properties": {"query": {"type": "string", "maxLength": 400},
             "limit": {"type": "integer", "minimum": 1, "maximum": 5}},
             "required": ["query"], "additionalProperties": False}, memory_search,
        ))
    return registry
