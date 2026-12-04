"""MCP-compatible medical measurement tools.

The registry is deliberately local and uses deterministic mock adapters. It
never invokes a third-party API or CLI. Replace only the adapter functions to
connect validated tools later; schemas and MCP transport remain stable.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class MedicalTool:
    name: str
    description: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], dict[str, Any]]


def _region_metrics(arguments: dict[str, Any]) -> dict[str, Any]:
    regions = arguments["regions"]
    spacing = arguments["voxel_spacing_mm"]
    voxel_volume = spacing[0] * spacing[1] * spacing[2]
    measured = {}
    for name, region in regions.items():
        count = int(region.get("positive_voxels", 0))
        measured[name] = {
            "positive_voxels": count,
            "volume_mm3": round(count * voxel_volume, 3),
            "volume_cm3": round(count * voxel_volume / 1000, 4),
            "mean_probability": round(float(region.get("mean_probability", 0)), 6),
            "centroid_world_mm": region.get("centroid_world_mm"),
            "bounding_box_extent_mm": region.get("bounding_box_extent_mm"),
        }
    return {
        "status": "mock-computed",
        "adapter": "mock.mask_geometry.v1",
        "units": {"volume": "mm3/cm3", "distance": "mm"},
        "regions": measured,
        "notice": "Geometry derived from segmentation metadata; not a validated clinical measurement service.",
    }


def _quality_summary(arguments: dict[str, Any]) -> dict[str, Any]:
    regions = arguments["regions"]
    missing = [name for name in ("WT", "TC", "ET") if name not in regions]
    empty = [name for name, region in regions.items() if int(region.get("positive_voxels", 0)) == 0]
    return {
        "status": "mock-checked",
        "adapter": "mock.mask_metadata.v1",
        "checks": {"required_regions_present": not missing, "non_empty_regions": not empty},
        "missing_regions": missing,
        "empty_regions": empty,
        "notice": "Structural checks only; no segmentation accuracy or clinical quality is assessed.",
    }


def _catalog_only_mock(tool_id: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Return a safe placeholder: catalog entries never execute their listed CLI/API."""
    def handler(arguments: dict[str, Any]) -> dict[str, Any]:
        return {
            "status": "mock-not-executed",
            "catalog_id": tool_id,
            "input_summary": {
                "artifact_count": len(arguments.get("input_artifacts", [])),
                "parameter_names": sorted(arguments.get("parameters", {}).keys()),
            },
            "external_services_called": False,
            "notice": "Catalog placeholder only. No medical CLI, model, or external API was executed.",
        }
    return handler


def _register_catalog_tools(registry: "MedicalToolRegistry") -> None:
    catalog_path = Path(__file__).resolve().parents[2] / "docs" / "medical_tool_catalog.json"
    try:
        entries = json.loads(catalog_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    for item in entries:
        slug = re.sub(r"[^a-z0-9]+", "_", item["name"].casefold()).strip("_")
        tool_id = f"catalog.{slug}"
        input_schema = {
            "type": "object", "properties": {
                "input_artifacts": {"type": "array", "items": {"type": "string"}},
                "parameters": {"type": "object", "additionalProperties": True},
            }, "additionalProperties": False,
        }
        output_schema = {
            "type": "object", "properties": {
                "status": {"type": "string"}, "catalog_id": {"type": "string"},
                "input_summary": {"type": "object", "properties": {
                    "artifact_count": {"type": "integer", "minimum": 0},
                    "parameter_names": {"type": "array", "items": {"type": "string"}},
                }, "required": ["artifact_count", "parameter_names"]},
                "external_services_called": {"type": "boolean"},
                "notice": {"type": "string"},
            }, "required": ["status", "catalog_id", "input_summary", "external_services_called", "notice"],
        }
        description = (f"Catalog-only mock for {item['name']} ({item['category']} / {item['subcategory']}). "
                       f"Catalog I/O: {item['input_output']} Resources: {item['resources']} "
                       f"Source: {item['source_url']} Quality/limits: {item['quality_and_limits']} "
                       "Never runs the listed CLI/API; replace with an explicitly reviewed adapter later.")
        registry.register(MedicalTool(tool_id, description, input_schema, output_schema, _catalog_only_mock(tool_id)))


class MedicalToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, MedicalTool] = {}

    def register(self, tool: MedicalTool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate MCP tool: {tool.name}")
        self._tools[tool.name] = tool

    def list_tools(self) -> list[dict[str, Any]]:
        return [{"name": tool.name, "description": tool.description,
                 "inputSchema": tool.input_schema, "outputSchema": tool.output_schema}
                for tool in self._tools.values()]

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        tool = self._tools.get(name)
        if not tool:
            raise KeyError(f"unknown MCP tool: {name}")
        _validate_schema(arguments, tool.input_schema)
        result = tool.handler(arguments)
        _validate_schema(result, tool.output_schema, "result")
        return result


def _validate_schema(value: Any, schema: dict[str, Any], path: str = "arguments") -> None:
    expected = schema.get("type")
    valid = {"object": lambda x: isinstance(x, dict), "array": lambda x: isinstance(x, list),
             "number": lambda x: isinstance(x, (int, float)) and not isinstance(x, bool),
             "integer": lambda x: isinstance(x, int) and not isinstance(x, bool),
             "string": lambda x: isinstance(x, str), "boolean": lambda x: isinstance(x, bool),
             "null": lambda x: x is None}
    accepted_types = expected if isinstance(expected, list) else [expected]
    accepted_types = [kind for kind in accepted_types if kind in valid]
    if accepted_types and not any(valid[kind](value) for kind in accepted_types):
        raise ValueError(f"{path} must be {expected}")
    if "object" in accepted_types:
        required = schema.get("required", [])
        missing = [key for key in required if key not in value]
        if missing:
            raise ValueError(f"{path} missing required fields: {', '.join(missing)}")
        if schema.get("additionalProperties") is False:
            extra = set(value) - set(schema.get("properties", {}))
            if extra:
                raise ValueError(f"{path} contains unsupported fields: {', '.join(sorted(extra))}")
        for key, child in schema.get("properties", {}).items():
            if key in value:
                _validate_schema(value[key], child, f"{path}.{key}")
        additional = schema.get("additionalProperties", True)
        if isinstance(additional, dict):
            for key in set(value) - set(schema.get("properties", {})):
                _validate_schema(value[key], additional, f"{path}.{key}")
        if len(value) < schema.get("minProperties", 0) or len(value) > schema.get("maxProperties", 10**9):
            raise ValueError(f"{path} has an invalid number of properties")
    if "array" in accepted_types:
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", 10**9):
            raise ValueError(f"{path} has an invalid number of items")
        for index, item in enumerate(value):
            _validate_schema(item, schema.get("items", {}), f"{path}[{index}]")
    if "number" in accepted_types or "integer" in accepted_types:
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{path} must be finite")
        if "minimum" in schema and value < schema["minimum"]:
            raise ValueError(f"{path} is below its minimum")
        if "maximum" in schema and value > schema["maximum"]:
            raise ValueError(f"{path} exceeds its maximum")


def build_medical_registry() -> MedicalToolRegistry:
    registry = MedicalToolRegistry()
    region_map = {"type": "object", "minProperties": 1, "additionalProperties": {
        "type": "object", "properties": {
            "positive_voxels": {"type": "integer", "minimum": 0},
            "mean_probability": {"type": "number", "minimum": 0, "maximum": 1},
            "centroid_world_mm": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
            "bounding_box_extent_mm": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
        }, "required": ["positive_voxels"], "additionalProperties": True,
    }}
    registry.register(MedicalTool(
        "segmentation.measure_regions",
        "Calculate region volume and expose geometry from a standardized HDAL segmentation result (mock adapter).",
        {"type": "object", "properties": {"regions": region_map,
          "voxel_spacing_mm": {"type": "array", "items": {"type": "number", "minimum": 0.000001}, "minItems": 3, "maxItems": 3}},
         "required": ["regions", "voxel_spacing_mm"], "additionalProperties": False},
        {
            "type": "object",
            "properties": {
                "status": {"type": "string"},
                "adapter": {"type": "string"},
                "units": {"type": "object", "properties": {
                    "volume": {"type": "string"}, "distance": {"type": "string"}},
                    "required": ["volume", "distance"]},
                "regions": {"type": "object", "additionalProperties": {
                    "type": "object", "properties": {
                        "positive_voxels": {"type": "integer", "minimum": 0},
                        "volume_mm3": {"type": "number", "minimum": 0},
                        "volume_cm3": {"type": "number", "minimum": 0},
                        "mean_probability": {"type": "number", "minimum": 0, "maximum": 1},
                        "centroid_world_mm": {"type": ["array", "null"], "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                        "bounding_box_extent_mm": {"type": "array", "items": {"type": "number", "minimum": 0}, "minItems": 3, "maxItems": 3}},
                    "required": ["positive_voxels", "volume_mm3", "volume_cm3", "mean_probability"]}},
                "notice": {"type": "string"}},
            "required": ["status", "adapter", "units", "regions", "notice"]
        }, _region_metrics))
    registry.register(MedicalTool(
        "segmentation.check_metadata",
        "Check standardized segmentation region metadata for structural completeness (mock adapter).",
        {"type": "object", "properties": {"regions": region_map}, "required": ["regions"], "additionalProperties": False},
        {"type": "object", "properties": {"status": {"type": "string"}, "adapter": {"type": "string"},
          "checks": {"type": "object", "properties": {"required_regions_present": {"type": "boolean"},
            "non_empty_regions": {"type": "boolean"}}, "required": ["required_regions_present", "non_empty_regions"]},
          "missing_regions": {"type": "array", "items": {"type": "string"}},
          "empty_regions": {"type": "array", "items": {"type": "string"}}, "notice": {"type": "string"}},
         "required": ["status", "adapter", "checks", "missing_regions", "empty_regions", "notice"]}, _quality_summary))
    _register_catalog_tools(registry)
    return registry


class MockMCPClient:
    """In-process MCP client for the mock provider; same registry as stdio server."""
    def __init__(self, registry: MedicalToolRegistry | None = None) -> None:
        self.registry = registry or build_medical_registry()

    def list_tools(self) -> list[dict[str, Any]]:
        return self.registry.list_tools()

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return self.registry.call(name, arguments)


def serve_stdio() -> None:
    """MCP 2026-07-28 stdio transport with a legacy initialize fallback."""
    registry = build_medical_registry()
    legacy_version: str | None = None
    modern_version = "2026-07-28"
    implementation = {"name": "hdal-mind-medical-mock", "version": "0.1.0"}
    for line in __import__("sys").stdin:
        request = None
        try:
            request = json.loads(line)
            method = request.get("method")
            request_id = request.get("id")
            params = request.get("params", {})
            if not isinstance(request, dict) or request.get("jsonrpc") != "2.0" or not isinstance(method, str):
                raise ValueError("invalid JSON-RPC 2.0 request")
            if request_id is None and method.startswith("notifications/"):
                continue
            request_meta = params.get("_meta", {}) if isinstance(params, dict) else {}
            requested_version = request_meta.get("io.modelcontextprotocol/protocolVersion") if isinstance(request_meta, dict) else None
            is_modern = method == "server/discover" or requested_version is not None
            if is_modern:
                client_capabilities = request_meta.get("io.modelcontextprotocol/clientCapabilities")
                if requested_version != modern_version:
                    _write_rpc({"jsonrpc": "2.0", "id": request_id, "error": {
                        "code": -32022, "message": "Unsupported protocol version",
                        "data": {"supported": [modern_version, "2025-11-25"], "requested": requested_version}}})
                    continue
                if not isinstance(client_capabilities, dict):
                    raise ValueError("modern MCP requests require clientCapabilities in params._meta")
            if method == "initialize":
                offered = params.get("protocolVersion", "2025-11-25")
                legacy_version = offered if offered in {"2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"} else "2025-11-25"
                result = {"protocolVersion": legacy_version,
                          "capabilities": {"tools": {"listChanged": False}},
                          "serverInfo": implementation}
            elif method == "server/discover":
                result = {"resultType": "complete", "supportedVersions": [modern_version, "2025-11-25"],
                          "capabilities": {"tools": {}},
                          "_meta": {"io.modelcontextprotocol/serverInfo": implementation},
                          "instructions": "Local Mock medical measurement tools only; no external medical API or CLI is called.",
                          "ttlMs": 0, "cacheScope": "private"}
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                tool_rows = registry.list_tools()
                if not is_modern and legacy_version in {"2024-11-05", "2025-03-26"}:
                    tool_rows = [{key: value for key, value in tool.items() if key != "outputSchema"}
                                 for tool in tool_rows]
                result = {"tools": tool_rows}
            elif method == "tools/call":
                try:
                    value = registry.call(params.get("name", ""), params.get("arguments", {}))
                    result = {"content": [{"type": "text", "text": json.dumps(value, ensure_ascii=False)}],
                              "structuredContent": value, "isError": False}
                except Exception as exc:
                    result = {"content": [{"type": "text", "text": str(exc)}], "isError": True}
            else:
                if request_id is None:
                    continue
                _write_rpc({"jsonrpc": "2.0", "id": request_id, "error": {"code": -32601, "message": "Method not found"}})
                continue
            if request_id is not None:
                if is_modern:
                    result["resultType"] = "complete"
                    result["_meta"] = {"io.modelcontextprotocol/serverInfo": implementation}
                    if method == "tools/list":
                        result.update({"ttlMs": 0, "cacheScope": "private"})
                elif method == "tools/call" and legacy_version and legacy_version < "2025-06-18":
                    result.pop("structuredContent", None)
                _write_rpc({"jsonrpc": "2.0", "id": request_id, "result": result})
        except Exception as exc:
            if isinstance(request, dict) and request.get("id") is not None:
                _write_rpc({"jsonrpc": "2.0", "id": request["id"], "error": {"code": -32602, "message": str(exc)}})


def _write_rpc(message: dict[str, Any]) -> None:
    import sys
    sys.stdout.write(json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    serve_stdio()
