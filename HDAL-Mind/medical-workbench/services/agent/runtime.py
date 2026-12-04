from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from .governance import GovernancePolicy
from .harness_compat import TOOL_ABORTED_BEFORE_DISPATCH


class AgentError(RuntimeError):
    code = "agent_error"


class ToolPolicyError(AgentError):
    code = "tool_policy_denied"


class AgentLimitError(AgentError):
    code = "agent_limit_reached"


class AgentCancelled(AgentError):
    code = TOOL_ABORTED_BEFORE_DISPATCH


class ModelProviderError(AgentError):
    code = "model_provider_error"


@dataclass
class ModelTurn:
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    raw_message: dict[str, Any] | None = None


class ModelProvider(Protocol):
    provider_id: str
    model_id: str

    def complete(self, messages: list[dict], tools: list[dict], images: list[dict] | None = None) -> ModelTurn: ...


ToolHandler = Callable[[dict[str, Any], dict[str, Any]], Any]


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    side_effect: str = "read_only"  # read_only | external_read | write | destructive
    requires_human_approval: bool = False
    max_result_chars: int = 12_000


class ToolRegistry:
    """Explicit tool registry. Model output can never select Python imports or shell commands."""

    TOOL_NAME = re.compile(r"^[a-z][a-z0-9_.-]{1,80}$")
    SIDE_EFFECTS = {"read_only", "external_read", "local_compute", "write", "destructive"}

    def __init__(self):
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if not self.TOOL_NAME.fullmatch(spec.name):
            raise ValueError(f"invalid tool name: {spec.name}")
        if spec.name in self._tools:
            raise ValueError(f"duplicate tool: {spec.name}")
        if spec.side_effect not in self.SIDE_EFFECTS:
            raise ValueError(f"invalid side effect: {spec.side_effect}")
        if spec.max_result_chars < 128 or spec.max_result_chars > 100_000:
            raise ValueError("max_result_chars must be between 128 and 100000")
        if spec.parameters.get("type") != "object":
            raise ValueError("tool parameters must be a JSON schema object")
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise ToolPolicyError(f"unknown tool: {name}") from exc

    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self, allowlist: list[str] | set[str]) -> list[dict]:
        result = []
        for name in sorted(set(allowlist)):
            spec = self.get(name)
            result.append({"type": "function", "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
            }})
        return result

    def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        allowlist: set[str],
        context: dict[str, Any],
        approved: bool,
        allow_external: bool,
        approved_action_tools: set[str] | None = None,
    ) -> Any:
        if name not in allowlist:
            raise ToolPolicyError(f"tool is not included in the approved plan: {name}")
        spec = self.get(name)
        if not isinstance(arguments, dict):
            raise ToolPolicyError("tool arguments must be an object")
        validate_arguments(spec.parameters, arguments)
        GovernancePolicy.authorize_tool(spec, approved=approved, allow_external=allow_external, approved_action_tools=approved_action_tools)
        result = spec.handler(arguments, context)
        encoded = json.dumps(result, ensure_ascii=False, default=str)
        if len(encoded) > spec.max_result_chars:
            encoded = json.dumps({"truncated": True, "preview": encoded[:spec.max_result_chars - 128]}, ensure_ascii=False)
            return json.loads(encoded)
        return result


def validate_arguments(schema: dict[str, Any], value: dict[str, Any]) -> None:
    """Validate the JSON Schema subset used for tool contracts; unsupported constraints fail closed."""
    if schema.get("type") != "object" or not isinstance(value, dict):
        raise ToolPolicyError("tool arguments do not match object schema")
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    if not isinstance(properties, dict) or not isinstance(required, list):
        raise ToolPolicyError("invalid registered tool schema")
    missing = [key for key in required if key not in value]
    if missing:
        raise ToolPolicyError(f"missing required tool argument(s): {', '.join(map(str, missing))}")
    if schema.get("additionalProperties") is False:
        extra = set(value) - set(properties)
        if extra:
            raise ToolPolicyError(f"unexpected tool argument(s): {', '.join(sorted(extra))}")
    type_map = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict, "array": list, "null": type(None)}
    for key, item in value.items():
        definition = properties.get(key)
        if not definition:
            continue
        expected = definition.get("type")
        py_type = type_map.get(expected)
        if py_type is None:
            raise ToolPolicyError(f"unsupported schema type for {key}")
        if expected == "integer" and isinstance(item, bool):
            raise ToolPolicyError(f"invalid type for {key}: expected integer")
        if expected == "number" and isinstance(item, bool):
            raise ToolPolicyError(f"invalid type for {key}: expected number")
        if not isinstance(item, py_type):
            raise ToolPolicyError(f"invalid type for {key}: expected {expected}")
        if isinstance(item, str):
            if len(item) > int(definition.get("maxLength", 20_000)):
                raise ToolPolicyError(f"argument too long: {key}")
            if "enum" in definition and item not in definition["enum"]:
                raise ToolPolicyError(f"invalid enum value for {key}")
        if expected in {"integer", "number"}:
            if "minimum" in definition and item < definition["minimum"]:
                raise ToolPolicyError(f"argument below minimum: {key}")
            if "maximum" in definition and item > definition["maximum"]:
                raise ToolPolicyError(f"argument above maximum: {key}")


@dataclass
class AgentResult:
    answer: str
    messages: list[dict]
    events: list[dict]
    model_turns: int
    tool_calls: int
    provider: str
    model: str


class AgentLoop:
    """Bounded observe -> plan/tool-call -> execute -> observe loop."""

    def __init__(self, registry: ToolRegistry, *, max_model_turns: int = 8, max_tool_calls: int = 16, timeout_seconds: float = 240):
        if not 1 <= max_model_turns <= 20 or not 0 <= max_tool_calls <= 64:
            raise ValueError("agent loop limits are outside the supported range")
        self.registry = registry
        self.max_model_turns = max_model_turns
        self.max_tool_calls = max_tool_calls
        self.timeout_seconds = timeout_seconds

    def run(
        self,
        provider: ModelProvider,
        messages: list[dict],
        *,
        allowed_tools: list[str],
        context: dict[str, Any],
        approved: bool,
        allow_external: bool,
        approved_action_tools: set[str] | None = None,
        images: list[dict] | None = None,
        on_event: Callable[[dict], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> AgentResult:
        if not approved:
            raise ToolPolicyError("the execution plan has not been approved")
        allowlist = set(allowed_tools)
        schemas = self.registry.schemas(allowlist)
        conversation = [dict(message) for message in messages]
        if images:
            for message in reversed(conversation):
                if message.get("role") == "user":
                    message["_agent_images"] = images
                    break
        events: list[dict] = []
        model_turns = 0
        tool_calls = 0
        started = time.monotonic()

        def emit(kind: str, **data: Any) -> None:
            event = {"type": kind, "at": time.time(), **data}
            events.append(event)
            if on_event:
                on_event(event)

        while model_turns < self.max_model_turns:
            if is_cancelled and is_cancelled():
                emit("run.cancelled")
                raise AgentCancelled("agent run cancelled")
            if time.monotonic() - started > self.timeout_seconds:
                emit("run.timeout")
                raise AgentLimitError("agent execution timed out")
            model_turns += 1
            emit("model.started", turn=model_turns, tools_available=len(schemas))
            try:
                turn = provider.complete(conversation, schemas, images=None)
            except Exception as exc:
                emit("model.failed", turn=model_turns, error_type=type(exc).__name__)
                raise ModelProviderError(f"model request failed: {type(exc).__name__}") from exc
            if not isinstance(turn, ModelTurn):
                raise ModelProviderError("provider must return ModelTurn")
            emit("model.completed", turn=model_turns, tool_calls=len(turn.tool_calls), has_text=bool(turn.content.strip()))
            conversation.append(self._assistant_message(turn))
            if not turn.tool_calls:
                if not turn.content.strip():
                    raise ModelProviderError("model returned neither text nor tool calls")
                emit("run.completed", model_turns=model_turns, tool_calls=tool_calls)
                return AgentResult(turn.content.strip(), conversation, events, model_turns, tool_calls, provider.provider_id, provider.model_id)
            if model_turns >= self.max_model_turns:
                emit("run.limit_reached", limit="model_turns")
                raise AgentLimitError("model turn limit reached before a final answer")
            for call in turn.tool_calls:
                if is_cancelled and is_cancelled():
                    emit("run.cancelled")
                    raise AgentCancelled("agent run cancelled")
                tool_calls += 1
                if tool_calls > self.max_tool_calls:
                    emit("run.limit_reached", limit="tool_calls")
                    raise AgentLimitError("tool call limit reached")
                if not isinstance(call, dict) or not isinstance(call.get("name"), str) or not isinstance(call.get("id"), str):
                    raise ToolPolicyError("malformed tool call returned by provider")
                name = call["name"]
                arguments = call.get("arguments", {})
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError as exc:
                        raise ToolPolicyError("tool arguments are not valid JSON") from exc
                arg_hash = hashlib.sha256(json.dumps(arguments, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()
                emit("tool.started", tool=name, call_id=call["id"], argument_keys=sorted(arguments) if isinstance(arguments, dict) else [], argument_sha256=arg_hash)
                try:
                    result = self.registry.execute(name, arguments, allowlist=allowlist, context=context, approved=approved, allow_external=allow_external, approved_action_tools=approved_action_tools)
                except ToolPolicyError as exc:
                    emit("tool.blocked", tool=name, call_id=call["id"], reason=exc.code)
                    raise
                except Exception as exc:
                    emit("tool.failed", tool=name, call_id=call["id"], error_type=type(exc).__name__)
                    result = {"error": "工具执行失败；请根据已提供上下文继续，或说明无法完成。", "error_type": type(exc).__name__}
                else:
                    emit("tool.completed", tool=name, call_id=call["id"], result_type=type(result).__name__)
                conversation.append({"role": "tool", "tool_call_id": call["id"], "name": name, "content": json.dumps(result, ensure_ascii=False, default=str)[:20_000]})
        emit("run.limit_reached", limit="model_turns")
        raise AgentLimitError("model turn limit reached")

    @staticmethod
    def _assistant_message(turn: ModelTurn) -> dict:
        if turn.raw_message is not None:
            result = dict(turn.raw_message)
            result["role"] = "assistant"
            return result
        message: dict[str, Any] = {"role": "assistant", "content": turn.content}
        if turn.tool_calls:
            message["tool_calls"] = [{"id": call["id"], "type": "function", "function": {
                "name": call["name"],
                "arguments": json.dumps(call.get("arguments", {}), ensure_ascii=False),
            }} for call in turn.tool_calls]
        return message
