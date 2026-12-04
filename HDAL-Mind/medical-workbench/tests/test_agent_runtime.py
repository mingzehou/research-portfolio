import unittest

from services.agent.runtime import (
    AgentLoop,
    AgentCancelled,
    AgentLimitError,
    ModelTurn,
    ToolPolicyError,
    ToolRegistry,
    ToolSpec,
)


class ScriptedModel:
    provider_id = "test"
    model_id = "scripted"

    def __init__(self, turns):
        self.turns = list(turns)
        self.calls = []

    def complete(self, messages, tools, images=None):
        self.calls.append({"messages": list(messages), "tools": list(tools), "images": images or []})
        return self.turns.pop(0)


class AgentLoopTests(unittest.TestCase):
    def registry(self, calls):
        registry = ToolRegistry()
        registry.register(ToolSpec(
            name="knowledge.search",
            description="Search allowed local sources",
            parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"], "additionalProperties": False},
            handler=lambda args, context: calls.append(args["query"]) or {"hits": [{"source": "local:1", "text": "grounded excerpt"}]},
        ))
        return registry

    def test_runs_multiple_model_tool_turns_then_returns_final_answer_and_trace(self):
        calls = []
        model = ScriptedModel([
            ModelTurn(content="", tool_calls=[{"id": "tc-1", "name": "knowledge.search", "arguments": {"query": "MRI"}}]),
            ModelTurn(content="整理好了 [local:1]。"),
        ])
        events = []
        result = AgentLoop(self.registry(calls)).run(
            model,
            [{"role": "user", "content": "请整理证据"}],
            allowed_tools=["knowledge.search"],
            context={"case_id": "case-demo"},
            approved=True,
            allow_external=False,
            on_event=events.append,
        )
        self.assertEqual(result.answer, "整理好了 [local:1]。")
        self.assertEqual(calls, ["MRI"])
        self.assertEqual(result.tool_calls, 1)
        self.assertEqual([e["type"] for e in events].count("tool.completed"), 1)
        self.assertEqual(model.calls[1]["messages"][-1]["role"], "tool")

    def test_blocks_tool_not_in_approved_plan(self):
        model = ScriptedModel([ModelTurn(content="", tool_calls=[{"id": "tc-1", "name": "knowledge.search", "arguments": {"query": "MRI"}}])])
        with self.assertRaises(ToolPolicyError):
            AgentLoop(self.registry([])).run(model, [], allowed_tools=[], context={}, approved=True, allow_external=False)

    def test_external_tool_needs_explicit_external_data_approval(self):
        called = []
        registry = ToolRegistry()
        registry.register(ToolSpec(name="vision.inspect", description="Analyze selected image", parameters={"type": "object", "properties": {}, "additionalProperties": False}, handler=lambda *_: called.append(True) or {}, side_effect="external_read"))
        model = ScriptedModel([ModelTurn(content="", tool_calls=[{"id": "tc-1", "name": "vision.inspect", "arguments": {}}])])
        with self.assertRaises(ToolPolicyError):
            AgentLoop(registry).run(model, [], allowed_tools=["vision.inspect"], context={}, approved=True, allow_external=False)
        self.assertEqual(called, [])

    def test_state_changing_tool_requires_specific_tool_approval(self):
        called = []
        registry = ToolRegistry()
        registry.register(ToolSpec(name="record.write", description="Write a reviewed note", parameters={"type": "object", "properties": {}, "additionalProperties": False}, handler=lambda *_: called.append(True) or {"ok": True}, side_effect="write", requires_human_approval=True))
        model = ScriptedModel([ModelTurn(content="", tool_calls=[{"id": "tc-1", "name": "record.write", "arguments": {}}])])
        with self.assertRaises(ToolPolicyError):
            AgentLoop(registry).run(model, [], allowed_tools=["record.write"], context={}, approved=True, allow_external=False)
        self.assertEqual(called, [])

    def test_rejects_schema_invalid_arguments_before_handler(self):
        calls = []
        model = ScriptedModel([ModelTurn(content="", tool_calls=[{"id": "tc-1", "name": "knowledge.search", "arguments": {}}])])
        with self.assertRaises(ToolPolicyError):
            AgentLoop(self.registry(calls)).run(model, [], allowed_tools=["knowledge.search"], context={}, approved=True, allow_external=False)
        self.assertEqual(calls, [])

    def test_cancellation_is_distinct_from_failure(self):
        model = ScriptedModel([ModelTurn(content="done")])
        events = []
        with self.assertRaisesRegex(AgentCancelled, "cancelled"):
            AgentLoop(self.registry([])).run(
                model, [], allowed_tools=[], context={}, approved=True,
                allow_external=False, on_event=events.append, is_cancelled=lambda: True,
            )
        self.assertEqual(events[-1]["type"], "run.cancelled")
        self.assertNotIn("run.failed", [event["type"] for event in events])

    def test_stops_when_model_exceeds_turn_budget(self):
        turns = [ModelTurn(content="", tool_calls=[{"id": f"tc-{i}", "name": "knowledge.search", "arguments": {"query": "MRI"}}]) for i in range(3)]
        model = ScriptedModel(turns)
        loop = AgentLoop(self.registry([]), max_model_turns=2, max_tool_calls=10)
        with self.assertRaises(AgentLimitError):
            loop.run(model, [], allowed_tools=["knowledge.search"], context={}, approved=True, allow_external=False)
        self.assertEqual(len(model.calls), 2)


if __name__ == "__main__":
    unittest.main()
