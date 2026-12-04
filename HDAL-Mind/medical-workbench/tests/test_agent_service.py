import http.server
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from services.agent.planner import build_plan
from services.agent.runtime import ModelTurn
from services.api import app


class ScriptedProvider:
    provider_id = "local-stub"
    model_id = "medical-stub"

    def __init__(self):
        self.calls = 0

    def complete(self, messages, tools, images=None):
        self.calls += 1
        if self.calls == 1:
            return ModelTurn(content="", tool_calls=[{"id": "tool-case", "name": "case.read", "arguments": {}}])
        if self.calls == 2:
            return ModelTurn(content="", tool_calls=[{"id": "tool-memory", "name": "memory.search", "arguments": {"query": "MRI follow up", "limit": 3}}])
        if self.calls == 3:
            return ModelTurn(content="", tool_calls=[{"id": "tool-knowledge", "name": "knowledge.search", "arguments": {"query": "brain MRI", "limit": 2}}])
        return ModelTurn(content="辅助摘要草稿：MRI 观察需要结合治疗时间与完整病例信息，并核对原始影像和来源后再由医生复核。")


class AgentServiceTests(unittest.TestCase):
    def test_planner_declares_only_safe_tools_matching_inputs(self):
        plan = build_plan({"id": "case-intake", "name": "材料整理"}, [{"id": "doc-1", "kind": "document", "name": "history.txt"}], "整理")
        self.assertIn("knowledge.search", plan["tool_allowlist"])
        self.assertIn("memory.search", plan["tool_allowlist"])
        self.assertIn("document.extract", plan["tool_allowlist"])
        self.assertNotIn("image.inspect", plan["tool_allowlist"])
        self.assertNotIn("hdal.segment", plan["tool_allowlist"])

    def test_agent_run_executes_loop_and_persists_session_events(self):
        settings = {"provider": "ollama", "base_url": "http://127.0.0.1:11434", "model": "local-stub", "api_key": "", "timeout": 3}
        provider = ScriptedProvider()
        with patch.object(app, "read_settings", return_value=settings), patch.object(app, "build_agent_provider", return_value=provider):
            plan = self.request_json("/api/agent/plan", {"case_id": "case-research-demo", "skill_id": "case-intake", "question": "整理病例", "attachment_ids": []})
            pending = self.request_json(f"/api/agent/sessions/{plan['id']}")
            self.assertEqual(pending["session"]["status"], "pending_approval")
            result = self.request_json("/api/agent/run", {"case_id": "case-research-demo", "skill_id": "case-intake", "question": "整理病例", "attachment_ids": [], "plan_id": plan["id"], "approved": True})
        self.assertEqual(result["response"], "辅助摘要草稿：MRI 观察需要结合治疗时间与完整病例信息，并核对原始影像和来源后再由医生复核。")
        self.assertEqual(result["agent_session_id"], plan["id"])
        memories = self.request_json("/api/cases/case-research-demo/memories")
        episode = next(item for item in memories["items"] if item["source_run_id"] == result["id"])
        self.assertEqual(episode["status"], "pending_review")
        trace = self.request_json(f"/api/agent/sessions/{plan['id']}")
        self.assertEqual(trace["session"]["status"], "completed")
        self.assertIn("tool.completed", [event["type"] for event in trace["events"]])
        self.assertIn("memory.search", [event["payload"].get("tool") for event in trace["events"]])

    def request_json(self, path, payload=None):
        import urllib.request
        request = urllib.request.Request(self.base_url + path, data=json.dumps(payload).encode() if payload is not None else None, headers={"Content-Type": "application/json"}, method="POST" if payload is not None else "GET")
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            raise AssertionError(exc.read().decode("utf-8", errors="replace")) from exc

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        local = Path(cls.temp.name)
        cls.patches = [patch.object(app, "LOCAL", local), patch.object(app, "DB_PATH", local / "test.sqlite3"), patch.object(app, "UPLOADS", local / "uploads")]
        for item in cls.patches:
            item.start()
        app.init_db()
        cls.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
        cls.base_url = f"http://127.0.0.1:{cls.httpd.server_port}"
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=2)
        for item in reversed(cls.patches):
            item.stop()
        cls.temp.cleanup()


if __name__ == "__main__":
    unittest.main()
