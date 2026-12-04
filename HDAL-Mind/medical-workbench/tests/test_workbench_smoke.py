"""CPU-only checks against a local protocol stub; no external clinical model is used."""
import http.server
import json
import base64
import hashlib
import tempfile
import threading
import urllib.request
from urllib.parse import quote
import unittest
from pathlib import Path
from unittest.mock import patch

from services.api import app
from services.agent.planner import build_plan
from services.agent.memory import create_episode


class StubHandler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        size = int(self.headers.get("Content-Length", "0"))
        payload = self.rfile.read(size)
        self.server.last_payload = payload if self.path.endswith("/audio/transcriptions") else json.loads(payload)
        self.server.last_auth = self.headers.get("Authorization", "")
        response = {"text": "本地语音协议桩转写；请人工核对。"} if self.path.endswith("/audio/transcriptions") else {"choices": [{"message": {"content": "本地协议桩响应；不代表医疗分析。"}}]}
        body = json.dumps(response, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


class WorkbenchSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        local = Path(cls.temp.name)
        cls.patches = [
            patch.object(app, "LOCAL", local),
            patch.object(app, "DB_PATH", local / "test.sqlite3"),
            patch.object(app, "UPLOADS", local / "uploads"),
        ]
        for item in cls.patches:
            item.start()
        app.init_db()
        cls.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
        cls.base_url = f"http://127.0.0.1:{cls.httpd.server_port}"
        cls.server_thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.server_thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        for item in reversed(cls.patches):
            item.stop()
        cls.temp.cleanup()

    def request_json(self, path, payload=None):
        request = urllib.request.Request(self.base_url + path, data=json.dumps(payload).encode() if payload is not None else None, headers={"Content-Type": "application/json"}, method="POST" if payload is not None else "GET")
        with urllib.request.urlopen(request, timeout=3) as response:
            return json.loads(response.read())

    def test_skill_catalog_has_documented_medical_skills(self):
        root = Path(__file__).resolve().parents[1]
        manifests = list((root / "skills").glob("*/manifest.json"))
        self.assertEqual(len(manifests), 66)
        for manifest in manifests:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertTrue(data["id"])
            self.assertTrue((manifest.parent / "SKILL.md").is_file())

    def test_local_http_api_serves_health_skills_and_built_ui(self):
        health = self.request_json("/api/health")
        skills = self.request_json("/api/skills")
        detail = self.request_json("/api/skills/mri-segmentation")
        with urllib.request.urlopen(self.base_url + "/", timeout=3) as response:
            html = response.read().decode("utf-8")
        self.assertTrue(health["ok"])
        self.assertEqual({item["id"] for item in skills["items"]}, app.HDAL_MIND_SKILLS)
        self.assertIn("滑窗", detail["instructions"])
        self.assertIn("HDAL", html)

    def test_agent_planner_separates_hdal_from_language_model_tools(self):
        plan = build_plan({"id": "mri-segmentation", "name": "HDAL MRI 分割"}, [{"id": "att-1", "name": "scan.nii.gz", "kind": "nifti"}], "segment")
        self.assertEqual(plan["executor"], "hdal")
        self.assertEqual(plan["tools"], ["hdal.segment"])
        self.assertFalse(plan["external_request"])
        with self.assertRaises(ValueError):
            build_plan({"id": "mri-observation", "name": "MRI 观察"}, [], "review")

    def test_agent_plan_requires_user_confirmation_before_analysis(self):
        plan = self.request_json("/api/agent/plan", {"case_id": "case-research-demo", "skill_id": "case-intake", "question": "整理材料", "attachment_ids": []})
        self.assertTrue(plan["requires_human_approval"])
        self.assertEqual(plan["status"], "pending-human-approval")
        request = urllib.request.Request(self.base_url + "/api/analyze", data=json.dumps({"case_id": "case-research-demo", "skill_id": "case-intake", "question": "整理材料", "attachment_ids": [], "plan_id": plan["id"]}).encode(), headers={"Content-Type": "application/json"}, method="POST")
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request, timeout=3)
        self.assertEqual(error.exception.code, 409)

    def test_openai_compatible_adapter_uses_configured_local_endpoint(self):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), StubHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}/v1"
        with patch.object(app, "read_settings", return_value={"provider": "openai-compatible", "base_url": base, "model": "protocol-stub", "api_key": "secret", "timeout": 3}):
            answer, provider, model = app.call_model([{"role": "user", "content": "只测试协议"}])
        server.shutdown()
        server.server_close()
        self.assertEqual(answer, "本地协议桩响应；不代表医疗分析。")
        self.assertEqual((provider, model), ("openai-compatible", "protocol-stub"))
        self.assertEqual(server.last_auth, "Bearer secret")
        self.assertEqual(server.last_payload["messages"][0]["content"], "只测试协议")

    def test_transcription_adapter_sends_audio_to_compatible_route(self):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), StubHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}/v1"
        cfg = {"provider": "openai-compatible", "base_url": base, "model": "chat-stub", "transcription_model": "asr-stub", "api_key": "secret", "timeout": 3}
        with patch.object(app, "read_settings", return_value=cfg):
            text, model = app.transcribe_audio("voice.wav", b"audio-bytes")
        server.shutdown()
        server.server_close()
        self.assertEqual(text, "本地语音协议桩转写；请人工核对。")
        self.assertEqual(model, "asr-stub")
        self.assertIn(b"name=\"file\"; filename=\"voice.wav\"", server.last_payload)
        self.assertIn(b"audio-bytes", server.last_payload)
        self.assertEqual(server.last_auth, "Bearer secret")

    def test_knowledge_retrieval_keeps_source_provenance(self):
        docs = app.retrieve_knowledge("MRI 影像诊断评估", 4)
        self.assertTrue(docs)
        self.assertTrue(all(item["source_url"].startswith("https://") for item in docs))
        self.assertTrue(all(item["text"] for item in docs))
        self.assertTrue(all(item["retrieval_method"] == "bm25+hashing-vector+rrf" for item in docs))
        with app.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM memory_vectors").fetchone()[0], db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            documents = db.execute("SELECT content,sha256 FROM documents").fetchall()
        self.assertTrue(all(hashlib.sha256(row["content"].encode("utf-8")).hexdigest() == row["sha256"] for row in documents))

    def test_case_memory_is_reviewed_and_searchable_only_inside_its_case(self):
        with app.connect() as db:
            pending = create_episode(db, "case-research-demo", "run-memory-test", "放疗后复查 MRI 的变化需要结合治疗时间和随访序列评估。", [{"document_id": "rano"}])
        queue = self.request_json("/api/cases/case-research-demo/memories")
        self.assertEqual(queue["items"][0]["status"], "pending_review")
        query = quote("放疗后复查 MRI")
        self.assertEqual(self.request_json(f"/api/cases/case-research-demo/memories?q={query}")["items"], [])
        reviewed = self.request_json(f"/api/memories/{pending['id']}/review", {"status": "approved", "note": "已核对来源与适用范围"})
        self.assertEqual(reviewed["status"], "approved")
        matches = self.request_json(f"/api/cases/case-research-demo/memories?q={query}")
        self.assertEqual(matches["items"][0]["id"], pending["id"])
        self.assertEqual(self.request_json(f"/api/cases/case-memory-other/memories?q={query}")["items"], [])

    def test_memory_benchmark_api_reports_retrieval_capabilities(self):
        report = self.request_json("/api/memories/evaluate")
        self.assertEqual(report["case_count"], 5)
        self.assertEqual(report["passed"], 5)
        self.assertEqual(report["model_calls"], 0)
        self.assertEqual(report["metrics"]["case_isolation_accuracy"], 1.0)

    def test_chunked_upload_saves_large_file_metadata_without_json_single_upload(self):
        start = self.request_json("/api/uploads/start", {"case_id": "case-research-demo", "name": "sample.nii.gz", "size": 3})
        self.request_json("/api/uploads/chunk", {"upload_id": start["upload_id"], "index": 0, "content_base64": base64.b64encode(b"nii").decode()})
        done = self.request_json("/api/uploads/finish", {"upload_id": start["upload_id"]})
        self.assertEqual(done["kind"], "nifti")
        self.assertEqual(done["byte_size"], 3)
        with app.connect() as db:
            row = db.execute("SELECT sha256 FROM attachments WHERE id=?", (done["id"],)).fetchone()
        self.assertEqual(row["sha256"], hashlib.sha256(b"nii").hexdigest())


if __name__ == "__main__":
    unittest.main()
