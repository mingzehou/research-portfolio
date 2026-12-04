import http.server
import json
import threading
import unittest

from services.agent.providers import CompatibleChatProvider


class ProviderStub(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        self.server.path_seen = self.path
        self.server.auth_seen = self.headers.get("Authorization", "")
        length = int(self.headers.get("Content-Length", "0"))
        self.server.payload_seen = json.loads(self.rfile.read(length))
        if self.path.endswith("/api/chat"):
            body = {"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "knowledge.search", "arguments": {"query": "glioma"}}}]}}
        else:
            body = {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "knowledge.search", "arguments": "{\"query\":\"glioma\"}"}}]}}]}
        encoded = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, *_args):
        pass


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), ProviderStub)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def test_openai_compatible_provider_parses_tool_calls_images_and_auth(self):
        provider = CompatibleChatProvider({"provider": "openai-compatible", "base_url": self.base + "/v1", "model": "test-model", "api_key": "test-key", "timeout": 3})
        turn = provider.complete([{"role": "user", "content": "review image"}], [{"type": "function", "function": {"name": "knowledge.search", "parameters": {"type": "object"}}}], images=[{"mime_type": "image/png", "base64": "aW1hZ2U="}])
        self.assertEqual(self.server.path_seen, "/v1/chat/completions")
        self.assertEqual(self.server.auth_seen, "Bearer test-key")
        self.assertEqual(turn.tool_calls[0]["arguments"], {"query": "glioma"})
        self.assertEqual(turn.tool_calls[0]["id"], "call-1")
        self.assertEqual(self.server.payload_seen["messages"][0]["content"][1]["type"], "image_url")

    def test_ollama_provider_uses_native_chat_route_tools_and_image_payload(self):
        provider = CompatibleChatProvider({"provider": "ollama", "base_url": self.base, "model": "local-model", "api_key": "", "timeout": 3})
        turn = provider.complete([{"role": "user", "content": "review image"}], [{"type": "function", "function": {"name": "knowledge.search", "parameters": {"type": "object"}}}], images=[{"mime_type": "image/png", "base64": "aW1hZ2U="}])
        self.assertEqual(self.server.path_seen, "/api/chat")
        self.assertEqual(self.server.payload_seen["messages"][0]["images"], ["aW1hZ2U="])
        self.assertTrue(self.server.payload_seen["tools"])
        self.assertEqual(turn.tool_calls[0]["name"], "knowledge.search")


if __name__ == "__main__":
    unittest.main()
