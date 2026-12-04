from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlparse

from .runtime import ModelProviderError, ModelTurn


class CompatibleChatProvider:
    """OpenAI Chat Completions or Ollama /api/chat adapter, with a shared tool-call shape."""

    def __init__(self, settings: dict[str, Any]):
        self.provider_id = str(settings.get("provider", ""))
        self.model_id = str(settings.get("model", ""))
        self.base_url = str(settings.get("base_url", "")).rstrip("/")
        self.api_key = str(settings.get("api_key", ""))
        self.timeout = max(1, min(int(settings.get("timeout", 90)), 240))
        if self.provider_id not in {"ollama", "openai-compatible"}:
            raise ModelProviderError("unsupported model provider")
        parsed = urlparse(self.base_url)
        local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ModelProviderError("model endpoint must be an HTTP(S) URL")
        if parsed.scheme == "http" and not local:
            raise ModelProviderError("remote model endpoints must use HTTPS")
        if not self.model_id:
            raise ModelProviderError("model ID is required")

    def complete(self, messages: list[dict], tools: list[dict], images: list[dict] | None = None) -> ModelTurn:
        if self.provider_id == "ollama":
            url = self.base_url if self.base_url.endswith("/api/chat") else self.base_url + "/api/chat"
            payload: dict[str, Any] = {"model": self.model_id, "messages": self._ollama_messages(messages, images), "stream": False, "options": {"temperature": 0.2}}
            if tools:
                payload["tools"] = tools
        else:
            url = self._openai_url()
            payload = {"model": self.model_id, "messages": self._openai_messages(messages, images), "temperature": 0.2, "stream": False}
            if tools:
                payload["tools"] = tools
                payload["tool_choice"] = "auto"
        headers = {"Content-Type": "application/json"}
        if self.api_key and self.provider_id == "openai-compatible":
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            # Avoid logging credentials or unbounded upstream error bodies.
            detail = exc.read(1200).decode("utf-8", errors="replace")
            raise ModelProviderError(f"model endpoint returned HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ModelProviderError(f"model endpoint is unavailable: {type(exc).__name__}") from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ModelProviderError("model endpoint returned invalid JSON") from exc
        message = self._extract_message(data)
        return self._normalize_turn(message)

    def _openai_url(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        if self.base_url.endswith("/v1"):
            return self.base_url + "/chat/completions"
        return self.base_url + "/v1/chat/completions"

    @staticmethod
    def _extract_message(data: Any) -> dict:
        if not isinstance(data, dict):
            raise ModelProviderError("model response must be a JSON object")
        if "message" in data and isinstance(data["message"], dict):
            return data["message"]  # Ollama chat
        choices = data.get("choices") or []
        if choices and isinstance(choices[0], dict) and isinstance(choices[0].get("message"), dict):
            return choices[0]["message"]
        raise ModelProviderError("model response did not contain an assistant message")

    @staticmethod
    def _normalize_turn(message: dict) -> ModelTurn:
        content = message.get("content", "")
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise ModelProviderError("assistant content must be text")
        calls = []
        for index, call in enumerate(message.get("tool_calls") or []):
            function = call.get("function", {}) if isinstance(call, dict) else {}
            name = function.get("name")
            if not isinstance(name, str):
                raise ModelProviderError("tool call has no function name")
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError as exc:
                    raise ModelProviderError("tool call arguments are invalid JSON") from exc
            if not isinstance(arguments, dict):
                raise ModelProviderError("tool call arguments must be a JSON object")
            call_id = call.get("id") or f"ollama-call-{index}"
            calls.append({"id": str(call_id), "name": name, "arguments": arguments})
        return ModelTurn(content=content, tool_calls=calls, raw_message=dict(message))

    @staticmethod
    def _openai_messages(messages: list[dict], images: list[dict] | None) -> list[dict]:
        result = []
        for index, original in enumerate(messages):
            item = {key: value for key, value in original.items() if not key.startswith("_") and key != "images"}
            attached = original.get("_agent_images", [])
            if images and index == len(messages) - 1:
                attached = images
            if attached and item.get("role") == "user":
                text = item.get("content", "")
                parts = [{"type": "text", "text": text}] if isinstance(text, str) and text else []
                for image in attached:
                    parts.append({"type": "image_url", "image_url": {"url": f"data:{image['mime_type']};base64,{image['base64']}"}})
                item["content"] = parts
            result.append(item)
        return result

    @staticmethod
    def _ollama_messages(messages: list[dict], images: list[dict] | None) -> list[dict]:
        result = []
        for index, original in enumerate(messages):
            role = original.get("role", "user")
            if role == "tool":
                item = {"role": "tool", "content": str(original.get("content", ""))}
            else:
                item = {key: value for key, value in original.items() if not key.startswith("_") and key not in {"tool_call_id", "name", "images"}}
                item.setdefault("role", role)
            attached = original.get("_agent_images", [])
            if images and index == len(messages) - 1:
                attached = images
            if attached and item.get("role") == "user":
                item["images"] = [image["base64"] for image in attached]
            result.append(item)
        return result
