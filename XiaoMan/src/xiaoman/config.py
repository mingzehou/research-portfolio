from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True, slots=True)
class Settings:
    data_dir: Path
    demo_mode: bool
    model_provider: str
    model_base_url: str
    model_name: str
    model_api_key: str
    commerce_api_base_url: str
    commerce_api_token: str
    request_timeout_seconds: float
    max_tool_calls: int
    run_budget_seconds: float
    max_context_chars: int
    api_token: str
    agent_api_token: str
    cors_origins: tuple[str, ...]
    agriculture_api_base_url: str = ""
    agriculture_api_token: str = ""
    embedding_model: str = ""


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    return default if value is None else value.strip().lower() in {"1", "true", "yes", "on"}


def get_settings() -> Settings:
    load_dotenv(override=False)
    return Settings(
        data_dir=Path(os.getenv("XIAOMAN_DATA_DIR", "./data")).resolve(),
        demo_mode=_bool("XIAOMAN_DEMO_MODE", True),
        model_provider=os.getenv("XIAOMAN_MODEL_PROVIDER", "demo").lower(),
        model_base_url=os.getenv("XIAOMAN_MODEL_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
        model_name=os.getenv("XIAOMAN_MODEL_NAME", "gpt-4.1-mini"),
        model_api_key=os.getenv("XIAOMAN_MODEL_API_KEY", ""),
        commerce_api_base_url=os.getenv("XIAOMAN_COMMERCE_API_BASE_URL", "").rstrip("/"),
        commerce_api_token=os.getenv("XIAOMAN_COMMERCE_API_TOKEN", ""),
        request_timeout_seconds=float(os.getenv("XIAOMAN_REQUEST_TIMEOUT_SECONDS", "20")),
        max_tool_calls=int(os.getenv("XIAOMAN_MAX_TOOL_CALLS", "8")),
        run_budget_seconds=float(os.getenv("XIAOMAN_RUN_BUDGET_SECONDS", "25")),
        max_context_chars=int(os.getenv("XIAOMAN_MAX_CONTEXT_CHARS", "16000")),
        api_token=os.getenv("XIAOMAN_API_TOKEN", ""),
        agent_api_token=os.getenv("XIAOMAN_AGENT_API_TOKEN", ""),
        cors_origins=tuple(
            x.strip() for x in os.getenv("XIAOMAN_CORS_ORIGINS", "*").split(",") if x.strip()
        ),
        agriculture_api_base_url=os.getenv("AGRI_API_BASE_URL", "").rstrip("/"),
        agriculture_api_token=os.getenv("AGRI_API_TOKEN", ""),
        embedding_model=os.getenv("XIAOMAN_EMBEDDING_MODEL", "").strip(),
    )
