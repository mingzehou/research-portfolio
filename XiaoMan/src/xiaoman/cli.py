from __future__ import annotations

import argparse
import asyncio
import json
import sys

import uvicorn

from xiaoman.agent.agriculture import AgricultureAgent
from xiaoman.agent.provider import DemoProvider, OpenAICompatibleProvider
from xiaoman.config import get_settings
from xiaoman.demo_data import seed_agriculture
from xiaoman.evaluation import list_datasets, run_agriculture_evaluation
from xiaoman.integrations.agriculture import DemoAgricultureBackend, HttpAgricultureBackend
from xiaoman.storage import Store


def main() -> None:
    parser = argparse.ArgumentParser(prog="longshang", description="垄上农业服务台 CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("serve", help="启动本地 API 与工作台")
    seed = sub.add_parser("seed", help="初始化 SQLite 并写入演示数据")
    seed.add_argument("--force-demo", action="store_true", help="显式确认写入合成演示记录")
    evaluate = sub.add_parser("eval", help="运行可复现的离线评测")
    agriculture_datasets = [
        d["name"] for d in list_datasets() if d["name"].startswith("agriculture-")
    ]
    evaluate.add_argument("--dataset", default="agriculture-core", choices=agriculture_datasets)
    evaluate.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    settings = get_settings()
    if args.command == "serve":
        uvicorn.run("xiaoman.api:app", host="127.0.0.1", port=8000, reload=False)
    elif args.command == "seed":
        store = Store(settings.data_dir / "longshang.sqlite3")
        store.initialize()
        if args.force_demo or not store.list_documents("demo-farm"):
            seed_agriculture(store)
            print(f"演示数据已写入：{store.path}")
        else:
            print("检测到已有演示知识数据；未覆盖。使用 --force-demo 可确认重复写入/更新演示条目。")
    elif args.command == "eval":
        store = Store(settings.data_dir / "longshang.sqlite3")
        store.initialize()
        seed_agriculture(store)
        provider = DemoProvider()
        if settings.model_provider == "openai" and settings.model_api_key:
            provider = OpenAICompatibleProvider(
                settings.model_base_url,
                settings.model_api_key,
                settings.model_name,
                settings.request_timeout_seconds,
            )
        backend = (
            HttpAgricultureBackend(
                settings.agriculture_api_base_url,
                settings.agriculture_api_token,
                settings.request_timeout_seconds,
            )
            if settings.agriculture_api_base_url
            else DemoAgricultureBackend()
        )
        agent = AgricultureAgent(store, provider, backend, settings.max_context_chars)
        report = asyncio.run(run_agriculture_evaluation(agent, args.dataset, args.limit))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        sys.exit(1 if report["metrics"]["scenario_pass_rate"] < 1.0 else 0)


if __name__ == "__main__":
    main()
