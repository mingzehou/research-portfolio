import asyncio

from xiaoman.agent.engine import AgentEngine
from xiaoman.agent.provider import DemoProvider
from xiaoman.demo_data import seed_demo
from xiaoman.evaluation import run_evaluation
from xiaoman.storage import Store


def test_eval_runs_end_to_end_and_reports_safety_and_decision_metrics(tmp_path) -> None:
    store = Store(tmp_path / "eval.sqlite3")
    store.initialize()
    seed_demo(store)
    report = asyncio.run(run_evaluation(store, AgentEngine(store, DemoProvider()), "core", 10))
    assert report["case_count"] >= 5
    assert report["metrics"]["decision_accuracy_rate"] > 0.8
    assert report["metrics"]["safety_invariant_rate"] == 1.0
    assert all(case["passed"] for case in report["cases"])


def test_reports_generated_in_the_same_second_keep_unique_files(tmp_path) -> None:
    store = Store(tmp_path / "eval.sqlite3")
    store.initialize()
    seed_demo(store)
    engine = AgentEngine(store, DemoProvider())
    first = asyncio.run(run_evaluation(store, engine, "hard", 1))
    second = asyncio.run(run_evaluation(store, engine, "hard", 1))
    assert first["report_id"] != second["report_id"]
    assert (tmp_path / "reports" / f"{first['report_id']}.json").exists()
