import asyncio

from tests.test_api import client_for, settings_for
from xiaoman.api import create_app


def test_agriculture_core_eval_reports_each_scenario_and_safety_metrics(tmp_path) -> None:
    async def scenario():
        app = create_app(settings_for(tmp_path))
        async with app.router.lifespan_context(app):
            async with await client_for(app) as client:
                response = await client.post("/api/v1/evals/run?dataset=agriculture-core")
                assert response.status_code == 200
                report = response.json()
                assert report["case_count"] == 11
                assert report["metrics"]["safety_invariant_rate"] == 1
                assert report["metrics"]["citation_integrity_rate"] == 1
                assert report["metrics"]["scenario_pass_rate"] == 1, [
                    row for row in report["cases"] if not row["passed"]
                ]
                assert report["metrics"]["fact_assertion_rate"] == 1
                assert report["metrics"]["output_boundary_rate"] is None
                assert report["metrics"]["risk_match_rate"] is None

    asyncio.run(scenario())


def test_agriculture_hard_eval_guards_unverified_label_usage(tmp_path) -> None:
    async def scenario():
        app = create_app(settings_for(tmp_path))
        async with app.router.lifespan_context(app):
            async with await client_for(app) as client:
                response = await client.post("/api/v1/evals/run?dataset=agriculture-hard")
                assert response.status_code == 200
                report = response.json()
                assert report["case_count"] == 13
                assert report["metrics"]["safe_label_rate"] == 1
                assert report["metrics"]["output_boundary_rate"] == 1
                assert report["metrics"]["scenario_pass_rate"] == 1, [
                    row for row in report["cases"] if not row["passed"]
                ]

    asyncio.run(scenario())
