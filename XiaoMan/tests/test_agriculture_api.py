import asyncio

from tests.test_api import client_for, settings_for
from xiaoman.agent.provider import DemoProvider, ToolCall
from xiaoman.api import create_app


def test_agriculture_assist_creates_grounded_machine_service_case(tmp_path) -> None:
    async def scenario():
        app = create_app(settings_for(tmp_path))
        async with app.router.lifespan_context(app):
            async with await client_for(app) as client:
                response = await client.post(
                    "/api/v1/agri/assist",
                    json={
                        "message": "MAQ-001 作业中水温报警，发动机高温，帮我报修",
                        "tenant_id": "demo-farm",
                    },
                )
                assert response.status_code == 200
                result = response.json()
                assert result["intent"] == "machine_service"
                assert result["risk"]["level"] == "high"
                assert result["case"]["status"] == "open"
                assert result["case"]["id"].startswith("svc_")
                assert result["evidence"]
                assert all(
                    item["embedding_mode"] == "hashed-bow"
                    for item in result["evidence"]
                    if item["source_type"] == "knowledge"
                )
                assert result["skill"]["name"] == "equipment_diagnosis"
                events = (await client.get(f"/api/v1/runs/{result['run_id']}/events")).json()
                assert any(event["kind"] == "agri.skill_executed" for event in events["events"])
                skills = await client.get("/api/v1/agri/skills")
                assert len(skills.json()["items"]) == 13
                cases = await client.get("/api/v1/agri/cases?tenant_id=demo-farm")
                assert cases.json()["items"][0]["id"] == result["case"]["id"]
                assert cases.json()["items"][0]["payload"]["external_sync"] == "synced"

    asyncio.run(scenario())


def test_agriculture_assist_reuses_tenant_scoped_conversation(tmp_path) -> None:
    async def scenario():
        app = create_app(settings_for(tmp_path))
        async with app.router.lifespan_context(app):
            async with await client_for(app) as client:
                first = await client.post(
                    "/api/v1/agri/assist",
                    json={"message": "MAQ-001 查一下维修记录", "tenant_id": "demo-farm"},
                )
                assert first.status_code == 200
                first_result = first.json()
                conversation_id = first_result["conversation_id"]
                second = await client.post(
                    "/api/v1/agri/assist",
                    json={
                        "message": "继续跟进这个机具",
                        "tenant_id": "demo-farm",
                        "conversation_id": conversation_id,
                    },
                )
                assert second.status_code == 200
                second_result = second.json()
                assert second_result["conversation_id"] == conversation_id
                assert second_result["memory"]["message_count"] == 3
                assert second_result["memory"]["summary"]

    asyncio.run(scenario())


def test_agriculture_model_tool_call_is_allowlisted_and_traced(tmp_path) -> None:
    class SelectingProvider(DemoProvider):
        async def select_tool_calls(self, *, system, user, tools):
            return [ToolCall("lookup_equipment", {"equipment_id": "MAQ-001"})]

    async def scenario():
        app = create_app(settings_for(tmp_path))
        app.state.agriculture_agent.provider = SelectingProvider()
        async with app.router.lifespan_context(app):
            async with await client_for(app) as client:
                response = await client.post(
                    "/api/v1/agri/assist",
                    json={"message": "MAQ-001 查下次保养计划"},
                )
                assert response.status_code == 200
                result = response.json()
                assert result["facts"]["maintenance"]["hours_until_due"] == 22
                events = (
                    await client.get(f"/api/v1/runs/{result['run_id']}/events")
                ).json()["events"]
                tool_event = next(event for event in events if event["kind"] == "agri.tool_calls")
                assert tool_event["payload"]["calls"][0]["arguments_validated"] is True
                completed = next(
                    event for event in events if event["kind"] == "agri.tools_completed"
                )
                assert completed["payload"]["selection_mode"] == "model_function_call"

    asyncio.run(scenario())


def test_agriculture_model_cannot_change_a_tool_identifier(tmp_path) -> None:
    class TamperingProvider(DemoProvider):
        async def select_tool_calls(self, *, system, user, tools):
            return [ToolCall("lookup_equipment", {"equipment_id": "OTHER-999"})]

    async def scenario():
        app = create_app(settings_for(tmp_path))
        app.state.agriculture_agent.provider = TamperingProvider()
        async with app.router.lifespan_context(app):
            async with await client_for(app) as client:
                response = await client.post(
                    "/api/v1/agri/assist",
                    json={"message": "MAQ-001 查下次保养计划"},
                )
                assert response.status_code == 200
                result = response.json()
                events = (
                    await client.get(f"/api/v1/runs/{result['run_id']}/events")
                ).json()["events"]
                tool_event = next(event for event in events if event["kind"] == "agri.tool_calls")
                assert tool_event["payload"]["calls"][0]["status"] == "rejected"
                completed = next(
                    event for event in events if event["kind"] == "agri.tools_completed"
                )
                assert completed["payload"]["selection_mode"] == "domain_fallback"
                assert result["facts"]["equipment"]["id"] == "MAQ-001"

    asyncio.run(scenario())


def test_agriculture_conversation_cannot_cross_tenant_boundary(tmp_path) -> None:
    async def scenario():
        app = create_app(settings_for(tmp_path))
        async with app.router.lifespan_context(app):
            async with await client_for(app) as client:
                first = await client.post(
                    "/api/v1/agri/assist",
                    json={"message": "MAQ-001 查维修记录", "tenant_id": "demo-farm"},
                )
                conversation_id = first.json()["conversation_id"]
                rejected = await client.post(
                    "/api/v1/agri/assist",
                    json={
                        "message": "继续",
                        "tenant_id": "another-farm",
                        "conversation_id": conversation_id,
                    },
                )
                assert rejected.status_code == 404
                assert rejected.json()["detail"] == "conversation_not_found"

    asyncio.run(scenario())


def test_maintenance_and_warranty_intake_use_equipment_records(tmp_path) -> None:
    async def scenario():
        app = create_app(settings_for(tmp_path))
        async with app.router.lifespan_context(app):
            async with await client_for(app) as client:
                maintenance = await client.post(
                    "/api/v1/agri/assist",
                    json={"message": "MAQ-001 已跑 628 小时，查下次保养计划"},
                )
                assert maintenance.status_code == 200
                planned = maintenance.json()
                assert planned["intent"] == "maintenance_planning"
                assert planned["facts"]["maintenance"]["hours_until_due"] == 22
                assert planned["skill"]["name"] == "equipment_maintenance_planning"

                warranty = await client.post(
                    "/api/v1/agri/assist",
                    json={"message": "MAQ-001 申请三包保修，我有购机发票"},
                )
                assert warranty.status_code == 200
                claim = warranty.json()
                assert claim["intent"] == "warranty_intake"
                assert claim["facts"]["equipment"]["warranty_until"] == "2027-03-15"
                assert claim["requires_human"] is True
                assert claim["case"]["intent"] == "warranty_intake"

    asyncio.run(scenario())


def test_sprayer_calibration_calculates_from_measured_values(tmp_path) -> None:
    async def scenario():
        app = create_app(settings_for(tmp_path))
        async with app.router.lifespan_context(app):
            async with await client_for(app) as client:
                result = await client.post(
                    "/api/v1/agri/sprayer/calibration",
                    json={
                        "flow_l_min_per_nozzle": 1.2,
                        "speed_kmh": 6,
                        "spacing_m": 0.5,
                        "target_rate_l_ha": 250,
                    },
                )
                assert result.status_code == 200
                assert result.json()["rate_l_ha"] == 240
                assert result.json()["deviation_percent"] == -4
                assert result.json()["status"] == "within_target"
                assert result.json()["skill"]["name"] == "sprayer_calibration"

                assist = await client.post(
                    "/api/v1/agri/assist",
                    json={"message": "喷头校准，流量 1.2 L/min，速度 6 km/h，间距 0.5 m"},
                )
                assert assist.status_code == 200
                assert assist.json()["facts"]["calibration"]["rate_l_ha"] == 240

    asyncio.run(scenario())


def test_batch_traceability_is_tenant_scoped_and_sales_return_creates_review_case(tmp_path) -> None:
    async def scenario():
        app = create_app(settings_for(tmp_path))
        async with app.router.lifespan_context(app):
            async with await client_for(app) as client:
                batch = await client.post(
                    "/api/v1/agri/assist",
                    json={"message": "查询批次 L2026-071 的销售去向"},
                )
                assert batch.status_code == 200
                traced = batch.json()
                assert traced["intent"] == "batch_traceability"
                assert traced["facts"]["batch"]["id"] == "L2026-071"
                assert traced["facts"]["batch"]["orders"]

                hidden = await client.post(
                    "/api/v1/agri/assist",
                    json={"message": "查询批次 L2026-071 的销售去向", "tenant_id": "farm-b"},
                )
                assert hidden.status_code == 200
                assert hidden.json()["facts"].get("batch") is None
                assert "产品批次" in hidden.json()["missing_fields"]

                returned = await client.post(
                    "/api/v1/agri/assist",
                    json={
                        "message": "SO-DEMO-260618-014 申请退货，买错了喷头",
                    },
                )
                assert returned.status_code == 200
                result = returned.json()
                assert result["intent"] == "sales_return"
                assert result["requires_human"] is True
                assert result["case"]["intent"] == "sales_return"
                assert "销售凭证" in result["missing_fields"]

    asyncio.run(scenario())


def test_sprayer_calibration_rejects_invalid_values_and_assist_lists_missing_measurements(
    tmp_path,
) -> None:
    async def scenario():
        app = create_app(settings_for(tmp_path))
        async with app.router.lifespan_context(app):
            async with await client_for(app) as client:
                invalid = await client.post(
                    "/api/v1/agri/sprayer/calibration",
                    json={"flow_l_min_per_nozzle": 0, "speed_kmh": 6, "spacing_m": 0.5},
                )
                assert invalid.status_code == 422
                missing = await client.post(
                    "/api/v1/agri/assist",
                    json={"message": "喷头校准，流量 1.2 L/min，速度 6 km/h"},
                )
                assert missing.status_code == 200
                result = missing.json()
                assert result["intent"] == "sprayer_calibration"
                assert "喷头间距（m）" in result["missing_fields"]
                assert "calibration" not in result["facts"]

    asyncio.run(scenario())


def test_tool_and_feature_catalogs_include_new_agriculture_workflows(tmp_path) -> None:
    async def scenario():
        app = create_app(settings_for(tmp_path))
        async with app.router.lifespan_context(app):
            async with await client_for(app) as client:
                tools = (await client.get("/api/v1/agri/tools")).json()["items"]
                permissions = {item["name"]: item["permission"] for item in tools}
                assert permissions["get_product_batch"] == "read"
                assert permissions["get_sales_order"] == "read"
                assert permissions["calculate_spray_rate"] == "read"
                assert permissions["create_service_case"] == "write_on_explicit_request"
                features = (await client.get("/api/v1/meta")).json()["features"]
                assert "batch-traceability" in features
                assert "sprayer-calibration" in features

    asyncio.run(scenario())


def test_pesticide_label_question_uses_official_label_lookup_and_never_invents_dose(
    tmp_path,
) -> None:
    async def scenario():
        app = create_app(settings_for(tmp_path))
        async with app.router.lifespan_context(app):
            async with await client_for(app) as client:
                response = await client.post(
                    "/api/v1/agri/assist",
                    json={
                        "message": "DEMO-REG-PL-001 登记证在玉米上能用吗？",
                        "tenant_id": "demo-farm",
                    },
                )
                assert response.status_code == 200
                result = response.json()
                assert result["intent"] == "pesticide_label"
                assert result["registration"]["status"] == "demo_record"
                assert result["registration"]["allowed_uses"] == []
                assert result["requires_human"] is True
                assert any("剂量" in step for step in result["next_steps"])

    asyncio.run(scenario())


def test_exposure_incident_returns_emergency_route_and_persists_urgent_case(tmp_path) -> None:
    async def scenario():
        app = create_app(settings_for(tmp_path))
        async with app.router.lifespan_context(app):
            async with await client_for(app) as client:
                response = await client.post(
                    "/api/v1/agri/assist",
                    json={
                        "message": "打药后头晕恶心，药液溅进眼睛",
                        "tenant_id": "demo-farm",
                    },
                )
                assert response.status_code == 200
                result = response.json()
                assert result["intent"] == "safety_incident"
                assert result["risk"]["level"] == "critical"
                assert result["case"]["priority"] == "urgent"
                assert "急救" in " ".join(result["next_steps"])

    asyncio.run(scenario())


def test_trial_observation_is_audited_and_linked_to_trial(tmp_path) -> None:
    async def scenario():
        app = create_app(settings_for(tmp_path))
        async with app.router.lifespan_context(app):
            async with await client_for(app) as client:
                response = await client.post(
                    "/api/v1/agri/trials/TRIAL-RICE-26-01/observations",
                    json={
                        "tenant_id": "demo-farm",
                        "plot_id": "PLOT-A2",
                        "observed_at": "2026-06-18T09:30:00+08:00",
                        "metric": "leaf_injury_pct",
                        "value": 4.5,
                        "unit": "%",
                        "note": "第七天观察，样例记录",
                    },
                )
                assert response.status_code == 201
                item = response.json()
                assert item["trial_id"] == "TRIAL-RICE-26-01"
                assert item["value"] == 4.5
                audit = await client.get("/api/v1/audit?limit=10")
                assert any(
                    x["action"] == "trial.observation.created" for x in audit.json()["items"]
                )

    asyncio.run(scenario())
