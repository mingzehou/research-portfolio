from xiaoman.domain.agriculture import classify_intent, detect_risk, extract_identifiers


def test_classifies_practical_agriculture_support_scenarios() -> None:
    assert classify_intent("播种机 MAQ-001 下种不匀，想预约检修") == "machine_service"
    assert classify_intent("登记证号 DEMO-REG-PL-001 的标签适用哪些作物") == "pesticide_label"
    assert classify_intent("TRIAL-RICE-26-01 的小区观察记录补录") == "trial_record"
    assert classify_intent("喷雾机备件 PRT-FLT-001 还有库存吗") == "parts_sales"


def test_safety_events_take_priority_over_general_intent() -> None:
    risk = detect_risk("打药后头晕恶心，药液溅进眼睛")

    assert risk.level == "critical"
    assert risk.code == "pesticide_exposure"
    assert classify_intent("药液溅进眼睛，帮我查产品标签") == "safety_incident"


def test_extracts_only_explicit_demo_identifiers() -> None:
    identifiers = extract_identifiers(
        "设备 MAQ-001，登记样例 DEMO-REG-PL-001，试验 TRIAL-RICE-26-01"
    )

    assert identifiers == {
        "equipment_id": "MAQ-001",
        "registration_id": "DEMO-REG-PL-001",
        "trial_id": "TRIAL-RICE-26-01",
    }


def test_routes_safety_relevant_machine_faults_and_quality_complaints() -> None:
    assert detect_risk("发动机温度偏高，请尽快检修").level == "high"
    assert detect_risk("液压管裂开，油喷出来了").level == "high"
    assert classify_intent("农药瓶盖漏液，帮我登记质量投诉") == "product_complaint"
    assert classify_intent("TRIAL-RICE-26-01 今天叶片观察记录补录") == "trial_record"


def test_agriculture_input_redaction_preserves_field_and_trial_language() -> None:
    from xiaoman.agent.agriculture import sanitize_agriculture_input

    assert "小区观察记录" in sanitize_agriculture_input("TRIAL-RICE-26-01 的小区观察记录")
    assert "13812345678" not in sanitize_agriculture_input("联系人 13812345678")


def test_domain_skill_exposes_versioned_checklist_and_review_state() -> None:
    from xiaoman.domain.skills import resolve_skill

    result = resolve_skill("pesticide_label", "low", ["当前核准标签"])
    assert result["name"] == "pesticide_label_verification"
    assert result["version"] == "1.0.0"
    assert result["execution"] == "completed"
    assert result["missing_fields"] == ["当前核准标签"]


def test_routes_five_common_followup_skills() -> None:
    assert classify_intent("MAQ-001 628 小时了，帮我查下次保养计划") == "maintenance_planning"
    assert classify_intent("MAQ-001 申请三包保修，维修记录怎么整理") == "warranty_intake"
    assert (
        classify_intent("植保机喷头校准：单喷头流量 1.2 L/min，速度 6 km/h，间距 0.5 m")
        == "sprayer_calibration"
    )
    assert classify_intent("查一下批次 L2026-071 的销售去向") == "batch_traceability"
    assert classify_intent("SO-DEMO-260618-014 这批喷头要申请退货") == "sales_return"


def test_extracts_batch_identifier_and_calculates_sprayer_rate() -> None:
    from xiaoman.domain.agriculture import calculate_spray_rate, extract_identifiers

    assert extract_identifiers("追溯批次 L2026-071") == {"batch_id": "L2026-071"}
    result = calculate_spray_rate(1.2, 6.0, 0.5, target_rate_l_ha=250.0)
    assert result["rate_l_ha"] == 240.0
    assert result["deviation_percent"] == -4.0
    assert result["status"] == "within_target"


def test_sprayer_calculation_rejects_non_positive_inputs() -> None:
    import pytest

    from xiaoman.domain.agriculture import calculate_spray_rate

    with pytest.raises(ValueError, match="must_be_positive"):
        calculate_spray_rate(1.2, 0, 0.5)


def test_public_knowledge_includes_traceable_sprayer_calibration_method() -> None:
    from xiaoman.agriculture_data import public_reference_documents

    document = next(
        item for item in public_reference_documents() if item["id"] == "kb-agri-sprayer-calibration"
    )
    assert "600" in document["content"]
    assert document["metadata"]["source_url"].startswith("https://")
