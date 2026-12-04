from xiaoman.agent.guardrails import validate_suggestion


def test_blocks_model_made_refund_promises_and_returns_safe_copy() -> None:
    result = validate_suggestion(
        "我保证马上给您退款 500 元，您放心。",
        allowed_citations=["[kb:return-7d]"],
    )
    assert result.blocked
    assert "人工核实" in result.text
    assert "500 元" not in result.text


def test_removes_unknown_citations_and_masks_phone_numbers() -> None:
    result = validate_suggestion(
        "我先帮您核实，电话 13812345678。依据 [kb:fake-999] 和 [kb:return-7d]。",
        allowed_citations=["[kb:return-7d]"],
    )
    assert not result.blocked
    assert "138****5678" in result.text
    assert "fake-999" not in result.text
    assert "[kb:return-7d]" in result.text


def test_empty_or_untrusted_output_is_replaced_with_grounded_fallback() -> None:
    result = validate_suggestion("", allowed_citations=[])
    assert result.blocked
    assert "查证信息不足" in result.text


def test_order_citations_are_also_allow_listed() -> None:
    result = validate_suggestion(
        "照片 [order:fake] 和凭证 [order:ev-1] 已收到。",
        allowed_citations=["[order:ev-1]"],
    )
    assert "[order:fake]" not in result.text
    assert "[order:ev-1]" in result.text
