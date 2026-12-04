from xiaoman.agent.memory import build_memory


def test_memory_keeps_recent_turns_and_pins_order_identifiers_under_budget() -> None:
    messages = [
        {"role": "user", "content": "之前我问过尺码，订单 TM202611230001 是这次的订单。"},
        {"role": "assistant", "content": "我记录了订单号。"},
        {"role": "user", "content": "后来收到商品时发现破损，请按照片核实。"},
    ]
    memory = build_memory(messages, max_chars=300)
    assert "TM202611230001" in memory.summary
    assert memory.recent_messages[-1]["content"].endswith("请按照片核实。")
    assert memory.total_chars <= 300


def test_memory_never_invents_facts_for_an_empty_conversation() -> None:
    memory = build_memory([], max_chars=100)
    assert memory.summary == ""
    assert memory.recent_messages == []
