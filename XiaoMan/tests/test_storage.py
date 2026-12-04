from xiaoman.storage import Store


def test_store_persists_runs_events_and_redacts_secrets_from_trace(tmp_path) -> None:
    store = Store(tmp_path / "state.sqlite3")
    store.initialize()
    conversation = store.create_conversation("shop-a", "taobao", "cust-1")
    run = store.start_run(conversation["id"], "refund request")
    store.append_event(run["id"], "tool.completed", {"tool": "get_order", "token": "secret"})

    reopened = Store(tmp_path / "state.sqlite3")
    reopened.initialize()
    events = reopened.get_events(run["id"])
    assert events[0]["kind"] == "tool.completed"
    assert events[0]["payload"]["token"] == "[REDACTED]"


def test_document_search_is_tenant_scoped_and_feedback_is_audited(tmp_path) -> None:
    store = Store(tmp_path / "state.sqlite3")
    store.initialize()
    store.upsert_document("shop-a", "Return policy", "Seven days after delivery", "policy")
    store.upsert_document("shop-b", "Other policy", "Thirty days", "policy")
    assert len(store.list_documents(tenant_id="shop-a")) == 1
    store.record_feedback("run-1", "adopted", "edited wording")
    assert store.list_feedback()[0]["action"] == "adopted"
    assert store.list_audit_events()[-1]["action"] == "feedback.adopted"
