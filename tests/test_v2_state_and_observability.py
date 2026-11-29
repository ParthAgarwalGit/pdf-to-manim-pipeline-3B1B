"""Durable state, budget, cache, and redaction tests."""

import threading

import pytest

from src.pipeline_v2.observability import RunArtifacts
from src.pipeline_v2.state import BudgetExceeded, RunStore


def test_atomic_budget_reservations_never_overcommit(tmp_path):
    store = RunStore(tmp_path / "run.db", 1.0)
    successes = []
    barrier = threading.Barrier(10)

    def reserve(index):
        barrier.wait()
        try:
            store.reserve_call(
                f"call-{index}", task_id=f"task-{index}", scene_id=None,
                stage="test", provider="google", model="gemini", amount_usd=0.2,
            )
            successes.append(index)
        except BudgetExceeded:
            pass

    threads = [threading.Thread(target=reserve, args=(index,)) for index in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(successes) == 5
    assert store.total_cost() == pytest.approx(1.0)
    store.close()


def test_task_and_response_cache_round_trip(tmp_path):
    store = RunStore(tmp_path / "run.db", 1.0)
    store.upsert_task("task", "stage", None, "hash", ["upstream"])
    assert store.task_output("task", "hash") is None
    store.start_task("task")
    store.finish_task("task", {"answer": 42}, 10.0)
    assert store.task_output("task", "hash") == {"answer": 42}
    assert store.task_rows()[0]["dependencies_json"] == '["upstream"]'
    store.cache_put("key", {"text": "cached"})
    assert store.cache_get("key") == {"text": "cached"}
    store.close()


def test_running_tasks_become_interrupted_and_remain_resumable(tmp_path):
    store = RunStore(tmp_path / "run.db", 1.0)
    store.upsert_task("render", "preview", "scene_001", "hash", ["code"])
    store.start_task("render")
    store.interrupt_running()
    row = store.task_rows()[0]
    assert row["status"] == "INTERRUPTED"
    assert store.task_output("render", "hash") is None
    assert store.start_task("render") == 2
    store.close()


def test_scene_retry_invalidates_generated_work_but_preserves_tts(tmp_path):
    store = RunStore(tmp_path / "run.db", 1.0)
    for task_id, stage in (
        ("tts-scene_001", "tts"),
        ("code-scene_001", "code_generation"),
        ("preview-scene_001-00", "preview"),
    ):
        store.upsert_task(task_id, stage, "scene_001", "hash")
        store.start_task(task_id)
        store.finish_task(task_id, {"task": task_id}, 1.0)
    store.upsert_task("final-compose", "composition", None, "hash")
    store.start_task("final-compose")
    store.finish_task("final-compose", "final.mp4", 1.0)

    attempts = store.prepare_scene_retry(["scene_001"])
    rows = {row["task_id"]: row for row in store.task_rows()}

    assert attempts == {"scene_001": 1}
    assert rows["tts-scene_001"]["status"] == "SUCCEEDED"
    assert store.successful_task_output("tts-scene_001") == {"task": "tts-scene_001"}
    assert rows["code-scene_001"]["status"] == "PENDING"
    assert rows["preview-scene_001-00"]["status"] == "PENDING"
    assert rows["final-compose"]["status"] == "PENDING"
    assert store.prepare_scene_retry(["scene_001"]) == {"scene_001": 2}
    store.close()


def test_full_artifacts_redact_secrets(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-super-secret-value")
    artifacts = RunArtifacts(tmp_path, "run")
    artifacts.event("test", message="Authorization: Bearer sk-super-secret-value")
    artifacts.record_provider_call(
        stage="lesson", call_id="call", scene_id=None,
        request={"api_key": "sk-super-secret-value", "prompt": "hello"},
        response={"text": "token=sk-super-secret-value"},
    )
    all_text = "\n".join(path.read_text(encoding="utf-8") for path in tmp_path.rglob("*") if path.is_file())
    assert "sk-super-secret-value" not in all_text
    assert "[REDACTED]" in all_text


def test_presenter_hold_binds_only_optional_polish(tmp_path):
    store = RunStore(tmp_path / "run.db", 10.0)

    def reserve(call_id, stage, amount, task_id="task"):
        store.reserve_call(call_id, task_id=task_id, scene_id=None, stage=stage,
                           provider="google", model="m", amount_usd=amount)

    reserve("code", "code_generation", 4.0)
    store.set_presenter_hold(5.0)
    # Visual QA, repairs and redesigns may not touch the $5 kept back...
    for stage, task_id in (("visual_qa", "task"), ("vision_repair", "task"),
                           ("code_generation", "code-scene_01-redesign")):
        with pytest.raises(BudgetExceeded, match=r"\$5.00 is kept for the presenter"):
            reserve(f"{stage}-{task_id}", stage, 1.5, task_id)
    reserve("qa-small", "visual_qa", 1.0)
    # ...but required work and the presenter itself may.
    reserve("tts", "tts", 1.5)
    assert store.unspent_presenter_hold() == pytest.approx(5.0)
    reserve("presenter-1", "presenter", 2.0)
    assert store.unspent_presenter_hold() == pytest.approx(3.0)
    store.settle_call("presenter-1", actual_usd=1.0, input_units=0, output_units=0, exact=False)
    assert store.unspent_presenter_hold() == pytest.approx(4.0)
    with pytest.raises(BudgetExceeded):
        reserve("qa-late", "visual_qa", 0.6)  # 4 + 1 + 1.5 + 1 + 4 held = 11.5
    store.set_presenter_hold(0.0)
    reserve("qa-after", "visual_qa", 0.6)
    store.close()
