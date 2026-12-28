import dataclasses

import pytest

from repo_ready.d28d_dag_exec_050 import (
    DagError,
    Schedule,
    TaskResult,
    TaskSpec,
    schedule_dag,
    tasks_from_records,
)


def diamond() -> list[TaskSpec]:
    return [
        TaskSpec("d", ("c", "b")),
        TaskSpec("c", ("a",)),
        TaskSpec("b", ("a",)),
        TaskSpec("a"),
    ]


def test_diamond_rounds_and_results() -> None:
    schedule = schedule_dag(diamond(), max_concurrency=2)
    assert schedule.rounds == (("a",), ("b", "c"), ("d",))
    assert [(r.task_id, r.status, r.round_index) for r in schedule.results] == [
        ("a", "succeeded", 0),
        ("b", "succeeded", 1),
        ("c", "succeeded", 1),
        ("d", "succeeded", 2),
    ]
    assert schedule.ok


@pytest.mark.parametrize(
    ("limit", "rounds"),
    [
        (1, (("a",), ("b",), ("c",))),
        (2, (("a", "b"), ("c",))),
        (3, (("a", "b", "c"),)),
        (100, (("a", "b", "c"),)),
    ],
)
def test_concurrency_limit(limit, rounds) -> None:
    tasks = [TaskSpec("c"), TaskSpec("a"), TaskSpec("b")]
    assert schedule_dag(tasks, max_concurrency=limit).rounds == rounds


def test_newly_ready_task_is_ordered_by_id() -> None:
    tasks = [TaskSpec("b"), TaskSpec("c"), TaskSpec("a", ("b",))]
    assert schedule_dag(tasks, max_concurrency=1).rounds == (("b",), ("a",), ("c",))


def test_input_order_does_not_matter() -> None:
    assert schedule_dag(diamond(), max_concurrency=1, failed=["b"]) == schedule_dag(
        diamond()[::-1], max_concurrency=1, failed={"b"}
    )


def test_failure_skips_transitive_dependents_only() -> None:
    tasks = diamond() + [TaskSpec("e", ("d",)), TaskSpec("z")]
    schedule = schedule_dag(tasks, max_concurrency=1, failed=["b"])
    assert schedule.rounds == (("a",), ("b",), ("c",), ("z",))
    results = {r.task_id: r for r in schedule.results}
    assert results["b"].status == "failed"
    assert results["c"].status == "succeeded"
    assert results["d"] == TaskResult("d", "skipped", None, ("b",))
    assert results["e"] == TaskResult("e", "skipped", None, ("b",))
    assert results["z"].status == "succeeded"
    assert not schedule.ok


def test_all_failed_ancestors_recorded_and_blocked_failure_is_skipped() -> None:
    schedule = schedule_dag(diamond(), max_concurrency=2, failed=["c", "b", "d"])
    assert schedule.results[-1] == TaskResult("d", "skipped", None, ("b", "c"))


def test_empty_dag() -> None:
    schedule = schedule_dag([], max_concurrency=1)
    assert schedule == Schedule((), ())
    assert schedule.ok


def test_long_chain_does_not_recurse() -> None:
    tasks = [TaskSpec("t0")] + [TaskSpec(f"t{i}", (f"t{i - 1}",)) for i in range(1, 3000)]
    schedule = schedule_dag(tasks, max_concurrency=1, failed=["t0"])
    assert schedule.rounds == (("t0",),)
    assert sum(r.status == "skipped" for r in schedule.results) == 2999


def test_dataclasses_are_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        TaskSpec("a").task_id = "b"  # type: ignore[misc]


def test_records() -> None:
    records = [{"task_id": "a"}, {"task_id": "b", "dependencies": ["a"]}]
    assert tasks_from_records(records) == (TaskSpec("a"), TaskSpec("b", ("a",)))
    assert tasks_from_records([]) == ()


@pytest.mark.parametrize(
    "records",
    [
        None,
        {},
        "",
        [None],
        [{}],
        [{"task_id": "a", "deps": []}],
        [{"task_id": ""}],
        [{"task_id": "a", "dependencies": None}],
        [{"task_id": "a", "dependencies": "b"}],
    ],
)
def test_malformed_records(records) -> None:
    with pytest.raises(DagError):
        tasks_from_records(records)


@pytest.mark.parametrize(
    ("task_id", "dependencies"),
    [
        ("", ()),
        (" a", ()),
        ("a ", ()),
        (1, ()),
        ("a", {"b"}),
        ("a", ("",)),
        ("a", (1,)),
        ("a", ("b", "b")),
        ("a", ("a",)),
    ],
)
def test_invalid_task(task_id, dependencies) -> None:
    with pytest.raises(DagError):
        TaskSpec(task_id, dependencies)


@pytest.mark.parametrize("limit", [0, -1, True, 1.0, "1", None])
def test_invalid_concurrency(limit) -> None:
    with pytest.raises(DagError, match="max_concurrency"):
        schedule_dag([], max_concurrency=limit)


@pytest.mark.parametrize(
    ("tasks", "message"),
    [
        (None, "list or tuple"),
        ("", "list or tuple"),
        (["a"], "expected TaskSpec"),
        ([TaskSpec("a"), TaskSpec("a")], "duplicate task id"),
        ([TaskSpec("a", ("x",))], "unknown dependency"),
        ([TaskSpec("a", ("b",)), TaskSpec("b", ("a",))], "cycle"),
    ],
)
def test_invalid_graph(tasks, message) -> None:
    with pytest.raises(DagError, match=message):
        schedule_dag(tasks, max_concurrency=1)


@pytest.mark.parametrize("failed", [None, "a", [1], [""], ["x"], ["a", "a"]])
def test_invalid_failed(failed) -> None:
    with pytest.raises(DagError):
        schedule_dag([TaskSpec("a")], max_concurrency=1, failed=failed)
