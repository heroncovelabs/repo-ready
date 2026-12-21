"""Deterministic unit tests for the swarm task graph cycle validator.

Fixtures describe a Graded delivery that touches the public repo and the
private repo; no personal names, model names or provider names appear here.
"""

from __future__ import annotations

import pytest

from repo_ready.swarm_utils_dag_cycle_validator import (
    DagValidation,
    DagValidationError,
    find_cycles,
    topological_order,
    validate_dag,
)


def test_clean_graph_is_acyclic() -> None:
    graph = {
        "lint": [],
        "unit-tests": ["lint"],
        "public-repo-docs": ["lint"],
        "graded-gate": ["unit-tests", "public-repo-docs"],
    }
    result = validate_dag(graph)

    assert result.is_acyclic is True
    assert result.is_valid is True
    assert result.cycles == ()
    assert result.unknown_dependencies == ()
    assert result.self_dependencies == ()
    assert result.task_count == 4
    assert result.edge_count == 4
    assert result.topological_order == (
        "lint",
        "public-repo-docs",
        "unit-tests",
        "graded-gate",
    )
    assert result.describe() == "task graph is acyclic: 4 task(s), 4 dependency edge(s)"


def test_empty_graph_is_acyclic() -> None:
    result = validate_dag({})

    assert result.is_acyclic is True
    assert result.task_count == 0
    assert result.edge_count == 0
    assert result.topological_order == ()


def test_single_task_without_dependencies() -> None:
    result = validate_dag({"graded-gate": []})

    assert result.is_acyclic is True
    assert result.topological_order == ("graded-gate",)


def test_two_task_cycle_reports_exact_path() -> None:
    graph = {"public-repo-build": ["private-repo-build"], "private-repo-build": ["public-repo-build"]}
    result = validate_dag(graph)

    assert result.is_acyclic is False
    assert result.cycles == (("private-repo-build", "public-repo-build", "private-repo-build"),)
    assert result.topological_order == ()
    assert result.describe().splitlines()[-1] == (
        "  cycle: private-repo-build -> public-repo-build -> private-repo-build"
    )


def test_three_task_cycle_reports_exact_path() -> None:
    graph = {
        "a": ["b"],
        "b": ["c"],
        "c": ["a"],
    }
    result = validate_dag(graph)

    assert result.is_acyclic is False
    assert result.cycles == (("a", "b", "c", "a"),)


def test_cycle_path_is_canonical_regardless_of_input_order() -> None:
    forward = {"a": ["b"], "b": ["c"], "c": ["a"]}
    backward = {"c": ["a"], "b": ["c"], "a": ["b"]}

    assert find_cycles(forward) == find_cycles(backward) == (("a", "b", "c", "a"),)


def test_cycle_path_starts_at_smallest_member() -> None:
    graph = {"zulu": ["alpha"], "alpha": ["mike"], "mike": ["zulu"]}

    assert find_cycles(graph) == (("alpha", "mike", "zulu", "alpha"),)


def test_self_dependency_is_reported() -> None:
    result = validate_dag({"graded-gate": ["graded-gate"]})

    assert result.is_acyclic is False
    assert result.self_dependencies == ("graded-gate",)
    assert result.cycles == (("graded-gate", "graded-gate"),)
    assert "  self dependency: graded-gate -> graded-gate" in result.describe().splitlines()


def test_unknown_dependency_is_reported() -> None:
    result = validate_dag({"graded-gate": ["missing-task"]})

    assert result.is_acyclic is False
    assert result.unknown_dependencies == (("graded-gate", "missing-task"),)
    assert result.cycles == ()
    assert result.topological_order == ()
    assert result.has_unknown_dependencies is True


def test_unknown_dependencies_are_sorted() -> None:
    result = validate_dag({"b": ["z", "y"], "a": ["x"]})

    assert result.unknown_dependencies == (
        ("a", "x"),
        ("b", "y"),
        ("b", "z"),
    )


def test_multiple_cycles_are_sorted_and_deduplicated() -> None:
    graph = {
        "a": ["b"],
        "b": ["a"],
        "c": ["d"],
        "d": ["c"],
        "e": [],
    }
    result = validate_dag(graph)

    assert result.is_acyclic is False
    assert result.cycles == (("a", "b", "a"), ("c", "d", "c"))
    assert result.task_count == 5


def test_cycle_with_extra_acyclic_edges() -> None:
    graph = {
        "lint": [],
        "a": ["lint", "b"],
        "b": ["c"],
        "c": ["a"],
    }
    result = validate_dag(graph)

    assert result.is_acyclic is False
    assert result.cycles == (("a", "b", "c", "a"),)


def test_duplicate_dependencies_are_collapsed() -> None:
    result = validate_dag({"graded-gate": ["lint", "lint", "lint"], "lint": []})

    assert result.is_acyclic is True
    assert result.edge_count == 1
    assert result.topological_order == ("lint", "graded-gate")


def test_dependency_order_does_not_change_result() -> None:
    first = validate_dag({"graded-gate": ["unit-tests", "lint"], "lint": [], "unit-tests": []})
    second = validate_dag({"unit-tests": [], "graded-gate": ["lint", "unit-tests"], "lint": []})

    assert first == second


def test_topological_order_is_dependency_first() -> None:
    graph = {
        "graded-gate": ["unit-tests", "lint"],
        "unit-tests": ["lint"],
        "lint": [],
    }
    order = topological_order(graph)

    assert order == ("lint", "unit-tests", "graded-gate")
    position = {task: index for index, task in enumerate(order)}
    for task, dependencies in graph.items():
        for dependency in dependencies:
            assert position[dependency] < position[task]


def test_topological_order_rejects_cycles() -> None:
    with pytest.raises(DagValidationError) as excinfo:
        topological_order({"a": ["b"], "b": ["a"]})

    assert "a -> b -> a" in str(excinfo.value)


def test_topological_order_rejects_unknown_dependency() -> None:
    with pytest.raises(DagValidationError) as excinfo:
        topological_order({"graded-gate": ["missing-task"]})

    assert "missing-task" in str(excinfo.value)


def test_deep_chain_does_not_hit_recursion_limit() -> None:
    depth = 5000
    graph = {f"task-{index:05d}": [f"task-{index - 1:05d}"] for index in range(1, depth)}
    graph["task-00000"] = []

    result = validate_dag(graph)

    assert result.is_acyclic is True
    assert result.task_count == depth
    assert result.topological_order[0] == "task-00000"
    assert result.topological_order[-1] == f"task-{depth - 1:05d}"


def test_deep_cycle_is_reported() -> None:
    depth = 2000
    graph = {f"task-{index:05d}": [f"task-{index + 1:05d}"] for index in range(depth - 1)}
    graph[f"task-{depth - 1:05d}"] = ["task-00000"]

    result = validate_dag(graph)

    assert result.is_acyclic is False
    assert len(result.cycles) == 1
    cycle = result.cycles[0]
    assert cycle[0] == cycle[-1] == "task-00000"
    assert len(cycle) == depth + 1


def test_to_dict_is_json_friendly() -> None:
    result = validate_dag({"a": ["b"], "b": ["a"]})

    assert result.to_dict() == {
        "cycles": [["a", "b", "a"]],
        "edge_count": 2,
        "is_acyclic": False,
        "self_dependencies": [],
        "task_count": 2,
        "topological_order": [],
        "unknown_dependencies": [],
    }


def test_validation_is_frozen() -> None:
    result = validate_dag({"lint": []})

    assert isinstance(result, DagValidation)
    with pytest.raises(Exception):
        result.is_acyclic = False  # type: ignore[misc]


@pytest.mark.parametrize("graph", [None, [], "graded-gate", 7])
def test_non_mapping_graph_is_rejected(graph: object) -> None:
    with pytest.raises(DagValidationError):
        validate_dag(graph)  # type: ignore[arg-type]


@pytest.mark.parametrize("task", ["", "   ", None, 3])
def test_invalid_task_id_is_rejected(task: object) -> None:
    with pytest.raises(DagValidationError):
        validate_dag({task: []})  # type: ignore[dict-item]


def test_string_dependency_collection_is_rejected() -> None:
    with pytest.raises(DagValidationError):
        validate_dag({"graded-gate": "lint"})


@pytest.mark.parametrize("dependency", ["", "  ", None, 5])
def test_invalid_dependency_is_rejected(dependency: object) -> None:
    with pytest.raises(DagValidationError):
        validate_dag({"graded-gate": [dependency]})  # type: ignore[list-item]


def test_non_iterable_dependencies_are_rejected() -> None:
    with pytest.raises(DagValidationError):
        validate_dag({"graded-gate": 3})  # type: ignore[dict-item]


def test_find_cycles_ignores_unknown_dependencies() -> None:
    assert find_cycles({"graded-gate": ["missing-task"]}) == ()


def test_find_cycles_accepts_any_iterable() -> None:
    graph = {"a": iter(["b"]), "b": ("a",)}

    assert find_cycles(graph) == (("a", "b", "a"),)


def test_public_and_private_repo_terminology_in_summary() -> None:
    result = validate_dag(
        {
            "public-repo-lint": [],
            "private-repo-lint": [],
            "graded-gate": ["public-repo-lint", "private-repo-lint"],
        }
    )

    assert result.is_acyclic is True
    assert result.topological_order == (
        "private-repo-lint",
        "public-repo-lint",
        "graded-gate",
    )
