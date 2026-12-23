from __future__ import annotations

import pytest

from repo_ready.dag_topological_sorter_c23p1 import CycleError, topological_sort


def test_empty_graph_returns_empty_list() -> None:
    assert topological_sort({}) == []


def test_single_node_without_dependencies() -> None:
    assert topological_sort({"a": []}) == ["a"]


def test_linear_chain_orders_prerequisites_first() -> None:
    graph = {"c": ["b"], "b": ["a"], "a": []}
    assert topological_sort(graph) == ["a", "b", "c"]


def test_prerequisites_without_their_own_entry_are_included() -> None:
    assert topological_sort({"app": ["lib", "util"]}) == ["lib", "util", "app"]


def test_ties_are_broken_lexicographically() -> None:
    graph = {"d": [], "b": [], "c": [], "a": []}
    assert topological_sort(graph) == ["a", "b", "c", "d"]


def test_lexicographic_tie_break_applies_among_ready_nodes_only() -> None:
    # "z" is ready immediately, "a" only after "m" is emitted.
    graph = {"a": ["m"], "m": [], "z": []}
    assert topological_sort(graph) == ["m", "a", "z"]


def test_diamond_graph() -> None:
    graph = {"top": ["left", "right"], "left": ["base"], "right": ["base"], "base": []}
    assert topological_sort(graph) == ["base", "left", "right", "top"]


def test_output_is_independent_of_insertion_order() -> None:
    forward = {"a": ["x"], "b": ["x"], "x": [], "y": []}
    backward = {"y": [], "x": [], "b": ["x"], "a": ["x"]}
    assert topological_sort(forward) == topological_sort(backward) == ["x", "a", "b", "y"]


def test_duplicate_prerequisites_are_ignored() -> None:
    assert topological_sort({"b": ["a", "a", "a"], "a": []}) == ["a", "b"]


def test_accepts_any_iterable_of_prerequisites() -> None:
    graph = {"c": (name for name in ("a", "b")), "a": [], "b": frozenset()}
    assert topological_sort(graph) == ["a", "b", "c"]


def test_empty_dependency_collection_is_allowed() -> None:
    assert topological_sort({"a": (), "b": set()}) == ["a", "b"]


def test_names_compare_by_code_point() -> None:
    graph = {"B": [], "a": [], "_": []}
    assert topological_sort(graph) == ["B", "_", "a"]


def test_result_is_a_list_of_the_input_names() -> None:
    result = topological_sort({"b": ["a"], "a": []})
    assert isinstance(result, list)
    assert all(isinstance(name, str) for name in result)


def test_input_mapping_is_not_mutated() -> None:
    graph = {"b": ["a"], "a": []}
    topological_sort(graph)
    assert graph == {"b": ["a"], "a": []}


def test_two_node_cycle_is_reported() -> None:
    with pytest.raises(CycleError) as info:
        topological_sort({"a": ["b"], "b": ["a"]})
    assert info.value.cycle == ("a", "b", "a")
    assert "a -> b -> a" in str(info.value)


def test_self_dependency_is_a_cycle() -> None:
    with pytest.raises(CycleError) as info:
        topological_sort({"a": ["a"]})
    assert info.value.cycle == ("a", "a")


def test_cycle_error_is_a_value_error() -> None:
    with pytest.raises(ValueError):
        topological_sort({"a": ["b"], "b": ["a"]})


def test_cycle_is_reported_even_with_acyclic_nodes_present() -> None:
    graph = {"root": ["a"], "a": ["b"], "b": ["c"], "c": ["b"], "free": []}
    with pytest.raises(CycleError) as info:
        topological_sort(graph)
    assert info.value.cycle == ("b", "c", "b")


def test_reported_cycle_is_a_real_path_through_dependencies() -> None:
    graph = {"a": ["b"], "b": ["c"], "c": ["d"], "d": ["b"]}
    with pytest.raises(CycleError) as info:
        topological_sort(graph)
    cycle = info.value.cycle
    assert cycle[0] == cycle[-1]
    for current, nxt in zip(cycle, cycle[1:]):
        assert nxt in graph[current]


def test_cycle_choice_is_deterministic_and_starts_at_smallest_node() -> None:
    graph = {"z": ["y"], "y": ["z"], "a": ["c"], "c": ["d"], "d": ["c"]}
    with pytest.raises(CycleError) as info:
        topological_sort(graph)
    assert info.value.cycle == ("c", "d", "c")


def test_cycle_follows_smallest_unprocessed_prerequisite() -> None:
    graph = {"a": ["q", "p"], "p": ["a"], "q": ["a"]}
    with pytest.raises(CycleError) as info:
        topological_sort(graph)
    assert info.value.cycle == ("a", "p", "a")


def test_cycle_error_exposes_cycle_as_tuple() -> None:
    err = CycleError(("x", "y", "x"))
    assert err.cycle == ("x", "y", "x")
    assert isinstance(err.cycle, tuple)


def test_graph_must_be_a_mapping() -> None:
    with pytest.raises(TypeError, match="graph must be a mapping"):
        topological_sort(None)  # type: ignore[arg-type]


def test_graph_as_list_of_pairs_is_rejected() -> None:
    with pytest.raises(TypeError, match="graph must be a mapping"):
        topological_sort([("a", [])])  # type: ignore[arg-type]


def test_non_string_node_name_is_rejected() -> None:
    with pytest.raises(TypeError, match="node names must be str"):
        topological_sort({1: []})  # type: ignore[dict-item]


def test_non_string_prerequisite_is_rejected() -> None:
    with pytest.raises(TypeError, match="node names must be str"):
        topological_sort({"a": [None]})  # type: ignore[list-item]


def test_empty_node_name_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        topological_sort({"": []})


def test_empty_prerequisite_name_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        topological_sort({"a": [""]})


def test_string_as_dependencies_is_rejected() -> None:
    with pytest.raises(TypeError, match="must be an iterable of node names"):
        topological_sort({"a": "b"})


def test_bytes_as_dependencies_is_rejected() -> None:
    with pytest.raises(TypeError, match="must be an iterable of node names"):
        topological_sort({"a": b"b"})  # type: ignore[dict-item]


def test_non_iterable_dependencies_are_rejected() -> None:
    with pytest.raises(TypeError, match="must be an iterable of node names"):
        topological_sort({"a": 5})  # type: ignore[dict-item]


def test_none_dependencies_are_rejected() -> None:
    with pytest.raises(TypeError, match="must be an iterable of node names"):
        topological_sort({"a": None})  # type: ignore[dict-item]


def test_bytes_node_name_is_rejected() -> None:
    with pytest.raises(TypeError, match="node names must be str"):
        topological_sort({b"a": []})  # type: ignore[dict-item]
