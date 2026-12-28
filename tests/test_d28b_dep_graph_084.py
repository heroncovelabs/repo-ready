from __future__ import annotations

import dataclasses
import itertools

import pytest

from repo_ready.d28b_dep_graph_084 import (
    BuildPlan,
    DependencyCycleError,
    build_layers,
    find_cycle,
    normalize_dependencies,
    plan_build,
    topological_sort,
)

DIAMOND = {"app": ["lib", "utils"], "lib": ["core"], "utils": ["core"]}


def test_empty_map_gives_empty_results() -> None:
    assert normalize_dependencies({}) == {}
    assert build_layers({}) == ()
    assert topological_sort({}) == ()
    assert find_cycle({}) is None
    assert plan_build({}) == BuildPlan(layers=())


def test_single_package_without_dependencies() -> None:
    assert build_layers({"solo": []}) == (("solo",),)
    assert topological_sort({"solo": ()}) == ("solo",)


def test_diamond_layers_and_order() -> None:
    assert build_layers(DIAMOND) == (("core",), ("lib", "utils"), ("app",))
    assert topological_sort(DIAMOND) == ("core", "lib", "utils", "app")


def test_dependency_only_packages_become_leaves() -> None:
    assert normalize_dependencies({"app": ["zlib", "abc"]}) == {
        "abc": (),
        "app": ("abc", "zlib"),
        "zlib": (),
    }
    assert build_layers({"app": ["zlib", "abc"]}) == (("abc", "zlib"), ("app",))


def test_duplicate_dependencies_are_collapsed() -> None:
    assert normalize_dependencies({"a": ["b", "b", "c", "b"]}) == {
        "a": ("b", "c"),
        "b": (),
        "c": (),
    }


def test_accepts_any_iterable_of_names() -> None:
    deps = {"a": iter(["b"]), "b": {"c"}, "c": (), "d": (name for name in ["a"])}
    assert topological_sort(deps) == ("c", "b", "a", "d")


def test_disconnected_components_are_interleaved_by_layer() -> None:
    deps = {"x": ["y"], "a": ["b"], "b": [], "y": []}
    assert build_layers(deps) == (("b", "y"), ("a", "x"))


def test_long_chain_one_package_per_layer() -> None:
    names = [f"p{i:03d}" for i in range(200)]
    deps = {names[i]: [names[i - 1]] for i in range(1, len(names))}
    assert topological_sort(deps) == tuple(names)
    assert len(build_layers(deps)) == 200


def test_result_independent_of_input_order() -> None:
    items = [("app", ["utils", "lib"]), ("lib", ["core"]), ("utils", ["core"]), ("core", [])]
    expected = plan_build(dict(items))
    for perm in itertools.permutations(items):
        shuffled = {name: list(reversed(deps)) for name, deps in perm}
        assert plan_build(shuffled) == expected


def test_order_respects_every_dependency() -> None:
    deps = {"e": ["d", "a"], "d": ["c", "b"], "c": ["a"], "b": ["a"], "f": []}
    order = topological_sort(deps)
    position = {name: i for i, name in enumerate(order)}
    for package, package_deps in deps.items():
        for dep in package_deps:
            assert position[dep] < position[package]


def test_build_plan_is_frozen_and_flattens_layers() -> None:
    plan = plan_build(DIAMOND)
    assert plan.order == ("core", "lib", "utils", "app")
    with pytest.raises(dataclasses.FrozenInstanceError):
        plan.layers = ()  # type: ignore[misc]


def test_input_is_not_mutated() -> None:
    deps = {"a": ["c", "b", "b"], "b": []}
    build_layers(deps)
    assert deps == {"a": ["c", "b", "b"], "b": []}


def test_find_cycle_none_for_acyclic_map() -> None:
    assert find_cycle(DIAMOND) is None


def test_self_dependency_is_a_cycle() -> None:
    assert find_cycle({"a": ["a"]}) == ("a",)
    with pytest.raises(DependencyCycleError) as info:
        build_layers({"a": ["a"]})
    assert info.value.cycle == ("a",)
    assert str(info.value) == "dependency cycle: a -> a"


def test_cycle_is_rotated_to_smallest_name() -> None:
    deps = {"c": ["a"], "a": ["b"], "b": ["c"], "root": ["c"]}
    assert find_cycle(deps) == ("a", "b", "c")
    with pytest.raises(DependencyCycleError) as info:
        topological_sort(deps)
    assert info.value.cycle == ("a", "b", "c")
    assert str(info.value) == "dependency cycle: a -> b -> c -> a"


def test_cycle_downstream_of_acyclic_part_is_found() -> None:
    deps = {"app": ["lib"], "lib": ["x"], "x": ["y"], "y": ["x"]}
    assert find_cycle(deps) == ("x", "y")
    with pytest.raises(DependencyCycleError):
        plan_build(deps)


def test_cycle_choice_is_deterministic() -> None:
    deps = {"a": ["b"], "b": ["a"], "m": ["n"], "n": ["m"]}
    assert find_cycle(deps) == ("a", "b")
    assert find_cycle(dict(reversed(list(deps.items())))) == ("a", "b")


def test_cycle_error_is_a_value_error() -> None:
    with pytest.raises(ValueError):
        build_layers({"a": ["b"], "b": ["a"]})


@pytest.mark.parametrize("bad", [None, [("a", [])], "a", 42])
def test_rejects_non_mapping(bad: object) -> None:
    with pytest.raises(TypeError, match="must be a mapping"):
        build_layers(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", ["lib", b"lib", None, 3])
def test_rejects_non_iterable_or_string_dependency_list(bad: object) -> None:
    with pytest.raises(TypeError, match="must be an iterable of str"):
        normalize_dependencies({"app": bad})  # type: ignore[dict-item]


@pytest.mark.parametrize("bad", [1, None, ("a",)])
def test_rejects_non_str_package_name(bad: object) -> None:
    with pytest.raises(TypeError, match="package name must be a str"):
        normalize_dependencies({bad: []})  # type: ignore[dict-item]


@pytest.mark.parametrize("bad", [1, None, b"lib"])
def test_rejects_non_str_dependency_name(bad: object) -> None:
    with pytest.raises(TypeError, match="dependency of 'app' must be a str"):
        normalize_dependencies({"app": ["ok", bad]})  # type: ignore[list-item]


@pytest.mark.parametrize("bad", ["", " ", " lib", "lib\n"])
def test_rejects_blank_or_padded_names(bad: str) -> None:
    with pytest.raises(ValueError, match="package name must be non-empty"):
        normalize_dependencies({bad: []})
    with pytest.raises(ValueError, match="dependency of 'app' must be non-empty"):
        normalize_dependencies({"app": [bad]})


def test_validation_runs_before_cycle_detection() -> None:
    with pytest.raises(TypeError):
        find_cycle({"a": ["a"], "b": [None]})  # type: ignore[list-item]
