import pytest

from repo_ready.d28b_dep_graph_044 import (
    BuildPlan,
    DependencyCycleError,
    build_layers,
    find_cycle,
    normalize_dependency_map,
    plan_build,
    topological_sort,
)


# --- normalize_dependency_map -------------------------------------------------


def test_normalize_adds_dependency_only_nodes_and_sorts_keys():
    result = normalize_dependency_map({"b": ["c"], "a": ("b",)})
    assert list(result) == ["a", "b", "c"]
    assert result == {"a": ("b",), "b": ("c",), "c": ()}


def test_normalize_empty_map_returns_empty_dict():
    assert normalize_dependency_map({}) == {}


def test_normalize_accepts_any_iterable_of_targets():
    result = normalize_dependency_map({"a": iter(["b"]), "b": set()})
    assert result == {"a": ("b",), "b": ()}


def test_normalize_does_not_mutate_input():
    source = {"a": ["b"]}
    normalize_dependency_map(source)
    assert source == {"a": ["b"]}


@pytest.mark.parametrize("bad", [None, [], "a", 3])
def test_normalize_rejects_non_mapping(bad):
    with pytest.raises(TypeError, match="Mapping"):
        normalize_dependency_map(bad)


@pytest.mark.parametrize("bad_name", [None, 1, b"a"])
def test_normalize_rejects_non_str_package_name(bad_name):
    with pytest.raises(TypeError, match="package name"):
        normalize_dependency_map({bad_name: []})


@pytest.mark.parametrize("bad_name", ["", "  ", " a", "a "])
def test_normalize_rejects_empty_or_padded_package_name(bad_name):
    with pytest.raises(ValueError, match="non-empty"):
        normalize_dependency_map({bad_name: []})


@pytest.mark.parametrize("bad_targets", [None, 5, "ab", b"ab"])
def test_normalize_rejects_non_iterable_or_string_targets(bad_targets):
    with pytest.raises(TypeError, match="iterable of str"):
        normalize_dependency_map({"a": bad_targets})


def test_normalize_rejects_non_str_dependency():
    with pytest.raises(TypeError, match="dependency of 'a'"):
        normalize_dependency_map({"a": [1]})


@pytest.mark.parametrize("bad_target", ["", " b", "b "])
def test_normalize_rejects_empty_or_padded_dependency(bad_target):
    with pytest.raises(ValueError, match="dependency of 'a'"):
        normalize_dependency_map({"a": [bad_target]})


def test_normalize_rejects_duplicate_dependency():
    with pytest.raises(ValueError, match="duplicate dependency for 'a'"):
        normalize_dependency_map({"a": ["b", "b"]})


# --- find_cycle ----------------------------------------------------------------


def test_find_cycle_none_for_acyclic_map():
    assert find_cycle({"a": ["b"], "b": ["c"], "c": []}) is None


def test_find_cycle_none_for_empty_map():
    assert find_cycle({}) is None


def test_find_cycle_detects_self_loop():
    assert find_cycle({"a": ["a"]}) == ("a", "a")


def test_find_cycle_detects_two_node_cycle():
    assert find_cycle({"a": ["b"], "b": ["a"]}) == ("a", "b", "a")


def test_find_cycle_reports_only_the_cycle_not_the_tail():
    deps = {"root": ["x"], "x": ["y"], "y": ["z"], "z": ["y"]}
    assert find_cycle(deps) == ("y", "z", "y")


def test_find_cycle_is_deterministic_regardless_of_insertion_order():
    first = find_cycle({"c": ["a"], "a": ["b"], "b": ["c"]})
    second = find_cycle({"b": ["c"], "c": ["a"], "a": ["b"]})
    assert first == second == ("a", "b", "c", "a")


def test_find_cycle_handles_long_chain_without_recursion_error():
    names = [f"p{i:05d}" for i in range(5000)]
    deps = {names[i]: [names[i + 1]] for i in range(len(names) - 1)}
    assert find_cycle(deps) is None
    deps[names[-1]] = [names[0]]
    cycle = find_cycle(deps)
    assert cycle is not None
    assert cycle[0] == cycle[-1] == names[0]
    assert len(cycle) == len(names) + 1


def test_find_cycle_validates_input():
    with pytest.raises(TypeError):
        find_cycle(None)


# --- build_layers ----------------------------------------------------------------


def test_build_layers_empty_map_gives_no_layers():
    assert build_layers({}) == ()


def test_build_layers_single_package_without_deps():
    assert build_layers({"solo": []}) == (("solo",),)


def test_build_layers_groups_independent_packages_and_sorts_them():
    deps = {"app": ["lib", "util"], "lib": ["core"], "util": ["core"], "core": [], "docs": []}
    assert build_layers(deps) == (
        ("core", "docs"),
        ("lib", "util"),
        ("app",),
    )


def test_build_layers_places_package_after_all_dependencies():
    deps = {"a": ["b", "c"], "b": ["d"], "c": [], "d": ["c"]}
    layers = build_layers(deps)
    position = {name: index for index, layer in enumerate(layers) for name in layer}
    for name, targets in normalize_dependency_map(deps).items():
        for target in targets:
            assert position[target] < position[name]


def test_build_layers_dependency_only_node_is_in_first_layer():
    assert build_layers({"a": ["ext"]}) == (("ext",), ("a",))


def test_build_layers_are_deterministic():
    deps = {"z": ["m"], "y": ["m"], "m": [], "x": []}
    assert build_layers(deps) == build_layers(dict(reversed(list(deps.items()))))


def test_build_layers_raises_on_cycle_with_cycle_attribute():
    with pytest.raises(DependencyCycleError) as excinfo:
        build_layers({"root": [], "a": ["b"], "b": ["a"]})
    assert excinfo.value.cycle == ("a", "b", "a")
    assert "a -> b -> a" in str(excinfo.value)


def test_build_layers_raises_on_self_loop():
    with pytest.raises(DependencyCycleError) as excinfo:
        build_layers({"a": ["a"]})
    assert excinfo.value.cycle == ("a", "a")


def test_dependency_cycle_error_is_value_error():
    assert issubclass(DependencyCycleError, ValueError)


def test_build_layers_propagates_validation_errors():
    with pytest.raises(TypeError):
        build_layers({"a": None})
    with pytest.raises(ValueError):
        build_layers({"a": ["a", "a"]})


# --- plan_build / topological_sort ---------------------------------------------


def test_plan_build_returns_frozen_build_plan():
    plan = plan_build({"app": ["lib"], "lib": []})
    assert isinstance(plan, BuildPlan)
    assert plan.layers == (("lib",), ("app",))
    assert plan.order == ("lib", "app")
    with pytest.raises(AttributeError):
        plan.layers = ()  # type: ignore[misc]


def test_plan_build_empty_map():
    plan = plan_build({})
    assert plan.layers == ()
    assert plan.order == ()


def test_plan_build_raises_on_cycle():
    with pytest.raises(DependencyCycleError):
        plan_build({"a": ["b"], "b": ["a"]})


def test_topological_sort_returns_dependencies_first():
    deps = {"app": ["lib", "util"], "lib": ["core"], "util": ["core"], "core": []}
    order = topological_sort(deps)
    assert order == ("core", "lib", "util", "app")


def test_topological_sort_returns_tuple_and_empty_for_empty_map():
    assert topological_sort({}) == ()
    assert isinstance(topological_sort({"a": []}), tuple)


def test_topological_sort_raises_on_cycle():
    with pytest.raises(DependencyCycleError) as excinfo:
        topological_sort({"x": ["y"], "y": ["x"]})
    assert excinfo.value.cycle == ("x", "y", "x")


def test_topological_sort_includes_every_package_once():
    deps = {"a": ["b", "c"], "b": ["c"], "c": ["ext"]}
    order = topological_sort(deps)
    assert sorted(order) == ["a", "b", "c", "ext"]
    assert len(set(order)) == len(order)
