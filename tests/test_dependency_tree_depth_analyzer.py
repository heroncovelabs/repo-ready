"""Tests for the dependency-tree depth analyzer.

The analyzer is a pure static function over an injected graph, so every case
is expressed as an in-memory mapping and nothing touches the file system.
"""

import dataclasses
import inspect
import json
import random
import unittest

import repo_ready.dependency_tree_depth_analyzer as module
from repo_ready.dependency_tree_depth_analyzer import (
    DependencyDepthReport,
    analyzeDependencyTreeDepth,
    analyze_dependency_tree_depth,
)


def analyze(graph, **kwargs):
    return analyzeDependencyTreeDepth(graph, **kwargs)


class TestPublicApi(unittest.TestCase):
    def test_exported_names(self) -> None:
        self.assertEqual(
            set(module.__all__),
            {
                "DependencyDepthReport",
                "analyzeDependencyTreeDepth",
                "analyze_dependency_tree_depth",
            },
        )

    def test_snake_alias_is_the_same_function(self) -> None:
        self.assertIs(analyze_dependency_tree_depth, analyzeDependencyTreeDepth)
        self.assertEqual(analyze_dependency_tree_depth({"a": []}), analyze({"a": []}))

    def test_signature_parameters(self) -> None:
        params = inspect.signature(analyzeDependencyTreeDepth).parameters
        self.assertEqual(list(params), ["graph", "roots"])
        self.assertEqual(params["roots"].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertIsNone(params["roots"].default)

    def test_report_fields(self) -> None:
        names = [field.name for field in dataclasses.fields(DependencyDepthReport)]
        self.assertEqual(
            names,
            [
                "nodes",
                "roots",
                "depths",
                "chains",
                "max_depth",
                "deepest_chain",
                "cycles",
            ],
        )

    def test_report_is_frozen(self) -> None:
        report = analyze({"a": []})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.max_depth = 99  # type: ignore[misc]


class TestEmptyAndTrivialGraphs(unittest.TestCase):
    def test_empty_graph(self) -> None:
        report = analyze({})
        self.assertEqual(report, DependencyDepthReport(
            nodes=(),
            roots=(),
            depths={},
            chains={},
            max_depth=0,
            deepest_chain=(),
            cycles=(),
        ))
        self.assertTrue(report.is_acyclic)
        self.assertIsNone(report.deepest_root)
        self.assertEqual(report.depth_by_root, {})
        self.assertEqual(report.deepest_chains, {})
        self.assertEqual(
            report.to_dict(),
            {
                "nodes": [],
                "roots": [],
                "depths": {},
                "chains": {},
                "max_depth": 0,
                "deepest_chain": [],
                "cycles": [],
                "is_acyclic": True,
            },
        )

    def test_single_package_without_dependencies(self) -> None:
        report = analyze({"solo": []})
        self.assertEqual(report.nodes, ("solo",))
        self.assertEqual(report.roots, ("solo",))
        self.assertEqual(report.depths, {"solo": 0})
        self.assertEqual(report.chains, {"solo": ("solo",)})
        self.assertEqual(report.max_depth, 0)
        self.assertEqual(report.deepest_chain, ("solo",))
        self.assertEqual(report.deepest_root, "solo")
        self.assertTrue(report.is_acyclic)

    def test_single_package_accepts_any_iterable_of_dependencies(self) -> None:
        self.assertEqual(analyze({"solo": ()}).chains, {"solo": ("solo",)})
        self.assertEqual(analyze({"solo": set()}).chains, {"solo": ("solo",)})
        self.assertEqual(analyze({"solo": iter([])}).chains, {"solo": ("solo",)})
        self.assertEqual(analyze({"solo": (name for name in [])}).chains, {"solo": ("solo",)})

    def test_key_only_dependency_mentions_become_leaf_packages(self) -> None:
        report = analyze({"app": ["lib", "core"]})
        self.assertEqual(report.nodes, ("app", "core", "lib"))
        self.assertEqual(report.roots, ("app",))
        self.assertEqual(report.chains, {"app": ("app", "core")})
        self.assertEqual(report.depths, {"app": 1})

    def test_isolated_nodes_are_roots_with_depth_zero(self) -> None:
        report = analyze({"a": [], "b": [], "c": []})
        self.assertEqual(report.roots, ("a", "b", "c"))
        self.assertEqual(report.depths, {"a": 0, "b": 0, "c": 0})
        self.assertEqual(report.chains, {"a": ("a",), "b": ("b",), "c": ("c",)})
        self.assertEqual(report.max_depth, 0)
        self.assertEqual(report.deepest_chain, ("a",))


class TestAcyclicHappyPaths(unittest.TestCase):
    def test_simple_chain(self) -> None:
        report = analyze({"app": ["service"], "service": ["db"], "db": []})
        self.assertEqual(report.roots, ("app",))
        self.assertEqual(report.depths, {"app": 2})
        self.assertEqual(report.chains, {"app": ("app", "service", "db")})
        self.assertEqual(report.max_depth, 2)
        self.assertEqual(report.deepest_chain, ("app", "service", "db"))
        self.assertEqual(report.deepest_root, "app")
        self.assertTrue(report.is_acyclic)
        self.assertEqual(report.cycles, ())

    def test_only_the_top_of_a_chain_is_a_root(self) -> None:
        report = analyze({"app": ["lib", "core"], "lib": ["core"], "core": []})
        self.assertEqual(report.roots, ("app",))
        self.assertEqual(report.depths, {"app": 2})
        self.assertEqual(report.chains, {"app": ("app", "lib", "core")})

    def test_longest_branch_wins(self) -> None:
        report = analyze({"app": ["short", "long"], "short": [], "long": ["tail"]})
        self.assertEqual(report.depths, {"app": 2})
        self.assertEqual(report.chains, {"app": ("app", "long", "tail")})

    def test_diamond_ties_are_broken_lexicographically(self) -> None:
        graph = {
            "app": ["right", "left"],
            "left": ["base"],
            "right": ["base"],
            "base": [],
        }
        report = analyze(graph)
        self.assertEqual(report.depths, {"app": 2})
        self.assertEqual(report.chains, {"app": ("app", "left", "base")})

    def test_multiple_roots_are_reported_in_name_order(self) -> None:
        graph = {
            "web": ["shared"],
            "api": ["shared"],
            "shared": [],
        }
        report = analyze(graph)
        self.assertEqual(report.roots, ("api", "web"))
        self.assertEqual(list(report.depths), ["api", "web"])
        self.assertEqual(list(report.chains), ["api", "web"])
        self.assertEqual(report.depths, {"api": 1, "web": 1})
        self.assertEqual(report.chains, {"api": ("api", "shared"), "web": ("web", "shared")})
        self.assertEqual(report.max_depth, 1)
        self.assertEqual(report.deepest_chain, ("api", "shared"))
        self.assertEqual(report.deepest_root, "api")

    def test_deepest_chain_comes_from_the_deepest_root(self) -> None:
        graph = {
            "a_root": ["leaf"],
            "b_root": ["mid", "leaf"],
            "mid": ["leaf"],
            "leaf": [],
        }
        report = analyze(graph)
        self.assertEqual(report.roots, ("a_root", "b_root"))
        self.assertEqual(report.depths, {"a_root": 1, "b_root": 2})
        self.assertEqual(report.max_depth, 2)
        self.assertEqual(report.deepest_chain, ("b_root", "mid", "leaf"))
        self.assertEqual(report.deepest_root, "b_root")

    def test_ties_for_the_deepest_chain_prefer_the_first_root_name(self) -> None:
        graph = {
            "zeta": ["z_leaf"],
            "alpha": ["a_leaf"],
            "z_leaf": [],
            "a_leaf": [],
        }
        report = analyze(graph)
        self.assertEqual(report.max_depth, 1)
        self.assertEqual(report.deepest_chain, ("alpha", "a_leaf"))
        self.assertEqual(report.deepest_root, "alpha")

    def test_wide_layered_dag(self) -> None:
        # Three roots, four layers, all paths reach the shared bottom leaf.
        graph = {
            "r1": ["l1a", "l1b"],
            "r2": ["l1b", "l1c"],
            "r3": ["l1a"],
            "l1a": ["l2a", "l2b"],
            "l1b": ["l2b"],
            "l1c": ["l2a"],
            "l2a": ["bottom"],
            "l2b": ["bottom"],
            "bottom": [],
        }
        report = analyze(graph)
        self.assertEqual(report.roots, ("r1", "r2", "r3"))
        self.assertEqual(
            report.depths,
            {"r1": 3, "r2": 3, "r3": 3},
        )
        self.assertEqual(
            report.chains,
            {
                "r1": ("r1", "l1a", "l2a", "bottom"),
                "r2": ("r2", "l1b", "l2b", "bottom"),
                "r3": ("r3", "l1a", "l2a", "bottom"),
            },
        )
        self.assertEqual(report.max_depth, 3)
        self.assertEqual(report.deepest_chain, ("r1", "l1a", "l2a", "bottom"))

    def test_nodes_include_every_mentioned_package_sorted(self) -> None:
        report = analyze({"b": ["d"], "a": ["c", "d"], "c": [], "d": []})
        self.assertEqual(report.nodes, ("a", "b", "c", "d"))
        self.assertEqual(report.roots, ("a", "b"))

    def test_disconnected_components(self) -> None:
        graph = {
            "app": ["lib"],
            "lib": [],
            "tool": ["helper"],
            "helper": ["util"],
            "util": [],
            "lonely": [],
        }
        report = analyze(graph)
        self.assertEqual(report.roots, ("app", "lonely", "tool"))
        self.assertEqual(report.depths, {"app": 1, "lonely": 0, "tool": 2})
        self.assertEqual(
            report.chains,
            {
                "app": ("app", "lib"),
                "lonely": ("lonely",),
                "tool": ("tool", "helper", "util"),
            },
        )
        self.assertEqual(report.max_depth, 2)
        self.assertEqual(report.deepest_chain, ("tool", "helper", "util"))


class TestNormalization(unittest.TestCase):
    def test_duplicate_dependencies_collapse(self) -> None:
        report = analyze({"a": ["b", "b", "b"], "b": []})
        self.assertEqual(report.chains, {"a": ("a", "b")})
        self.assertEqual(report.depths, {"a": 1})

    def test_dependencies_accepted_as_sets_tuples_and_generators(self) -> None:
        graph = {
            "a": {"b", "c"},
            "b": (dep for dep in ["d"]),
            "c": iter(["d"]),
            "d": (),
        }
        report = analyze(graph)
        self.assertEqual(report.chains, {"a": ("a", "b", "d")})
        self.assertEqual(report.depths, {"a": 2})

    def test_result_does_not_depend_on_mapping_or_list_order(self) -> None:
        first = analyze(
            {
                "z": ["y", "x"],
                "y": ["w"],
                "x": ["w"],
                "w": [],
            }
        )
        second = analyze(
            {
                "w": [],
                "x": ["w"],
                "y": ["w"],
                "z": ["x", "y"],
            }
        )
        self.assertEqual(first, second)
        self.assertEqual(hash(first), hash(second))
        self.assertEqual(first.deepest_chain, ("z", "x", "w"))

    def test_repeated_calls_are_identical(self) -> None:
        graph = {"a": ["b", "c"], "b": ["d"], "c": ["d"], "d": []}
        first = analyze(graph)
        second = analyze(graph)
        self.assertEqual(first, second)
        self.assertEqual(first.to_dict(), second.to_dict())

    def test_package_names_are_used_verbatim(self) -> None:
        report = analyze({"pkg.sub": ["pkg.core"], "pkg.core": []})
        self.assertEqual(report.chains, {"pkg.sub": ("pkg.sub", "pkg.core")})

    def test_unicode_names_are_supported(self) -> None:
        report = analyze({"café": ["thé"], "thé": []})
        self.assertEqual(report.chains, {"café": ("café", "thé")})


class TestExplicitRoots(unittest.TestCase):
    def test_roots_restrict_the_report(self) -> None:
        graph = {"a": ["b"], "b": ["c"], "c": []}
        report = analyze(graph, roots=["b"])
        self.assertEqual(report.roots, ("b",))
        self.assertEqual(report.depths, {"b": 1})
        self.assertEqual(report.chains, {"b": ("b", "c")})
        self.assertEqual(report.max_depth, 1)
        self.assertEqual(report.deepest_chain, ("b", "c"))
        self.assertEqual(report.nodes, ("a", "b", "c"))

    def test_explicit_roots_are_sorted_and_deduplicated(self) -> None:
        graph = {"a": ["shared"], "b": ["shared"], "shared": []}
        report = analyze(graph, roots=("b", "a", "b"))
        self.assertEqual(report.roots, ("a", "b"))
        self.assertEqual(report.depths, {"a": 1, "b": 1})

    def test_explicit_roots_accept_dependency_only_packages(self) -> None:
        report = analyze({"app": ["lib"]}, roots=["lib"])
        self.assertEqual(report.depths, {"lib": 0})
        self.assertEqual(report.chains, {"lib": ("lib",)})

    def test_empty_explicit_roots_give_an_empty_report(self) -> None:
        report = analyze({"a": ["b"], "b": []}, roots=[])
        self.assertEqual(report.roots, ())
        self.assertEqual(report.depths, {})
        self.assertEqual(report.chains, {})
        self.assertEqual(report.max_depth, 0)
        self.assertEqual(report.deepest_chain, ())
        self.assertIsNone(report.deepest_root)
        self.assertEqual(report.nodes, ("a", "b"))

    def test_explicit_root_can_lie_inside_a_cycle(self) -> None:
        report = analyze({"a": ["b"], "b": ["a"]}, roots=["a"])
        self.assertEqual(report.roots, ("a",))
        self.assertEqual(report.chains, {"a": ("a", "b")})
        self.assertEqual(report.depths, {"a": 1})
        self.assertEqual(report.cycles, (("a", "b"),))

    def test_unknown_explicit_root_raises(self) -> None:
        with self.assertRaises(ValueError):
            analyze({"a": []}, roots=["missing"])

    def test_explicit_roots_validation(self) -> None:
        with self.assertRaises(TypeError):
            analyze({"a": []}, roots="a")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            analyze({"a": []}, roots=3)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            analyze({"a": []}, roots=[1])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            analyze({"a": []}, roots=[""])
        with self.assertRaises(ValueError):
            analyze({"a": []}, roots=["  "])


class TestCycles(unittest.TestCase):
    def test_two_package_cycle(self) -> None:
        report = analyze({"a": ["b"], "b": ["a"]})
        self.assertEqual(report.roots, ())
        self.assertEqual(report.depths, {})
        self.assertEqual(report.chains, {})
        self.assertEqual(report.max_depth, 0)
        self.assertEqual(report.deepest_chain, ())
        self.assertIsNone(report.deepest_root)
        self.assertEqual(report.cycles, (("a", "b"),))
        self.assertFalse(report.is_acyclic)
        self.assertEqual(report.nodes, ("a", "b"))

    def test_three_package_cycle_is_reported_sorted(self) -> None:
        report = analyze({"c": ["a"], "a": ["b"], "b": ["c"]})
        self.assertEqual(report.cycles, (("a", "b", "c"),))
        self.assertEqual(report.roots, ())
        self.assertFalse(report.is_acyclic)

    def test_root_reaching_a_cycle_walks_through_it_once(self) -> None:
        graph = {
            "root": ["a"],
            "a": ["b"],
            "b": ["a"],
        }
        report = analyze(graph)
        self.assertEqual(report.roots, ("root",))
        self.assertEqual(report.chains, {"root": ("root", "a", "b")})
        self.assertEqual(report.depths, {"root": 2})
        self.assertEqual(report.cycles, (("a", "b"),))
        self.assertFalse(report.is_acyclic)
        self.assertEqual(report.max_depth, 2)
        self.assertEqual(report.deepest_chain, ("root", "a", "b"))

    def test_cycle_with_exit_uses_the_exit(self) -> None:
        graph = {
            "root": ["a"],
            "a": ["b"],
            "b": ["a", "leaf"],
            "leaf": [],
        }
        report = analyze(graph)
        self.assertEqual(report.chains, {"root": ("root", "a", "b", "leaf")})
        self.assertEqual(report.depths, {"root": 3})
        self.assertEqual(report.cycles, (("a", "b"),))

    def test_cycle_chooses_the_longest_way_round(self) -> None:
        # root -> a -> b -> c -> a is a three-package loop; the simple chain
        # may use each of a, b and c once.
        graph = {
            "root": ["a"],
            "a": ["b"],
            "b": ["c"],
            "c": ["a"],
        }
        report = analyze(graph)
        self.assertEqual(report.chains, {"root": ("root", "a", "b", "c")})
        self.assertEqual(report.depths, {"root": 3})
        self.assertEqual(report.cycles, (("a", "b", "c"),))

    def test_self_dependency_is_a_one_name_cycle_and_keeps_depth_zero(self) -> None:
        report = analyze({"a": ["a"]})
        self.assertEqual(report.roots, ("a",))
        self.assertEqual(report.chains, {"a": ("a",)})
        self.assertEqual(report.depths, {"a": 0})
        self.assertEqual(report.max_depth, 0)
        self.assertEqual(report.cycles, (("a",),))
        self.assertFalse(report.is_acyclic)

    def test_self_dependency_does_not_lengthen_a_chain(self) -> None:
        graph = {"a": ["a", "b"], "b": ["a"]}
        report = analyze(graph, roots=["a"])
        self.assertEqual(report.chains, {"a": ("a", "b")})
        self.assertEqual(report.depths, {"a": 1})
        self.assertEqual(report.cycles, (("a", "b"),))

    def test_self_dependency_does_not_remove_a_root(self) -> None:
        graph = {"a": ["a"], "b": ["a"]}
        report = analyze(graph)
        self.assertEqual(report.roots, ("b",))
        self.assertEqual(report.chains, {"b": ("b", "a")})
        self.assertEqual(report.cycles, (("a",),))

    def test_multiple_cycles_are_sorted(self) -> None:
        graph = {
            "z1": ["z2"],
            "z2": ["z3"],
            "z3": ["z1"],
            "a1": ["a2"],
            "a2": ["a1"],
            "solo": ["solo"],
        }
        report = analyze(graph)
        self.assertEqual(report.cycles, (("a1", "a2"), ("solo",), ("z1", "z2", "z3")))
        # A package that only depends on itself is still a root.
        self.assertEqual(report.roots, ("solo",))
        self.assertEqual(report.chains, {"solo": ("solo",)})
        self.assertEqual(report.depths, {"solo": 0})

    def test_cycle_reachable_only_from_a_dependency_is_still_listed(self) -> None:
        graph = {
            "root": ["leaf"],
            "leaf": [],
            "x": ["y"],
            "y": ["x"],
        }
        report = analyze(graph)
        self.assertEqual(report.roots, ("root",))
        self.assertEqual(report.chains, {"root": ("root", "leaf")})
        self.assertEqual(report.cycles, (("x", "y"),))
        self.assertFalse(report.is_acyclic)

    def test_cycle_unreachable_from_any_root_does_not_change_depths(self) -> None:
        graph = {
            "root": ["mid"],
            "mid": [],
            "c1": ["c2"],
            "c2": ["c1"],
        }
        report = analyze(graph)
        self.assertEqual(report.depths, {"root": 1})
        self.assertEqual(report.chains, {"root": ("root", "mid")})
        self.assertEqual(report.cycles, (("c1", "c2"),))

    def test_chained_small_cycles(self) -> None:
        graph = {
            "root": ["a0"],
            "a0": ["b0", "a1"],
            "b0": ["a0", "a1"],
            "a1": ["b1"],
            "b1": ["a1"],
        }
        report = analyze(graph)
        self.assertEqual(report.chains, {"root": ("root", "a0", "b0", "a1", "b1")})
        self.assertEqual(report.depths, {"root": 4})
        self.assertEqual(report.cycles, (("a0", "b0"), ("a1", "b1")))

    def test_figure_eight_cycle_visits_each_package_once(self) -> None:
        graph = {
            "root": ["a"],
            "a": ["b", "c"],
            "b": ["a"],
            "c": ["a"],
        }
        report = analyze(graph)
        self.assertEqual(report.chains, {"root": ("root", "a", "b")})
        self.assertEqual(report.depths, {"root": 2})
        self.assertEqual(report.cycles, (("a", "b", "c"),))

    def test_cycle_tie_breaks_lexicographically(self) -> None:
        graph = {
            "root": ["a"],
            "a": ["c", "b"],
            "b": ["a"],
            "c": ["a"],
        }
        report = analyze(graph)
        self.assertEqual(report.chains, {"root": ("root", "a", "b")})

    def test_root_with_a_cycle_and_a_longer_acyclic_branch(self) -> None:
        graph = {
            "root": ["cycle_a", "tail"],
            "cycle_a": ["cycle_b"],
            "cycle_b": ["cycle_a"],
            "tail": ["t2"],
            "t2": ["t3"],
            "t3": [],
        }
        report = analyze(graph)
        self.assertEqual(report.roots, ("root",))
        self.assertEqual(report.chains, {"root": ("root", "tail", "t2", "t3")})
        self.assertEqual(report.depths, {"root": 3})
        self.assertEqual(report.cycles, (("cycle_a", "cycle_b"),))

    def test_matches_brute_force_on_random_small_graphs(self) -> None:
        def brute_from(graph, start):
            best = None
            def revisit(node, path, seen):
                nonlocal best
                chain = tuple(path)
                if best is None or len(chain) > len(best) or (
                    len(chain) == len(best) and chain < best
                ):
                    best = chain
                for child in graph[node]:
                    if child not in seen:
                        seen.add(child)
                        path.append(child)
                        revisit(child, path, seen)
                        path.pop()
                        seen.discard(child)
            revisit(start, [start], {start})
            return best

        rng = random.Random(20261220)
        for _ in range(150):
            size = rng.randint(1, 6)
            names = [f"n{index}" for index in range(size)]
            graph = {
                name: sorted({other for other in names if rng.random() < 0.3})
                for name in names
            }
            for name in names:
                report = analyze(graph, roots=[name])
                self.assertEqual(report.chains[name], brute_from(graph, name))


class TestDeterminismAndDeepGraphs(unittest.TestCase):
    def test_long_chain_does_not_hit_the_recursion_limit(self) -> None:
        length = 4000
        graph = {f"m{index}": [f"m{index + 1}"] for index in range(length - 1)}
        graph[f"m{length - 1}"] = []
        report = analyze(graph)
        self.assertEqual(report.roots, ("m0",))
        self.assertEqual(report.depths, {"m0": length - 1})
        self.assertEqual(report.deepest_chain, tuple(f"m{index}" for index in range(length)))
        self.assertEqual(report.max_depth, length - 1)

    def test_long_cyclic_chain_does_not_hit_the_recursion_limit(self) -> None:
        length = 1500
        graph = {f"m{index}": [f"m{index + 1}"] for index in range(length - 1)}
        graph[f"m{length - 1}"] = ["m0"]
        graph["root"] = ["m0"]
        report = analyze(graph)
        self.assertEqual(report.roots, ("root",))
        self.assertEqual(report.depths, {"root": length})
        self.assertEqual(len(report.deepest_chain), length + 1)
        self.assertEqual(report.deepest_chain[0], "root")
        self.assertEqual(
            report.cycles,
            (tuple(sorted(f"m{index}" for index in range(length))),),
        )

    def test_wide_acyclic_ladder_is_linear(self) -> None:
        stages = 50
        graph = {}
        for index in range(stages):
            graph[f"l{index}"] = [f"l{index + 1}", f"r{index + 1}"]
            graph[f"r{index}"] = [f"l{index + 1}", f"r{index + 1}"]
        graph[f"l{stages}"] = []
        graph[f"r{stages}"] = []
        report = analyze(graph)
        self.assertEqual(report.max_depth, stages)
        self.assertEqual(report.chains["l0"][0], "l0")
        self.assertEqual(len(report.chains["l0"]), stages + 1)

    def test_many_small_cycles_stay_fast(self) -> None:
        pairs = 40
        graph = {"root": ["a0"]}
        for index in range(pairs):
            next_name = [f"a{index + 1}"] if index + 1 < pairs else []
            graph[f"a{index}"] = [f"b{index}", *next_name]
            graph[f"b{index}"] = [f"a{index}", *next_name]
        report = analyze(graph)
        self.assertEqual(report.max_depth, 2 * pairs)
        self.assertEqual(len(report.cycles), pairs)
        self.assertEqual(report.deepest_chain[0], "root")
        self.assertEqual(report.deepest_chain[1:3], ("a0", "b0"))
        self.assertEqual(report.deepest_chain[-1], "b39")

    def test_to_dict_is_json_serializable_and_stable(self) -> None:
        report = analyze({"b": ["shared"], "a": ["shared"], "shared": []})
        payload = report.to_dict()
        text = json.dumps(payload, sort_keys=True)
        self.assertEqual(json.loads(text), payload)
        self.assertEqual(payload["roots"], ["a", "b"])
        self.assertEqual(payload["depths"], {"a": 1, "b": 1})
        self.assertEqual(payload["chains"], {"a": ["a", "shared"], "b": ["b", "shared"]})
        self.assertEqual(payload["deepest_chain"], ["a", "shared"])
        self.assertEqual(payload["cycles"], [])
        self.assertTrue(payload["is_acyclic"])

    def test_to_dict_reports_cycles_and_serializes(self) -> None:
        report = analyze({"x": ["y"], "y": ["x"]})
        payload = report.to_dict()
        self.assertEqual(payload["cycles"], [["x", "y"]])
        self.assertFalse(payload["is_acyclic"])
        self.assertEqual(payload["deepest_chain"], [])
        self.assertEqual(payload["max_depth"], 0)
        json.dumps(payload)

    def test_report_hash_ignores_mapping_order(self) -> None:
        first = analyze({"a": ["b"], "b": []})
        second = analyze({"b": [], "a": ["b"]})
        self.assertEqual(first, second)
        self.assertEqual(hash(first), hash(second))


class TestInputValidation(unittest.TestCase):
    def test_graph_must_be_a_mapping(self) -> None:
        for bad in (None, [], ["a"], "apps", b"apps", 3, 3.5):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    analyze(bad)

    def test_package_name_must_be_a_non_blank_string(self) -> None:
        for bad in ({1: []}, {None: []}, {b"a": []}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    analyze(bad)
        for bad in ("", " ", "\t\n"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    analyze({bad: []})

    def test_dependency_list_must_be_an_iterable_of_strings(self) -> None:
        for bad in ("abc", b"abc", 3, None):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    analyze({"a": bad})
        for bad in ([1], [None], [b"b"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    analyze({"a": bad})
        for bad in ([""], [" "], ["\n"]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    analyze({"a": bad})

    def test_dependency_error_does_not_echo_the_value(self) -> None:
        with self.assertRaises(TypeError) as caught:
            analyze({"package": [17]})
        self.assertNotIn("17", str(caught.exception))
        self.assertNotIn("package", str(caught.exception))

    def test_error_is_raised_for_dependency_of_an_unknown_package(self) -> None:
        with self.assertRaises(TypeError):
            analyze({"a": ["b"], "b": [3]})


if __name__ == "__main__":
    unittest.main()
