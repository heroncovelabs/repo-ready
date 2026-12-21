"""Tests for repo_ready.import_cycle_detector.

The fixtures use generic module names only; each test builds its import
graph in memory, so no file on disk is read or executed.
"""

from __future__ import annotations

import dataclasses
import json
import unittest

from repo_ready.import_cycle_detector import (
    CycleReport,
    ImportCycleReport,
    analyze_import_graph,
    contains_import_cycle,
    detect_import_cycles,
    strongly_connected_components,
)


def cycles_of(report: tuple[CycleReport, ...]) -> list[tuple[str, ...]]:
    """Return the reported cycles as plain tuples."""
    return [item.cycle for item in report]


def path_is_closed_cycle(imports: dict[str, list[str]], path: tuple[str, ...]) -> bool:
    """True when ``path`` is a closed walk in the ``imports`` graph."""
    if len(path) < 2 or path[0] != path[-1]:
        return False
    return all(
        path[index + 1] in imports.get(path[index], ())
        for index in range(len(path) - 1)
    )


class TestCleanGraphs(unittest.TestCase):
    def test_empty_graph(self) -> None:
        self.assertEqual(detect_import_cycles({}), ())
        report = analyze_import_graph({})
        self.assertEqual(report.modules, ())
        self.assertEqual(report.components, ())
        self.assertEqual(report.cycles, ())
        self.assertFalse(report.has_cycles)
        self.assertEqual(report.cycle_count, 0)

    def test_acyclic_chain_has_no_cycles(self) -> None:
        imports = {"pkg.c": [], "pkg.b": ["pkg.c"], "pkg.a": ["pkg.b"]}
        self.assertEqual(detect_import_cycles(imports), ())
        self.assertFalse(contains_import_cycle(imports))
        report = analyze_import_graph(imports)
        self.assertEqual(report.modules, ("pkg.a", "pkg.b", "pkg.c"))
        self.assertEqual(report.components, ())
        self.assertEqual(report.cycles, ())

    def test_diamond_has_no_cycles(self) -> None:
        imports = {
            "top": ["left", "right"],
            "left": ["base"],
            "right": ["base"],
            "base": [],
        }
        self.assertEqual(detect_import_cycles(imports), ())
        self.assertFalse(contains_import_cycle(imports))

    def test_single_acyclic_module(self) -> None:
        self.assertEqual(detect_import_cycles({"alone": []}), ())
        self.assertEqual(strongly_connected_components({"alone": []}), (("alone",),))

    def test_module_named_only_as_an_import_is_a_node(self) -> None:
        imports = {"app": ["shared"]}
        report = analyze_import_graph(imports)
        self.assertEqual(report.modules, ("app", "shared"))
        self.assertEqual(
            strongly_connected_components(imports), (("app",), ("shared",))
        )
        self.assertEqual(report.components, ())
        self.assertEqual(report.cycles, ())

    def test_duplicate_imports_collapse(self) -> None:
        imports = {"a": ["b", "b", "b"], "b": ["a", "a"]}
        report = detect_import_cycles(imports)
        self.assertEqual(cycles_of(report), [("a", "b")])
        self.assertEqual(report[0].path, ("a", "b", "a"))


class TestSimpleCycles(unittest.TestCase):
    def test_two_module_cycle(self) -> None:
        (cycle,) = detect_import_cycles({"a": ["b"], "b": ["a"]})
        self.assertEqual(cycle.cycle, ("a", "b"))
        self.assertEqual(cycle.path, ("a", "b", "a"))
        self.assertEqual(cycle.component, ("a", "b"))
        self.assertFalse(cycle.is_self_import)

    def test_three_module_cycle_is_rotated_to_first_module(self) -> None:
        imports = {"c": ["a"], "a": ["b"], "b": ["c"]}
        (cycle,) = detect_import_cycles(imports)
        self.assertEqual(cycle.cycle, ("a", "b", "c"))
        self.assertEqual(cycle.path, ("a", "b", "c", "a"))
        self.assertTrue(path_is_closed_cycle(imports, cycle.path))

    def test_long_cycle_keeps_import_direction(self) -> None:
        imports = {
            "m1": ["m2"],
            "m2": ["m3"],
            "m3": ["m4"],
            "m4": ["m1"],
        }
        (cycle,) = detect_import_cycles(imports)
        self.assertEqual(cycle.cycle, ("m1", "m2", "m3", "m4"))
        self.assertEqual(cycle.path, ("m1", "m2", "m3", "m4", "m1"))

    def test_cycle_with_acyclic_tails_and_leaders(self) -> None:
        imports = {
            "entry": ["a"],
            "a": ["b"],
            "b": ["a"],
            "c": ["d"],
            "d": [],
        }
        report = analyze_import_graph(imports)
        self.assertEqual(report.components, (("a", "b"),))
        self.assertEqual(cycles_of(report.cycles), [("a", "b")])
        self.assertEqual(report.modules, ("a", "b", "c", "d", "entry"))


class TestShortestCycleChoice(unittest.TestCase):
    def test_prefers_shorter_cycle_inside_component(self) -> None:
        # The whole component is strongly connected, but the shortest cycle
        # is the two-module loop a -> b -> a.
        imports = {
            "a": ["c", "b"],
            "b": ["a", "c"],
            "c": ["a"],
        }
        (cycle,) = detect_import_cycles(imports)
        self.assertEqual(cycle.cycle, ("a", "b"))
        self.assertEqual(cycle.component, ("a", "b", "c"))

    def test_three_cycle_wins_over_longer_loop(self) -> None:
        imports = {
            "a": ["d", "b"],
            "b": ["a", "c"],
            "c": ["a", "d"],
            "d": ["a"],
        }
        (cycle,) = detect_import_cycles(imports)
        self.assertEqual(cycle.cycle, ("a", "b"))
        self.assertEqual(
            detect_import_cycles(imports)[0].component, ("a", "b", "c", "d")
        )

    def test_shorter_cycle_avoiding_first_module_is_found(self) -> None:
        # The component spans a, b, c, d, but the shortest cycle b <-> c
        # does not contain the alphabetically first module a.
        imports = {
            "a": ["b"],
            "b": ["c"],
            "c": ["b", "d"],
            "d": ["a"],
        }
        (cycle,) = detect_import_cycles(imports)
        self.assertEqual(cycle.cycle, ("b", "c"))
        self.assertEqual(cycle.component, ("a", "b", "c", "d"))
        self.assertTrue(path_is_closed_cycle(imports, cycle.path))

    def test_self_loop_does_not_shortcut_larger_component(self) -> None:
        # e imports itself, but the component's shortest multi-module cycle
        # is b <-> e; the self-import is not reported inside a larger component.
        imports = {"b": ["e"], "e": ["b", "e"]}
        report = analyze_import_graph(imports)
        self.assertEqual(report.components, (("b", "e"),))
        self.assertEqual(cycles_of(report.cycles), [("b", "e")])
        self.assertFalse(report.cycles[0].is_self_import)

    def test_lexicographically_first_shortest_cycle_wins(self) -> None:
        imports = {
            "a": ["c", "b"],
            "b": ["a"],
            "c": ["a"],
        }
        (cycle,) = detect_import_cycles(imports)
        self.assertEqual(cycle.cycle, ("a", "b"))

    def test_all_shortest_cycles_listed_with_limit(self) -> None:
        imports = {
            "a": ["c", "b"],
            "b": ["a"],
            "c": ["a"],
        }
        cycles = detect_import_cycles(imports, max_cycles_per_component=5)
        self.assertEqual(cycles_of(cycles), [("a", "b"), ("a", "c")])

    def test_limit_truncates_to_alphabetically_first(self) -> None:
        imports = {
            "a": ["b", "c", "d"],
            "b": ["a"],
            "c": ["a"],
            "d": ["a"],
        }
        cycles = detect_import_cycles(imports, max_cycles_per_component=2)
        self.assertEqual(cycles_of(cycles), [("a", "b"), ("a", "c")])

    def test_limit_is_per_component(self) -> None:
        imports = {
            "a": ["b", "c"],
            "b": ["a"],
            "c": ["a"],
            "x": ["y", "z"],
            "y": ["x"],
            "z": ["x"],
        }
        cycles = detect_import_cycles(imports, max_cycles_per_component=2)
        self.assertEqual(
            cycles_of(cycles),
            [("a", "b"), ("a", "c"), ("x", "y"), ("x", "z")],
        )

    def test_component_with_longest_cycle_still_reports_it(self) -> None:
        imports = {
            "a": ["b"],
            "b": ["c"],
            "c": ["a"],
        }
        cycles = detect_import_cycles(imports, max_cycles_per_component=3)
        self.assertEqual(cycles_of(cycles), [("a", "b", "c")])

    def test_every_reported_cycle_is_a_closed_walk(self) -> None:
        imports = {
            "a": ["c", "b"],
            "b": ["a", "c"],
            "c": ["a"],
        }
        for report in detect_import_cycles(imports, max_cycles_per_component=10):
            self.assertEqual(len(report.cycle), len(set(report.cycle)))
            self.assertEqual(report.cycle[0], min(report.cycle))
            self.assertTrue(path_is_closed_cycle(imports, report.path))
            self.assertEqual(report.path[:-1], report.cycle)
            self.assertEqual(report.cycle[0], report.path[-1])

    def test_minimality_each_reported_edge_is_required(self) -> None:
        # Dropping any edge of the reported cycle must remove that cycle:
        # the shortest path a -> b -> c -> d -> a is the only way back.
        imports = {
            "a": ["b"],
            "b": ["c"],
            "c": ["d"],
            "d": ["a"],
        }
        (cycle,) = detect_import_cycles(imports)
        self.assertEqual(cycle.cycle, ("a", "b", "c", "d"))
        for index in range(len(cycle.cycle)):
            source = cycle.cycle[index]
            target = cycle.cycle[(index + 1) % len(cycle.cycle)]
            reduced = {
                name: (() if name == source else targets)
                for name, targets in imports.items()
            }
            self.assertEqual(detect_import_cycles(reduced), ())

    def test_reported_cycle_is_shortest_available_in_component(self) -> None:
        # b leads into c but never back to a, so the shortest cycle of the
        # component is a -> c -> d -> a; the longer a -> b -> c -> d -> a
        # path is not reported.
        imports = {
            "a": ["c", "b"],
            "b": ["c"],
            "c": ["d"],
            "d": ["a"],
        }
        found = detect_import_cycles(imports, max_cycles_per_component=10)
        self.assertEqual(cycles_of(found), [("a", "c", "d")])
        shortest = min(len(item.cycle) for item in found)
        for item in found:
            self.assertEqual(len(item.cycle), shortest)
            self.assertTrue(path_is_closed_cycle(imports, item.path))


class TestMultipleComponents(unittest.TestCase):
    def test_components_are_reported_independently_and_sorted(self) -> None:
        imports = {
            "z": ["y"],
            "y": ["z"],
            "m": ["m2"],
            "m2": ["m"],
            "a": ["b"],
            "b": ["a"],
        }
        cycles = detect_import_cycles(imports)
        self.assertEqual(cycles_of(cycles), [("a", "b"), ("m", "m2"), ("y", "z")])
        self.assertEqual(
            [cycle.component for cycle in cycles],
            [("a", "b"), ("m", "m2"), ("y", "z")],
        )

    def test_component_with_self_loop_and_other_cycle(self) -> None:
        imports = {
            "lonely": ["lonely"],
            "p": ["q"],
            "q": ["p"],
        }
        cycles = detect_import_cycles(imports)
        self.assertEqual(cycles_of(cycles), [("lonely",), ("p", "q")])
        self.assertTrue(cycles[0].is_self_import)
        self.assertFalse(cycles[1].is_self_import)

    def test_self_import_only_counts_when_requested(self) -> None:
        imports = {"solo": ["solo"], "leaf": []}
        (report,) = detect_import_cycles(imports)
        self.assertEqual(report.cycle, ("solo",))
        self.assertEqual(report.path, ("solo", "solo"))
        self.assertTrue(report.is_self_import)
        self.assertEqual(detect_import_cycles(imports, include_self_imports=False), ())
        self.assertTrue(contains_import_cycle(imports))
        self.assertFalse(contains_import_cycle(imports, include_self_imports=False))

    def test_self_import_inside_larger_component_is_left_out(self) -> None:
        imports = {"a": ["a", "b"], "b": ["a"]}
        (cycle,) = detect_import_cycles(imports)
        self.assertEqual(cycle.cycle, ("a", "b"))
        self.assertFalse(cycle.is_self_import)

    def test_separate_components_with_same_shape(self) -> None:
        imports = {
            "x1": ["x2"],
            "x2": ["x1"],
            "y1": ["y2"],
            "y2": ["y1"],
        }
        self.assertEqual(
            cycles_of(detect_import_cycles(imports)),
            [("x1", "x2"), ("y1", "y2")],
        )

    def test_deterministic_regardless_of_mapping_order(self) -> None:
        forward = {"a": ["b", "c"], "b": ["a"], "c": ["a"]}
        backward = {"c": ["a"], "b": ["a"], "a": ["c", "b"]}
        self.assertEqual(detect_import_cycles(forward), detect_import_cycles(backward))

    def test_deterministic_regardless_of_import_order(self) -> None:
        first = {"a": ["b", "c", "d"], "b": ["a"], "c": ["a"], "d": ["a"]}
        second = {"a": ["d", "c", "b"], "b": ["a"], "c": ["a"], "d": ["a"]}
        self.assertEqual(
            cycles_of(detect_import_cycles(first, max_cycles_per_component=5)),
            cycles_of(detect_import_cycles(second, max_cycles_per_component=5)),
        )


class TestSccStructure(unittest.TestCase):
    def test_components_include_acyclic_modules_singly(self) -> None:
        imports = {"a": ["b"], "b": ["a"], "c": ["a"]}
        self.assertEqual(
            strongly_connected_components(imports),
            (("a", "b"), ("c",)),
        )

    def test_component_sorted_alphabetically(self) -> None:
        imports = {"c": ["a"], "a": ["c"], "b": ["a"]}
        self.assertEqual(
            strongly_connected_components(imports),
            (("a", "c"), ("b",)),
        )

    def test_report_components_omit_single_modules(self) -> None:
        imports = {"a": ["b"], "b": ["a"], "c": []}
        report = analyze_import_graph(imports)
        self.assertEqual(report.components, (("a", "b"),))
        self.assertEqual(report.modules, ("a", "b", "c"))

    def test_empty_graph_components(self) -> None:
        self.assertEqual(strongly_connected_components({}), ())

    def test_large_acyclic_chain_does_not_recurse(self) -> None:
        count = 2500
        imports = {
            f"m{index:05d}": ([f"m{index + 1:05d}"] if index + 1 < count else [])
            for index in range(count)
        }
        self.assertFalse(contains_import_cycle(imports))
        self.assertEqual(detect_import_cycles(imports), ())

    def test_large_cycle_found_iteratively(self) -> None:
        count = 600
        imports = {
            f"m{index:05d}": [f"m{(index + 1) % count:05d}"]
            for index in range(count)
        }
        (cycle,) = detect_import_cycles(imports)
        self.assertEqual(len(cycle.cycle), count)
        self.assertEqual(cycle.cycle[0], "m00000")
        self.assertEqual(cycle.path[-1], "m00000")


class TestContainsImportCycle(unittest.TestCase):
    def test_true_for_direct_cycle(self) -> None:
        self.assertTrue(contains_import_cycle({"a": ["b"], "b": ["a"]}))

    def test_false_for_empty_and_acyclic(self) -> None:
        self.assertFalse(contains_import_cycle({}))
        self.assertFalse(contains_import_cycle({"a": ["b"], "b": []}))

    def test_matches_detect_import_cycles_for_mixed_graph(self) -> None:
        imports = {"a": ["b"], "b": ["a"], "c": ["a"], "d": []}
        self.assertEqual(
            contains_import_cycle(imports), bool(detect_import_cycles(imports))
        )

    def test_self_import_toggle(self) -> None:
        imports = {"a": ["a"]}
        self.assertTrue(contains_import_cycle(imports, include_self_imports=True))
        self.assertFalse(contains_import_cycle(imports, include_self_imports=False))


class TestRecords(unittest.TestCase):
    def test_cycle_report_is_frozen(self) -> None:
        report = CycleReport(cycle=("a", "b"), component=("a", "b"))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.cycle = ("x",)  # type: ignore[misc]

    def test_cycle_report_to_dict(self) -> None:
        report = CycleReport(
            cycle=("pkg.a", "pkg.b"), component=("pkg.a", "pkg.b", "pkg.c")
        )
        self.assertEqual(
            report.to_dict(),
            {
                "cycle": ["pkg.a", "pkg.b"],
                "path": ["pkg.a", "pkg.b", "pkg.a"],
                "component": ["pkg.a", "pkg.b", "pkg.c"],
                "is_self_import": False,
            },
        )

    def test_self_import_to_dict(self) -> None:
        report = CycleReport(cycle=("solo",), component=("solo",), is_self_import=True)
        self.assertEqual(report.path, ("solo", "solo"))
        self.assertEqual(report.to_dict()["is_self_import"], True)

    def test_report_to_dict_is_json_compatible(self) -> None:
        report = analyze_import_graph(
            {"a": ["b"], "b": ["a"], "c": ["c"], "d": []}
        )
        payload = json.loads(json.dumps(report.to_dict()))
        self.assertEqual(payload["modules"], ["a", "b", "c", "d"])
        self.assertEqual(payload["components"], [["a", "b"]])
        self.assertEqual(
            [item["cycle"] for item in payload["cycles"]],
            [["a", "b"], ["c"]],
        )
        self.assertTrue(payload["has_cycles"])

    def test_report_helpers(self) -> None:
        report = analyze_import_graph({"a": ["b"], "b": ["a"]})
        self.assertTrue(report.has_cycles)
        self.assertEqual(report.cycle_count, 1)
        self.assertIsInstance(report, ImportCycleReport)

    def test_empty_report_to_dict(self) -> None:
        self.assertEqual(
            analyze_import_graph({}).to_dict(),
            {"modules": [], "components": [], "cycles": [], "has_cycles": False},
        )


class TestInvalidInput(unittest.TestCase):
    def test_graph_must_be_a_mapping(self) -> None:
        for bad in (None, [], "a", 3, {("a", "b")}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    detect_import_cycles(bad)  # type: ignore[arg-type]

    def test_module_name_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            detect_import_cycles({1: []})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            detect_import_cycles({None: []})  # type: ignore[dict-item]

    def test_blank_and_malformed_module_names(self) -> None:
        for bad in ("", "a..b", ".a", "a.", "1abc", "a-b", "a b", "a/b"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    detect_import_cycles({bad: []})

    def test_import_list_cannot_be_a_bare_string(self) -> None:
        with self.assertRaises(TypeError):
            detect_import_cycles({"a": "b"})  # type: ignore[dict-item]

    def test_import_list_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            detect_import_cycles({"a": 7})  # type: ignore[dict-item]

    def test_import_name_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            detect_import_cycles({"a": [1]})  # type: ignore[list-item]

    def test_import_name_must_be_valid_dotted_name(self) -> None:
        for bad in ("", "b..c", "1b", "b-c", "b c"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    detect_import_cycles({"a": [bad]})

    def test_import_only_module_is_added_as_an_acyclic_node(self) -> None:
        imports = {"a": ["b"]}
        self.assertEqual(detect_import_cycles(imports), ())
        report = analyze_import_graph(imports)
        self.assertEqual(report.modules, ("a", "b"))
        self.assertEqual(strongly_connected_components(imports), (("a",), ("b",)))
        self.assertEqual(report.components, ())

    def test_self_import_flag_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            detect_import_cycles(
                {}, include_self_imports="yes"  # type: ignore[arg-type]
            )
        with self.assertRaises(TypeError):
            detect_import_cycles({}, include_self_imports=1)  # type: ignore[arg-type]

    def test_limit_must_be_positive_int_or_none(self) -> None:
        with self.assertRaises(TypeError):
            detect_import_cycles(
                {}, max_cycles_per_component="2"  # type: ignore[arg-type]
            )
        with self.assertRaises(TypeError):
            detect_import_cycles({}, max_cycles_per_component=True)
        with self.assertRaises(ValueError):
            detect_import_cycles({}, max_cycles_per_component=0)
        with self.assertRaises(ValueError):
            detect_import_cycles({}, max_cycles_per_component=-3)

    def test_validation_applies_to_every_public_function(self) -> None:
        for function in (
            contains_import_cycle,
            strongly_connected_components,
            analyze_import_graph,
        ):
            with self.subTest(function=function.__name__):
                with self.assertRaises(TypeError):
                    function("not a mapping")  # type: ignore[arg-type]

    def test_dotted_module_names_are_valid(self) -> None:
        imports = {"pkg.sub.a": ["pkg.sub.b"], "pkg.sub.b": ["pkg.sub.a"]}
        (cycle,) = detect_import_cycles(imports)
        self.assertEqual(cycle.cycle, ("pkg.sub.a", "pkg.sub.b"))
        self.assertEqual(cycle.component, ("pkg.sub.a", "pkg.sub.b"))


if __name__ == "__main__":
    unittest.main()
