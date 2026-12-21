import unittest

from repo_ready.dag_topological_wave_planner import (
    WaveCycleError,
    WaveGraphError,
    WavePlan,
    plan_waves,
)


class TestPlanWaves(unittest.TestCase):
    def test_empty_graph(self) -> None:
        plan = plan_waves({})
        self.assertEqual(plan.waves, ())
        self.assertEqual(plan.wave_count, 0)

    def test_independent_tasks_single_sorted_wave(self) -> None:
        self.assertEqual(plan_waves({"c": [], "a": [], "b": []}).waves, (("a", "b", "c"),))

    def test_chain(self) -> None:
        plan = plan_waves({"c": ["b"], "b": ["a"], "a": []})
        self.assertEqual(plan.waves, (("a",), ("b",), ("c",)))

    def test_diamond(self) -> None:
        plan = plan_waves({"d": ["b", "c"], "b": ["a"], "c": ["a"], "a": []})
        self.assertEqual(plan.waves, (("a",), ("b", "c"), ("d",)))

    def test_minimal_wave_count_uses_longest_chain(self) -> None:
        graph = {"a": [], "b": ["a"], "c": ["b"], "x": [], "y": ["a", "c"]}
        plan = plan_waves(graph)
        self.assertEqual(plan.waves, (("a", "x"), ("b",), ("c",), ("y",)))
        self.assertEqual(plan.wave_of("x"), 0)
        self.assertEqual(plan.wave_of("y"), 3)

    def test_duplicate_prerequisites_ignored(self) -> None:
        self.assertEqual(plan_waves({"b": ["a", "a"], "a": []}).waves, (("a",), ("b",)))

    def test_input_order_does_not_matter(self) -> None:
        one = plan_waves({"a": [], "b": ["a"], "c": ["a"]})
        two = plan_waves({"c": ["a"], "b": ["a"], "a": []})
        self.assertEqual(one, two)

    def test_accepts_tuple_and_set_prereqs(self) -> None:
        self.assertEqual(plan_waves({"b": ("a",), "a": set()}).wave_count, 2)

    def test_to_dict_and_wave_of_missing(self) -> None:
        plan = plan_waves({"b": ["a"], "a": []})
        self.assertEqual(plan.to_dict(), {"wave_count": 2, "waves": [["a"], ["b"]]})
        with self.assertRaises(KeyError):
            plan.wave_of("zzz")
        self.assertIsInstance(plan, WavePlan)

    def test_input_not_mutated(self) -> None:
        graph = {"b": ["a"], "a": []}
        plan_waves(graph)
        self.assertEqual(graph, {"b": ["a"], "a": []})


class TestCycles(unittest.TestCase):
    def test_self_loop(self) -> None:
        with self.assertRaises(WaveCycleError) as ctx:
            plan_waves({"a": ["a"]})
        self.assertEqual(ctx.exception.path, ("a", "a"))

    def test_two_cycle(self) -> None:
        with self.assertRaises(WaveCycleError) as ctx:
            plan_waves({"b": ["a"], "a": ["b"]})
        self.assertEqual(ctx.exception.path, ("a", "b", "a"))
        self.assertEqual(str(ctx.exception), "dependency cycle: a -> b -> a")

    def test_three_cycle_rotated_to_smallest(self) -> None:
        with self.assertRaises(WaveCycleError) as ctx:
            plan_waves({"c": ["b"], "b": ["a"], "a": ["c"]})
        self.assertEqual(ctx.exception.path, ("a", "c", "b", "a"))

    def test_cycle_behind_valid_prefix_and_tail(self) -> None:
        graph = {
            "root": [],
            "m": ["root", "n"],
            "n": ["o"],
            "o": ["m"],
            "tail": ["m"],
        }
        with self.assertRaises(WaveCycleError) as ctx:
            plan_waves(graph)
        path = ctx.exception.path
        self.assertEqual(path, ("m", "n", "o", "m"))
        for src, dst in zip(path, path[1:]):
            self.assertIn(dst, graph[src])

    def test_deterministic_across_input_order(self) -> None:
        a = {"x": ["y"], "y": ["x"], "p": ["q"], "q": ["p"]}
        b = dict(reversed(list(a.items())))
        paths = []
        for graph in (a, b):
            with self.assertRaises(WaveCycleError) as ctx:
                plan_waves(graph)
            paths.append(ctx.exception.path)
        self.assertEqual(paths[0], paths[1])
        self.assertEqual(paths[0], ("p", "q", "p"))

    def test_cycle_error_is_graph_error(self) -> None:
        with self.assertRaises(WaveGraphError):
            plan_waves({"a": ["a"]})


class TestInvalidInput(unittest.TestCase):
    def test_unknown_prerequisite(self) -> None:
        with self.assertRaisesRegex(WaveGraphError, "unknown task 'ghost'"):
            plan_waves({"a": ["ghost"]})

    def test_bare_string_prereqs(self) -> None:
        with self.assertRaises(WaveGraphError):
            plan_waves({"a": "b", "b": []})

    def test_bad_ids(self) -> None:
        with self.assertRaises(WaveGraphError):
            plan_waves({"": []})
        with self.assertRaises(WaveGraphError):
            plan_waves({"a": [1]})  # type: ignore[list-item]
        with self.assertRaises(WaveGraphError):
            plan_waves({1: []})  # type: ignore[dict-item]

    def test_non_mapping(self) -> None:
        with self.assertRaises(WaveGraphError):
            plan_waves([("a", [])])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
