import json
import unittest

from repo_ready.ontology_utils_graph_neighborhood_extractor import (
    Neighborhood,
    extract_neighborhood,
)

# Import graph of a small public repo: module -> modules it depends on.
PUBLIC_REPO_GRAPH = {
    "app": ["api", "cli"],
    "api": ["core", "models"],
    "cli": ["core"],
    "core": ["utils"],
    "models": ["utils"],
    "plugin": ["api"],
}


class TestTraversal(unittest.TestCase):
    def test_one_hop_both_directions(self) -> None:
        result = extract_neighborhood(PUBLIC_REPO_GRAPH, ["core"])
        self.assertIsInstance(result, Neighborhood)
        self.assertEqual(result.targets, ("core",))
        self.assertEqual(result.nodes, ("api", "cli", "core", "utils"))
        self.assertEqual(
            result.distances, {"api": 1, "cli": 1, "core": 0, "utils": 1}
        )
        self.assertEqual(
            result.edges,
            (("api", "core"), ("cli", "core"), ("core", "utils")),
        )
        self.assertFalse(result.truncated)

    def test_two_hops_reaches_whole_graph(self) -> None:
        result = extract_neighborhood(PUBLIC_REPO_GRAPH, ["core"], hops=2)
        self.assertEqual(
            result.nodes,
            ("api", "app", "cli", "core", "models", "plugin", "utils"),
        )
        self.assertEqual(result.distances["app"], 2)
        self.assertEqual(result.distances["models"], 2)
        self.assertEqual(len(result.edges), 8)

    def test_out_direction_follows_dependencies(self) -> None:
        result = extract_neighborhood(
            PUBLIC_REPO_GRAPH, ["app"], hops=2, direction="out"
        )
        self.assertEqual(result.nodes, ("api", "app", "cli", "core", "models"))
        self.assertEqual(
            result.distances,
            {"api": 1, "app": 0, "cli": 1, "core": 2, "models": 2},
        )

    def test_in_direction_follows_dependents(self) -> None:
        result = extract_neighborhood(
            PUBLIC_REPO_GRAPH, ["utils"], direction="in"
        )
        self.assertEqual(result.nodes, ("core", "models", "utils"))
        self.assertEqual(
            result.edges, (("core", "utils"), ("models", "utils"))
        )

    def test_zero_hops_yields_only_targets(self) -> None:
        result = extract_neighborhood(PUBLIC_REPO_GRAPH, ["api", "cli"], hops=0)
        self.assertEqual(result.nodes, ("api", "cli"))
        self.assertEqual(result.edges, ())
        self.assertEqual(result.distances, {"api": 0, "cli": 0})

    def test_multiple_targets_use_nearest_distance(self) -> None:
        result = extract_neighborhood(
            PUBLIC_REPO_GRAPH, ["app", "utils"], hops=1, direction="out"
        )
        self.assertEqual(result.targets, ("app", "utils"))
        self.assertEqual(result.nodes, ("api", "app", "cli", "utils"))

    def test_duplicate_targets_collapse(self) -> None:
        result = extract_neighborhood(PUBLIC_REPO_GRAPH, ["cli", "cli"], hops=0)
        self.assertEqual(result.targets, ("cli",))

    def test_dependency_only_module_can_be_target(self) -> None:
        result = extract_neighborhood({"a": ["b"]}, ["b"], direction="in")
        self.assertEqual(result.nodes, ("a", "b"))

    def test_cycles_and_self_edges_terminate(self) -> None:
        graph = {"a": ["b", "a"], "b": ["c"], "c": ["a"]}
        result = extract_neighborhood(graph, ["a"], hops=10, direction="out")
        self.assertEqual(result.distances, {"a": 0, "b": 1, "c": 2})
        self.assertEqual(
            result.edges, (("a", "a"), ("a", "b"), ("b", "c"), ("c", "a"))
        )

    def test_duplicate_edges_collapse(self) -> None:
        result = extract_neighborhood({"a": ["b", "b"]}, ["a"])
        self.assertEqual(result.edges, (("a", "b"),))

    def test_isolated_target(self) -> None:
        result = extract_neighborhood({"lonely": [], "a": ["b"]}, ["lonely"], hops=3)
        self.assertEqual(result.nodes, ("lonely",))
        self.assertFalse(result.truncated)


class TestBounding(unittest.TestCase):
    def test_cap_keeps_nearest_in_name_order(self) -> None:
        result = extract_neighborhood(
            PUBLIC_REPO_GRAPH, ["core"], hops=2, max_nodes=3
        )
        self.assertEqual(result.nodes, ("api", "cli", "core"))
        self.assertTrue(result.truncated)
        self.assertEqual(result.edges, (("api", "core"), ("cli", "core")))

    def test_cap_reached_exactly_at_level_boundary(self) -> None:
        result = extract_neighborhood(
            PUBLIC_REPO_GRAPH, ["core"], hops=2, max_nodes=4
        )
        self.assertEqual(result.nodes, ("api", "cli", "core", "utils"))
        self.assertTrue(result.truncated)

    def test_cap_not_hit_is_not_truncated(self) -> None:
        result = extract_neighborhood(
            PUBLIC_REPO_GRAPH, ["core"], hops=1, max_nodes=4
        )
        self.assertEqual(len(result.nodes), 4)
        self.assertFalse(result.truncated)

    def test_cap_equal_to_targets_keeps_targets(self) -> None:
        result = extract_neighborhood(
            PUBLIC_REPO_GRAPH, ["api", "core"], hops=3, max_nodes=2
        )
        self.assertEqual(result.nodes, ("api", "core"))
        self.assertTrue(result.truncated)


class TestDeterminism(unittest.TestCase):
    def test_result_independent_of_input_order(self) -> None:
        reordered = {
            module: list(reversed(deps))
            for module, deps in reversed(list(PUBLIC_REPO_GRAPH.items()))
        }
        first = extract_neighborhood(
            PUBLIC_REPO_GRAPH, ["api", "cli"], hops=2, max_nodes=5
        )
        second = extract_neighborhood(
            reordered, ("cli", "api"), hops=2, max_nodes=5
        )
        self.assertEqual(first, second)
        self.assertEqual(list(first.distances), list(second.distances))

    def test_to_dict_is_json_ready(self) -> None:
        graph = {"private_repo.service": ["private_repo.store"]}
        result = extract_neighborhood(graph, ["private_repo.service"])
        payload = result.to_dict()
        self.assertEqual(
            payload,
            {
                "targets": ["private_repo.service"],
                "nodes": ["private_repo.service", "private_repo.store"],
                "edges": [["private_repo.service", "private_repo.store"]],
                "distances": {
                    "private_repo.service": 0,
                    "private_repo.store": 1,
                },
                "hops": 1,
                "direction": "both",
                "truncated": False,
            },
        )
        self.assertEqual(json.loads(json.dumps(payload)), payload)


class TestInvalidInput(unittest.TestCase):
    def test_graph_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            extract_neighborhood([("a", ["b"])], ["a"])  # type: ignore[arg-type]

    def test_module_name_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            extract_neighborhood({1: ["b"]}, ["b"])  # type: ignore[dict-item]

    def test_dependency_list_must_not_be_string(self) -> None:
        with self.assertRaises(TypeError):
            extract_neighborhood({"a": "b"}, ["a"])  # type: ignore[dict-item]

    def test_dependency_list_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            extract_neighborhood({"a": 3}, ["a"])  # type: ignore[dict-item]

    def test_dependency_name_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            extract_neighborhood({"a": [None]}, ["a"])  # type: ignore[list-item]

    def test_blank_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            extract_neighborhood({" ": []}, ["a"])
        with self.assertRaises(ValueError):
            extract_neighborhood({"a": [""]}, ["a"])
        with self.assertRaises(ValueError):
            extract_neighborhood({"a": []}, ["  "])

    def test_targets_must_not_be_string(self) -> None:
        with self.assertRaises(TypeError):
            extract_neighborhood(PUBLIC_REPO_GRAPH, "core")

    def test_target_name_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            extract_neighborhood(PUBLIC_REPO_GRAPH, [7])  # type: ignore[list-item]

    def test_targets_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            extract_neighborhood(PUBLIC_REPO_GRAPH, [])

    def test_unknown_target_rejected_without_echoing_value(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            extract_neighborhood(PUBLIC_REPO_GRAPH, ["missing_module"])
        self.assertNotIn("missing_module", str(ctx.exception))

    def test_hops_must_be_integer(self) -> None:
        for bad in (1.5, "2", True):
            with self.assertRaises(TypeError):
                extract_neighborhood(PUBLIC_REPO_GRAPH, ["core"], hops=bad)  # type: ignore[arg-type]

    def test_hops_must_not_be_negative(self) -> None:
        with self.assertRaises(ValueError):
            extract_neighborhood(PUBLIC_REPO_GRAPH, ["core"], hops=-1)

    def test_unknown_direction_rejected(self) -> None:
        with self.assertRaises(ValueError):
            extract_neighborhood(PUBLIC_REPO_GRAPH, ["core"], direction="up")

    def test_max_nodes_must_be_integer(self) -> None:
        with self.assertRaises(TypeError):
            extract_neighborhood(PUBLIC_REPO_GRAPH, ["core"], max_nodes=2.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            extract_neighborhood(PUBLIC_REPO_GRAPH, ["core"], max_nodes=False)  # type: ignore[arg-type]

    def test_max_nodes_below_target_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            extract_neighborhood(PUBLIC_REPO_GRAPH, ["api", "core"], max_nodes=1)
        with self.assertRaises(ValueError):
            extract_neighborhood(PUBLIC_REPO_GRAPH, ["core"], max_nodes=0)


if __name__ == "__main__":
    unittest.main()
