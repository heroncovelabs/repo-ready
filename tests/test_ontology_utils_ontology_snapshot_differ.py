import copy
import json
import unittest

from repo_ready.ontology_utils_ontology_snapshot_differ import (
    EdgeChange,
    NodeChange,
    OntologySnapshotDiff,
    diffOntologySnapshots,
)

BEFORE = {
    "nodes": [
        {"id": "Job", "label": "Job"},
        {"id": "GradedJob", "label": "Graded job"},
        {"id": "PublicRepo", "label": "public repo"},
        {"id": "PrivateRepo", "label": "private repo", "visibility": "internal"},
    ],
    "edges": [
        {"source": "GradedJob", "relation": "is_a", "target": "Job"},
        {"source": "Job", "relation": "targets", "target": "PublicRepo", "weight": 1},
        {"source": "Job", "relation": "targets", "target": "PrivateRepo", "weight": 1},
    ],
}

AFTER = {
    "nodes": [
        {"id": "Job", "label": "Job"},
        {"id": "GradedJob", "label": "Graded job", "status": "active"},
        {"id": "PublicRepo", "label": "public repo"},
        {"id": "Review", "label": "Graded review"},
    ],
    "edges": [
        {"source": "GradedJob", "relation": "is_a", "target": "Job"},
        {"source": "Job", "relation": "targets", "target": "PublicRepo", "weight": 2},
        {"source": "Review", "relation": "grades", "target": "GradedJob"},
    ],
}


class TestDiffOntologySnapshots(unittest.TestCase):
    def test_identical_snapshots_have_empty_diff(self) -> None:
        diff = diffOntologySnapshots(BEFORE, copy.deepcopy(BEFORE))
        self.assertTrue(diff.is_empty)
        self.assertEqual(diff, OntologySnapshotDiff((), (), (), (), (), ()))

    def test_empty_snapshots(self) -> None:
        self.assertTrue(diffOntologySnapshots({}, {"nodes": None, "edges": None}).is_empty)

    def test_added_and_retired_nodes(self) -> None:
        diff = diffOntologySnapshots(BEFORE, AFTER)
        self.assertEqual(diff.added_nodes, ("Review",))
        self.assertEqual(diff.retired_nodes, ("PrivateRepo",))

    def test_modified_node_reports_changed_attributes(self) -> None:
        diff = diffOntologySnapshots(BEFORE, AFTER)
        self.assertEqual(
            diff.modified_nodes,
            (
                NodeChange(
                    "GradedJob",
                    ("status",),
                    {"label": "Graded job"},
                    {"label": "Graded job", "status": "active"},
                ),
            ),
        )

    def test_added_modified_and_retired_edges(self) -> None:
        diff = diffOntologySnapshots(BEFORE, AFTER)
        self.assertEqual(diff.added_edges, (("Review", "grades", "GradedJob"),))
        self.assertEqual(diff.retired_edges, (("Job", "targets", "PrivateRepo"),))
        self.assertEqual(
            diff.modified_edges,
            (
                EdgeChange(
                    ("Job", "targets", "PublicRepo"), ("weight",), {"weight": 1}, {"weight": 2}
                ),
            ),
        )

    def test_removed_and_changed_attributes_are_sorted(self) -> None:
        before = {"nodes": [{"id": "n", "b": 1, "a": 1, "c": 1}]}
        after = {"nodes": [{"id": "n", "a": 2, "c": 1, "d": None}]}
        (change,) = diffOntologySnapshots(before, after).modified_nodes
        self.assertEqual(change.changed_attributes, ("a", "b", "d"))

    def test_attribute_set_to_null_is_a_modification(self) -> None:
        before = {"nodes": [{"id": "n"}]}
        after = {"nodes": [{"id": "n", "note": None}]}
        (change,) = diffOntologySnapshots(before, after).modified_nodes
        self.assertEqual(change.changed_attributes, ("note",))

    def test_reversed_direction_swaps_added_and_retired(self) -> None:
        forward = diffOntologySnapshots(BEFORE, AFTER)
        backward = diffOntologySnapshots(AFTER, BEFORE)
        self.assertEqual(backward.added_nodes, forward.retired_nodes)
        self.assertEqual(backward.retired_nodes, forward.added_nodes)
        self.assertEqual(backward.added_edges, forward.retired_edges)
        self.assertEqual(backward.retired_edges, forward.added_edges)

    def test_relation_is_part_of_edge_identity(self) -> None:
        before = {
            "nodes": [{"id": "a"}, {"id": "b"}],
            "edges": [{"source": "a", "relation": "uses", "target": "b"}],
        }
        after = copy.deepcopy(before)
        after["edges"][0]["relation"] = "owns"
        diff = diffOntologySnapshots(before, after)
        self.assertEqual(diff.added_edges, (("a", "owns", "b"),))
        self.assertEqual(diff.retired_edges, (("a", "uses", "b"),))
        self.assertEqual(diff.modified_edges, ())

    def test_result_is_independent_of_input_order(self) -> None:
        shuffled = {
            "nodes": list(reversed(AFTER["nodes"])),
            "edges": list(reversed(AFTER["edges"])),
        }
        self.assertEqual(diffOntologySnapshots(BEFORE, AFTER), diffOntologySnapshots(BEFORE, shuffled))

    def test_outputs_are_sorted(self) -> None:
        before = {"nodes": [{"id": "x"}]}
        after = {
            "nodes": [{"id": "x"}, {"id": "c"}, {"id": "a"}, {"id": "b"}],
            "edges": [
                {"source": "c", "relation": "r", "target": "a"},
                {"source": "a", "relation": "r", "target": "b"},
                {"source": "a", "relation": "q", "target": "c"},
            ],
        }
        diff = diffOntologySnapshots(before, after)
        self.assertEqual(diff.added_nodes, ("a", "b", "c"))
        self.assertEqual(
            diff.added_edges, (("a", "q", "c"), ("a", "r", "b"), ("c", "r", "a"))
        )

    def test_accepts_json_text(self) -> None:
        diff = diffOntologySnapshots(json.dumps(BEFORE), json.dumps(AFTER).encode())
        self.assertEqual(diff, diffOntologySnapshots(BEFORE, AFTER))

    def test_inputs_are_not_mutated(self) -> None:
        before, after = copy.deepcopy(BEFORE), copy.deepcopy(AFTER)
        diffOntologySnapshots(before, after)
        self.assertEqual(before, BEFORE)
        self.assertEqual(after, AFTER)

    def test_to_dict_is_json_serialisable(self) -> None:
        payload = diffOntologySnapshots(BEFORE, AFTER).to_dict()
        self.assertEqual(
            json.loads(json.dumps(payload)),
            {
                "added_nodes": ["Review"],
                "modified_nodes": [
                    {
                        "node_id": "GradedJob",
                        "changed_attributes": ["status"],
                        "before": {"label": "Graded job"},
                        "after": {"label": "Graded job", "status": "active"},
                    }
                ],
                "retired_nodes": ["PrivateRepo"],
                "added_edges": [["Review", "grades", "GradedJob"]],
                "modified_edges": [
                    {
                        "edge": ["Job", "targets", "PublicRepo"],
                        "changed_attributes": ["weight"],
                        "before": {"weight": 1},
                        "after": {"weight": 2},
                    }
                ],
                "retired_edges": [["Job", "targets", "PrivateRepo"]],
            },
        )


class TestInvalidSnapshots(unittest.TestCase):
    def assertInvalid(self, before: object, message: str) -> None:
        with self.assertRaisesRegex(ValueError, message):
            diffOntologySnapshots(before, {})

    def test_non_object_snapshot(self) -> None:
        with self.assertRaisesRegex(TypeError, "before must be a JSON object"):
            diffOntologySnapshots([], {})
        with self.assertRaisesRegex(TypeError, "after must be a JSON object"):
            diffOntologySnapshots({}, None)

    def test_invalid_json_text(self) -> None:
        with self.assertRaisesRegex(ValueError, "after is not valid JSON"):
            diffOntologySnapshots({}, "{not json")

    def test_json_text_that_is_not_an_object(self) -> None:
        with self.assertRaisesRegex(TypeError, "got list"):
            diffOntologySnapshots("[]", {})

    def test_nodes_must_be_array(self) -> None:
        self.assertInvalid({"nodes": {"id": "a"}}, "'nodes' must be an array")

    def test_edges_must_be_array(self) -> None:
        self.assertInvalid({"edges": "a->b"}, "'edges' must be an array")

    def test_node_must_be_object(self) -> None:
        self.assertInvalid({"nodes": ["a"]}, "must be an object")

    def test_node_id_must_be_non_empty_string(self) -> None:
        for node in ({}, {"id": ""}, {"id": 7}, {"id": None}):
            with self.subTest(node=node):
                self.assertInvalid({"nodes": [node]}, "'id' must be a non-empty string")

    def test_duplicate_node(self) -> None:
        self.assertInvalid({"nodes": [{"id": "a"}, {"id": "a"}]}, "duplicate node 'a'")

    def test_edge_parts_must_be_non_empty_strings(self) -> None:
        nodes = [{"id": "a"}, {"id": "b"}]
        for key in ("source", "relation", "target"):
            edge = {"source": "a", "relation": "r", "target": "b"}
            edge[key] = ""
            with self.subTest(key=key):
                self.assertInvalid({"nodes": nodes, "edges": [edge]}, f"'{key}' must be")

    def test_edge_endpoint_must_be_node(self) -> None:
        self.assertInvalid(
            {"nodes": [{"id": "a"}], "edges": [{"source": "a", "relation": "r", "target": "b"}]},
            "endpoint 'b' is not a node",
        )

    def test_duplicate_edge(self) -> None:
        edge = {"source": "a", "relation": "r", "target": "a"}
        self.assertInvalid(
            {"nodes": [{"id": "a"}], "edges": [edge, dict(edge)]}, "duplicate edge"
        )

    def test_after_snapshot_is_validated(self) -> None:
        with self.assertRaisesRegex(ValueError, "after: duplicate node"):
            diffOntologySnapshots({}, {"nodes": [{"id": "a"}, {"id": "a"}]})


if __name__ == "__main__":
    unittest.main()
