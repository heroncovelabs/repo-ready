import json
import unittest

from repo_ready.ontology_utils_knowledge_pack_serializer import (
    BUNDLE_FORMAT,
    KnowledgePackError,
    PRIVATE_REPO,
    PUBLIC_REPO,
    select_knowledge_pack,
    serialize_knowledge_pack,
)

NODES = [
    {"id": "b", "kind": "module", "label": "Beta", "attrs": {"z": 1, "a": [1, 2]}},
    {"id": "a", "kind": "module"},
    {"id": "c", "kind": "tier", "label": "Graded"},
    {"id": "p", "kind": "module", "visibility": PRIVATE_REPO},
]
EDGES = [
    {"source": "b", "target": "a", "relation": "uses"},
    {"source": "a", "target": "c", "relation": "tagged"},
    {"source": "a", "target": "b", "relation": "uses"},
    {"source": "b", "target": "p", "relation": "uses"},
]


class TestSerializer(unittest.TestCase):
    def test_compact_sorted_output(self) -> None:
        out = serialize_knowledge_pack(NODES, EDGES, ["b", "a"])
        self.assertEqual(
            out,
            '{"edges":[{"relation":"uses","source":"a","target":"b"},'
            '{"relation":"uses","source":"b","target":"a"}],'
            '"format":"Graded knowledge pack v1","nodes":['
            '{"id":"a","kind":"module","visibility":"public repo"},'
            '{"attrs":{"a":[1,2],"z":1},"id":"b","kind":"module",'
            '"label":"Beta","visibility":"public repo"}],'
            '"scope":"public repo"}',
        )

    def test_order_independent(self) -> None:
        one = serialize_knowledge_pack(NODES, EDGES, ["a", "b", "c"])
        two = serialize_knowledge_pack(
            list(reversed(NODES)), list(reversed(EDGES)), ["c", "b", "a", "a"]
        )
        self.assertEqual(one, two)

    def test_edges_need_both_endpoints(self) -> None:
        pack = select_knowledge_pack(NODES, EDGES, ["a", "c"])
        self.assertEqual(
            pack["edges"], [{"relation": "tagged", "source": "a", "target": "c"}]
        )

    def test_empty_selection(self) -> None:
        pack = select_knowledge_pack(NODES, EDGES, [])
        self.assertEqual(pack["nodes"], [])
        self.assertEqual(pack["edges"], [])
        self.assertEqual(pack["format"], BUNDLE_FORMAT)

    def test_duplicate_edges_collapse(self) -> None:
        edges = EDGES + [dict(EDGES[0])]
        pack = select_knowledge_pack(NODES, edges, ["a", "b"])
        self.assertEqual(len(pack["edges"]), 2)

    def test_private_repo_gate(self) -> None:
        with self.assertRaises(KnowledgePackError):
            serialize_knowledge_pack(NODES, EDGES, ["p"])
        pack = select_knowledge_pack(NODES, EDGES, ["b", "p"], include_private=True)
        self.assertEqual(pack["scope"], PRIVATE_REPO)
        self.assertEqual(len(pack["edges"]), 1)
        self.assertEqual(
            select_knowledge_pack(NODES, EDGES, ["a"])["scope"], PUBLIC_REPO
        )

    def test_output_round_trips_and_is_ascii(self) -> None:
        nodes = [{"id": "n", "kind": "k", "label": "caf\u00e9"}]
        out = serialize_knowledge_pack(nodes, [], ["n"])
        self.assertTrue(out.isascii())
        self.assertEqual(json.loads(out)["nodes"][0]["label"], "caf\u00e9")
        self.assertEqual(out, json.dumps(json.loads(out), sort_keys=True, separators=(",", ":")).replace("\u00e9", "\\u00e9"))

    def test_input_not_mutated(self) -> None:
        nodes = [{"id": "n", "kind": "k", "attrs": {"x": [1]}}]
        before = json.dumps(nodes, sort_keys=True)
        serialize_knowledge_pack(nodes, [], ["n"])
        self.assertEqual(json.dumps(nodes, sort_keys=True), before)

    def test_empty_attrs_omitted(self) -> None:
        pack = select_knowledge_pack([{"id": "n", "kind": "k", "attrs": {}}], [], ["n"])
        self.assertNotIn("attrs", pack["nodes"][0])


class TestInvalidInput(unittest.TestCase):
    def check(self, nodes, edges, ids, **kw) -> None:
        with self.assertRaises(KnowledgePackError):
            serialize_knowledge_pack(nodes, edges, ids, **kw)

    def test_unknown_selected_id(self) -> None:
        self.check(NODES, EDGES, ["nope"])

    def test_selected_string_rejected(self) -> None:
        self.check(NODES, EDGES, "a")

    def test_blank_selected_id(self) -> None:
        self.check(NODES, EDGES, [" "])
        self.check(NODES, EDGES, [3])

    def test_duplicate_node(self) -> None:
        self.check(NODES + [{"id": "a", "kind": "x"}], [], ["a"])

    def test_bad_nodes(self) -> None:
        self.check(["x"], [], [])
        self.check([{"kind": "k"}], [], [])
        self.check([{"id": "a"}], [], [])
        self.check([{"id": "a", "kind": ""}], [], [])
        self.check([{"id": "a", "kind": "k", "label": 5}], [], [])
        self.check([{"id": "a", "kind": "k", "attrs": []}], [], [])
        self.check([{"id": "a", "kind": "k", "visibility": "other"}], [], [])

    def test_bad_attrs_values(self) -> None:
        self.check([{"id": "a", "kind": "k", "attrs": {"x": float("nan")}}], [], [])
        self.check([{"id": "a", "kind": "k", "attrs": {"x": object()}}], [], [])
        self.check([{"id": "a", "kind": "k", "attrs": {1: "x"}}], [], [])

    def test_bad_edges(self) -> None:
        self.check(NODES, ["x"], [])
        self.check(NODES, [{"source": "a", "target": "b"}], [])
        self.check(NODES, [{"source": "a", "target": "zz", "relation": "r"}], [])


if __name__ == "__main__":
    unittest.main()
