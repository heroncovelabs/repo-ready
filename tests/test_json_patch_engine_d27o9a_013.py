import copy
import unittest

from repo_ready.json_patch_engine_d27o9a_013 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestJsonPatch(unittest.TestCase):
    def test_add(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})
        self.assertEqual(apply_patch([1, 2], [{"op": "add", "path": "/1", "value": 9}]), [1, 9, 2])
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 9}]), [1, 9])
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "", "value": 3}]), 3)

    def test_remove_replace(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2], [{"op": "remove", "path": "/0"}]), [2])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_move_copy(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}]), {"b": 1})
        doc = {"a": [1]}
        out = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
        out["b"].append(2)
        self.assertEqual(out["a"], [1])

    def test_test_op_and_rollback(self) -> None:
        doc = {"a": 1}
        orig = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "add", "path": "/b", "value": 2}, {"op": "test", "path": "/a", "value": 2}])
        self.assertEqual(doc, orig)
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": 1}]), doc)
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])

    def test_no_mutation(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        orig = copy.deepcopy(doc)
        apply_patch(doc, [{"op": "remove", "path": "/a/1/b"}])
        self.assertEqual(doc, orig)

    def test_escaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(resolve_pointer({"a/b": {"~": 1}}, "/a~1b/~0"), 1)
        self.assertEqual(parse_pointer("/~01"), ["~1"])
        for bad in ("a", "/~2", "/a~"):
            with self.assertRaises(JsonPatchError):
                parse_pointer(bad)

    def test_edge_errors(self) -> None:
        bad = [
            ([1], {"op": "add", "path": "/3", "value": 0}),
            ([1], {"op": "add", "path": "/01", "value": 0}),
            ([1], {"op": "add", "path": "/x", "value": 0}),
            ([1], {"op": "add", "path": "/-1", "value": 0}),
            ([1], {"op": "remove", "path": "/1"}),
            ([1], {"op": "remove", "path": "/-"}),
            ({}, {"op": "add", "path": "/a/b", "value": 0}),
            ({"a": 1}, {"op": "add", "path": "/a/b", "value": 0}),
            ({}, {"op": "remove", "path": ""}),
            ({"a": {}}, {"op": "move", "from": "/a", "path": "/a/b"}),
            ({}, {"op": "bogus", "path": "/a"}),
            ({}, {"op": "add", "path": "/a"}),
            ({}, {"op": "move", "path": "/a"}),
            ({}, "notdict"),
        ]
        for doc, op in bad:
            with self.assertRaises(JsonPatchError, msg=str(op)):
                apply_patch(doc, [op])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})


if __name__ == "__main__":
    unittest.main()
