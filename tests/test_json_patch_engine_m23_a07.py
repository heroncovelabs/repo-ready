import copy
import unittest

from repo_ready.json_patch_engine_m23_a07 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve,
)


class TestJsonPatch(unittest.TestCase):
    def test_add(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "", "value": 5}]), 5)

    def test_remove(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2], [{"op": "remove", "path": "/0"}]), [2])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/x"}])

    def test_replace(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 9}]), {"a": 9})
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 9}])

    def test_move_copy(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}]), {"b": 1})
        doc = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        doc["a"].append(2)
        self.assertEqual(doc["b"], [1])

    def test_move_into_descendant(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_test_op_and_rollback(self) -> None:
        doc = {"a": 1}
        orig = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "test", "path": "/a", "value": 2},
            ])
        self.assertEqual(doc, orig)
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": 1}]), orig)

    def test_escaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(resolve({"a/b": {"m~n": 3}}, "/a~1b/m~0n"), 3)
        with self.assertRaises(JsonPatchError):
            parse_pointer("/a~2")
        with self.assertRaises(JsonPatchError):
            parse_pointer("a")

    def test_edge_errors(self) -> None:
        bad = [
            ([1], {"op": "add", "path": "/5", "value": 0}),
            ([1], {"op": "add", "path": "/01", "value": 0}),
            ([1], {"op": "add", "path": "/x", "value": 0}),
            ([1], {"op": "remove", "path": "/-"}),
            ({}, {"op": "add", "path": "/a/b", "value": 0}),
            ({}, {"op": "remove", "path": ""}),
            ({}, {"op": "bogus", "path": ""}),
            ({}, {"op": "add", "path": "/a"}),
            ({}, {"op": "move", "path": "/a"}),
        ]
        for doc, op in bad:
            with self.assertRaises(JsonPatchError, msg=str(op)):
                apply_patch(doc, [op])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})


if __name__ == "__main__":
    unittest.main()
