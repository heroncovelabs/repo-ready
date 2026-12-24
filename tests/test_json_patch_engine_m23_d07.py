import copy
import unittest

from repo_ready.json_patch_engine_m23_d07 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPatch(unittest.TestCase):
    def test_add(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "", "value": 5}]), 5)

    def test_remove(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2], [{"op": "remove", "path": "/0"}]), [2])

    def test_replace(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 9}]), {"a": 9})
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_move_copy(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}]), {"b": 1})
        res = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        res["b"].append(2)
        self.assertEqual(res["a"], [1])

    def test_test_op(self) -> None:
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])

    def test_atomic_rollback(self) -> None:
        doc = {"a": 1}
        orig = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "test", "path": "/a", "value": 99},
            ])
        self.assertEqual(doc, orig)

    def test_escaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(resolve_pointer({"a/b": {"m~n": 3}}, "/a~1b/m~0n"), 3)
        self.assertEqual(parse_pointer("/~01"), ["~1"])
        with self.assertRaises(JsonPatchError):
            parse_pointer("/a~2")
        with self.assertRaises(JsonPatchError):
            parse_pointer("/a~")
        with self.assertRaises(JsonPatchError):
            parse_pointer("a")

    def test_edge_errors(self) -> None:
        bad = [
            [{"op": "add", "path": "/x/y", "value": 1}],
            [{"op": "remove", "path": ""}],
            [{"op": "move", "from": "/a", "path": "/a/b"}],
            [{"op": "bogus", "path": "/a"}],
            [{"op": "add", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            ["x"],
        ]
        for patch in bad:
            with self.assertRaises(JsonPatchError, msg=str(patch)):
                apply_patch({"a": {"c": 1}}, patch)
        for p in ("/5", "/01", "/-1", "/x"):
            with self.assertRaises(JsonPatchError, msg=p):
                apply_patch([1], [{"op": "add", "path": p, "value": 1}])
        for p in ("/-", "/3"):
            with self.assertRaises(JsonPatchError, msg=p):
                apply_patch([1], [{"op": "remove", "path": p}])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, "nope")

    def test_input_not_mutated(self) -> None:
        doc = {"a": [1, 2]}
        res = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 3}])
        self.assertEqual(doc, {"a": [1, 2]})
        self.assertEqual(res, {"a": [1, 2, 3]})


if __name__ == "__main__":
    unittest.main()
