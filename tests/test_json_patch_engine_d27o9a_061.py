import copy
import unittest

from repo_ready.json_patch_engine_d27o9a_061 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_escaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])
        self.assertEqual(parse_pointer(""), [])
        doc = {"a/b": {"m~n": 5}}
        self.assertEqual(resolve_pointer(doc, "/a~1b/m~0n"), 5)

    def test_invalid(self) -> None:
        for p in ("a", "/a~2", "/a~"):
            with self.assertRaises(JsonPatchError):
                parse_pointer(p)


class TestOps(unittest.TestCase):
    def test_add_replace_remove(self) -> None:
        doc = {"a": [1, 2], "b": 1}
        orig = copy.deepcopy(doc)
        out = apply_patch(doc, [
            {"op": "add", "path": "/a/1", "value": 9},
            {"op": "add", "path": "/a/-", "value": 7},
            {"op": "replace", "path": "/b", "value": 2},
            {"op": "remove", "path": "/a/0"},
        ])
        self.assertEqual(out, {"a": [9, 2, 7], "b": 2})
        self.assertEqual(doc, orig)

    def test_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])
        self.assertEqual(apply_patch(1, [{"op": "replace", "path": "", "value": 2}]), 2)

    def test_move_copy(self) -> None:
        doc = {"a": {"x": 1}, "b": []}
        out = apply_patch(doc, [
            {"op": "copy", "from": "/a", "path": "/b/0"},
            {"op": "move", "from": "/a/x", "path": "/c"},
        ])
        self.assertEqual(out, {"a": {}, "b": [{"x": 1}], "c": 1})
        out["b"][0]["x"] = 5
        self.assertEqual(doc["a"]["x"], 1)

    def test_test_op(self) -> None:
        apply_patch({"a": [1]}, [{"op": "test", "path": "/a", "value": [1]}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_atomic_rollback(self) -> None:
        doc = {"a": 1}
        orig = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "test", "path": "/a", "value": 99},
            ])
        self.assertEqual(doc, orig)


class TestErrors(unittest.TestCase):
    def check(self, doc, op) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [op])

    def test_array_indices(self) -> None:
        d = {"a": [1, 2]}
        self.check(d, {"op": "add", "path": "/a/3", "value": 0})
        self.check(d, {"op": "add", "path": "/a/01", "value": 0})
        self.check(d, {"op": "add", "path": "/a/-1", "value": 0})
        self.check(d, {"op": "add", "path": "/a/x", "value": 0})
        self.check(d, {"op": "remove", "path": "/a/2"})
        self.check(d, {"op": "remove", "path": "/a/-"})
        self.check(d, {"op": "replace", "path": "/a/2", "value": 0})

    def test_missing_parent_and_target(self) -> None:
        self.check({}, {"op": "add", "path": "/a/b", "value": 1})
        self.check({}, {"op": "remove", "path": "/a"})
        self.check({}, {"op": "replace", "path": "/a", "value": 1})
        self.check({"a": 1}, {"op": "add", "path": "/a/b", "value": 1})
        self.check({}, {"op": "copy", "from": "/x", "path": "/y"})
        self.check({"a": 1}, {"op": "remove", "path": ""})

    def test_move_into_descendant(self) -> None:
        self.check({"a": {"b": {}}}, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.check({"a": {}}, {"op": "move", "from": "", "path": "/a"})

    def test_move_same_path(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_malformed(self) -> None:
        self.check({}, {"op": "bogus", "path": "/a"})
        self.check({}, {"op": "add", "path": "/a"})
        self.check({}, {"op": "move", "path": "/a"})
        self.check({}, {"path": "/a"})
        self.check({}, "x")
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})


if __name__ == "__main__":
    unittest.main()
