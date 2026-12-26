import copy
import unittest

from repo_ready.json_patch_engine_d26o8a_061 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_escapes(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer(""), [])
        doc = {"a/b": {"m~n": 5}}
        self.assertEqual(resolve_pointer(doc, "/a~1b/m~0n"), 5)

    def test_bad_pointers(self) -> None:
        for p in ("a", "/a~2", "/a~"):
            with self.assertRaises(JsonPatchError):
                parse_pointer(p)


class TestOps(unittest.TestCase):
    def test_add_remove_replace(self) -> None:
        doc = {"a": [1, 2], "b": 1}
        orig = copy.deepcopy(doc)
        out = apply_patch(doc, [
            {"op": "add", "path": "/a/1", "value": 9},
            {"op": "add", "path": "/a/-", "value": 7},
            {"op": "remove", "path": "/b"},
            {"op": "replace", "path": "/a/0", "value": 0},
        ])
        self.assertEqual(out, {"a": [0, 9, 2, 7]})
        self.assertEqual(doc, orig)

    def test_root_replace(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": [1]}]), [1])

    def test_move_copy_test(self) -> None:
        out = apply_patch({"a": {"x": [1]}, "b": 0}, [
            {"op": "copy", "path": "/c", "from": "/a"},
            {"op": "move", "path": "/d", "from": "/a/x"},
            {"op": "test", "path": "/d", "value": [1]},
        ])
        self.assertEqual(out, {"a": {}, "b": 0, "c": {"x": [1]}, "d": [1]})
        out["c"]["x"].append(2)
        self.assertEqual(out["d"], [1])

    def test_test_bool_vs_int(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "test", "path": "/a", "value": 99},
            ])
        self.assertEqual(doc, {"a": 1})


class TestErrors(unittest.TestCase):
    def check(self, doc, op) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [op])

    def test_edges(self) -> None:
        self.check([1], {"op": "add", "path": "/5", "value": 1})
        self.check([1], {"op": "add", "path": "/01", "value": 1})
        self.check([1], {"op": "add", "path": "/x", "value": 1})
        self.check([1], {"op": "remove", "path": "/1"})
        self.check([1], {"op": "remove", "path": "/-"})
        self.check([1], {"op": "replace", "path": "/1", "value": 1})
        self.check({}, {"op": "add", "path": "/a/b", "value": 1})
        self.check({}, {"op": "remove", "path": "/a"})
        self.check({}, {"op": "remove", "path": ""})
        self.check({}, {"op": "replace", "path": "/a", "value": 1})
        self.check({}, {"op": "add", "path": "/a"})
        self.check({}, {"op": "bogus", "path": "/a"})
        self.check({}, {"op": "move", "path": "/a"})
        self.check({"a": 1}, {"op": "copy", "path": "/b", "from": "/zz"})
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})

    def test_move_into_descendant(self) -> None:
        self.check({"a": {"b": 1}}, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.check({"a": {"b": 1}}, {"op": "move", "from": "", "path": "/a"})

    def test_move_same_path_and_sibling_prefix(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})
        out = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(out, {"ab": 1})


if __name__ == "__main__":
    unittest.main()
