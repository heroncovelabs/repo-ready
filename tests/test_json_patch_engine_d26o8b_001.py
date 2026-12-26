import copy
import unittest

from repo_ready.json_patch_engine_d26o8b_001 import (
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
    def test_add(self) -> None:
        doc = {"a": [1, 2]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/a/1", "value": 9}]), {"a": [1, 9, 2]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 3}]), {"a": [1, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "", "value": 1}]), 1)
        self.assertEqual(doc, {"a": [1, 2]})

    def test_remove(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2], [{"op": "remove", "path": "/0"}]), [2])

    def test_replace(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 2}]), {"a": 2})
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 2}])

    def test_move(self) -> None:
        self.assertEqual(
            apply_patch({"a": {"b": 1}, "c": 2}, [{"op": "move", "from": "/a/b", "path": "/d"}]),
            {"a": {}, "c": 2, "d": 1},
        )

    def test_copy_is_deep(self) -> None:
        out = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        out["b"].append(2)
        self.assertEqual(out["a"], [1])

    def test_test_op(self) -> None:
        apply_patch({"a": [1, {"b": 2}]}, [{"op": "test", "path": "/a", "value": [1, {"b": 2}]}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])


class TestAtomic(unittest.TestCase):
    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": 1}
        orig = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "test", "path": "/a", "value": 99},
            ])
        self.assertEqual(doc, orig)


class TestErrors(unittest.TestCase):
    def bad(self, doc, op) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [op])

    def test_edges(self) -> None:
        self.bad([1], {"op": "add", "path": "/2", "value": 0})
        self.bad([1], {"op": "add", "path": "/01", "value": 0})
        self.bad([1], {"op": "add", "path": "/x", "value": 0})
        self.bad([1], {"op": "add", "path": "/-1", "value": 0})
        self.bad([1], {"op": "remove", "path": "/1"})
        self.bad([1], {"op": "remove", "path": "/-"})
        self.bad({}, {"op": "add", "path": "/a/b", "value": 0})
        self.bad({"a": 1}, {"op": "add", "path": "/a/b", "value": 0})
        self.bad({}, {"op": "remove", "path": ""})
        self.bad({}, {"op": "bogus", "path": ""})
        self.bad({}, {"op": "add", "path": "/a"})
        self.bad({}, {"op": "move", "path": "/a"})

    def test_move_into_descendant(self) -> None:
        self.bad({"a": {"b": 1}}, {"op": "move", "from": "/a", "path": "/a/c"})

    def test_move_same_path_ok(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_sibling_prefix_move_ok(self) -> None:
        out = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(out, {"ab": 1})


if __name__ == "__main__":
    unittest.main()
