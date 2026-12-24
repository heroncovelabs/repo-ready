import copy
import unittest

from repo_ready.json_patch_engine_d24e1_019 import (
    JsonPatchError,
    JsonPatchTestFailed,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve,
)


class TestPointer(unittest.TestCase):
    def test_escaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        doc = {"a/b": {"m~n": 1}}
        self.assertEqual(resolve(doc, "/a~1b/m~0n"), 1)

    def test_bad_pointers(self) -> None:
        for p in ("a", "/~", "/~2"):
            with self.assertRaises(JsonPointerError):
                parse_pointer(p)


class TestOps(unittest.TestCase):
    def test_add(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": 1}]), {"a": 1})
        self.assertEqual(
            apply_patch({"l": [1, 3]}, [{"op": "add", "path": "/l/1", "value": 2}]),
            {"l": [1, 2, 3]},
        )
        self.assertEqual(
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/-", "value": 2}]), {"l": [1, 2]}
        )
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_replace(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 2}]), {"a": 2}
        )
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 9}]), [1, 9])
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_move(self) -> None:
        self.assertEqual(
            apply_patch({"a": {"b": 1}, "c": {}}, [{"op": "move", "from": "/a/b", "path": "/c/d"}]),
            {"a": {}, "c": {"d": 1}},
        )
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/2"}]), [2, 3, 1]
        )

    def test_copy_is_deep(self) -> None:
        out = apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        out["b"]["x"].append(2)
        self.assertEqual(out["a"], {"x": [1]})

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": 2}]), doc)
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": 3}])
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])


class TestAtomicity(unittest.TestCase):
    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": 1, "l": [1]}
        orig = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/a"},
            {"op": "test", "path": "/b", "value": 99},
        ]
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch(doc, patch)
        self.assertEqual(doc, orig)

    def test_input_not_mutated_on_success(self) -> None:
        doc = {"a": {"b": [1]}}
        orig = copy.deepcopy(doc)
        value = {"z": [1]}
        out = apply_patch(doc, [{"op": "add", "path": "/c", "value": value}])
        out["c"]["z"].append(2)
        self.assertEqual(doc, orig)
        self.assertEqual(value, {"z": [1]})


class TestEdgeErrors(unittest.TestCase):
    def fails(self, doc, op, exc=JsonPatchError) -> None:
        with self.assertRaises(exc):
            apply_patch(doc, [op])

    def test_invalid_indices(self) -> None:
        for tok in ("2", "-1", "01", "x", "-", "1.0"):
            self.fails([1], {"op": "replace", "path": "/" + tok, "value": 0}, JsonPointerError)
        self.fails([1], {"op": "add", "path": "/3", "value": 0}, JsonPointerError)
        self.fails([1], {"op": "remove", "path": "/1"}, JsonPointerError)

    def test_missing_parent(self) -> None:
        self.fails({}, {"op": "add", "path": "/a/b", "value": 1}, JsonPointerError)
        self.fails({"a": 1}, {"op": "add", "path": "/a/b", "value": 1}, JsonPointerError)
        self.fails({}, {"op": "remove", "path": "/a"}, JsonPointerError)

    def test_move_into_descendant(self) -> None:
        self.fails({"a": {"b": {}}}, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.fails({"a": {}}, {"op": "move", "from": "", "path": "/a"})

    def test_move_same_path_noop(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1}
        )

    def test_malformed_ops(self) -> None:
        self.fails({}, {"op": "bogus", "path": "/a"})
        self.fails({}, {"op": "add", "path": "/a"})
        self.fails({}, {"op": "move", "path": "/a"})
        self.fails({}, {"op": "remove"})
        self.fails({}, {"op": "remove", "path": ""})
        with self.assertRaises(JsonPatchError):
            apply_patch({}, "nope")


if __name__ == "__main__":
    unittest.main()
