import copy
import unittest

from repo_ready.json_patch_engine_d24a6_107 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_escaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/c~0d/~01"), ["a/b", "c~d", "~1"])
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(resolve_pointer({"a/b": {"~": 1}}, "/a~1b/~0"), 1)

    def test_invalid(self) -> None:
        for bad in ("a", "/a~2", "/a~"):
            with self.assertRaises(JsonPatchError):
                parse_pointer(bad)


class TestOps(unittest.TestCase):
    def test_add(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2], [{"op": "remove", "path": "/0"}]), [2])

    def test_replace(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 9}]), [1, 9])

    def test_move(self) -> None:
        self.assertEqual(
            apply_patch({"a": {"b": 1}, "c": []}, [{"op": "move", "from": "/a/b", "path": "/c/-"}]),
            {"a": {}, "c": [1]},
        )

    def test_copy(self) -> None:
        out = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(out, {"a": [1], "b": [1]})
        out["b"].append(2)
        self.assertEqual(out["a"], [1])

    def test_test(self) -> None:
        doc = {"a": [1, 2], "t": True}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a/1", "value": 2}]), doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/a/1", "value": 3}])
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/t", "value": 1}])


class TestAtomicity(unittest.TestCase):
    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": 1, "l": [1]}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/a"},
            {"op": "test", "path": "/b", "value": 99},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_input_not_mutated_on_success(self) -> None:
        doc = {"a": {"b": [1]}}
        before = copy.deepcopy(doc)
        value = {"x": [1]}
        out = apply_patch(doc, [{"op": "add", "path": "/c", "value": value}])
        out["c"]["x"].append(2)
        self.assertEqual(doc, before)
        self.assertEqual(value, {"x": [1]})


class TestErrors(unittest.TestCase):
    def check(self, doc, op) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [op])

    def test_bad_indices(self) -> None:
        self.check([1], {"op": "add", "path": "/3", "value": 0})
        self.check([1], {"op": "add", "path": "/01", "value": 0})
        self.check([1], {"op": "add", "path": "/-1", "value": 0})
        self.check([1], {"op": "add", "path": "/x", "value": 0})
        self.check([1], {"op": "remove", "path": "/1"})
        self.check([1], {"op": "remove", "path": "/-"})
        self.check([1], {"op": "replace", "path": "/1", "value": 0})

    def test_missing_parent_and_target(self) -> None:
        self.check({}, {"op": "add", "path": "/a/b", "value": 1})
        self.check({}, {"op": "remove", "path": "/a"})
        self.check({}, {"op": "replace", "path": "/a", "value": 1})
        self.check({"a": 1}, {"op": "add", "path": "/a/b", "value": 1})
        self.check({}, {"op": "copy", "from": "/x", "path": "/y"})

    def test_move_into_descendant(self) -> None:
        self.check({"a": {"b": {}}}, {"op": "move", "from": "/a", "path": "/a/b/c"})

    def test_malformed_ops(self) -> None:
        self.check({}, {"op": "bogus", "path": "/a"})
        self.check({}, {"op": "add", "path": "/a"})
        self.check({}, {"op": "move", "path": "/a"})
        self.check({"a": 1}, {"op": "remove", "path": ""})
        self.check({}, "nope")
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})


if __name__ == "__main__":
    unittest.main()
