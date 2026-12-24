import copy
import unittest

from repo_ready.json_patch_engine_m23_b07 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_escaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        doc = {"a/b": {"m~n": 1}}
        self.assertEqual(resolve_pointer(doc, "/a~1b/m~0n"), 1)

    def test_bad_pointers(self) -> None:
        for p in ("a", "/a~2", "/a~"):
            with self.assertRaises(JsonPatchError):
                parse_pointer(p)


class TestOps(unittest.TestCase):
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
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 7}]), [1, 7])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_move(self) -> None:
        self.assertEqual(
            apply_patch({"a": {"b": 1}, "c": {}}, [{"op": "move", "from": "/a/b", "path": "/c/d"}]),
            {"a": {}, "c": {"d": 1}},
        )

    def test_copy(self) -> None:
        out = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(out, {"a": [1], "b": [1]})
        out["b"].append(2)
        self.assertEqual(out["a"], [1])

    def test_test(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": 2}]), doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": 3}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])


class TestAtomicity(unittest.TestCase):
    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": 1}
        orig = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [
                    {"op": "add", "path": "/b", "value": 2},
                    {"op": "remove", "path": "/a"},
                    {"op": "test", "path": "/b", "value": 99},
                ],
            )
        self.assertEqual(doc, orig)

    def test_input_not_mutated_on_success(self) -> None:
        doc = {"a": [1]}
        out = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(doc, {"a": [1]})
        self.assertEqual(out, {"a": [1, 2]})


class TestErrors(unittest.TestCase):
    def check(self, doc, op) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [op])

    def test_bad_indices(self) -> None:
        self.check([1], {"op": "add", "path": "/3", "value": 0})
        self.check([1], {"op": "add", "path": "/01", "value": 0})
        self.check([1], {"op": "add", "path": "/x", "value": 0})
        self.check([1], {"op": "add", "path": "/-1", "value": 0})
        self.check([1], {"op": "remove", "path": "/1"})
        self.check([1], {"op": "remove", "path": "/-"})

    def test_missing_parent(self) -> None:
        self.check({}, {"op": "add", "path": "/a/b", "value": 1})
        self.check({"a": 1}, {"op": "add", "path": "/a/b", "value": 1})
        self.check({}, {"op": "remove", "path": "/a"})

    def test_move_into_descendant(self) -> None:
        self.check({"a": {"b": {}}}, {"op": "move", "from": "/a", "path": "/a/b/c"})

    def test_move_to_self_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_malformed_ops(self) -> None:
        self.check({}, {"op": "bogus", "path": "/a"})
        self.check({}, {"op": "add", "path": "/a"})
        self.check({}, {"op": "remove", "path": "/a", "extra": 1})
        self.check({}, {"op": "move", "path": "/a"})
        self.check({}, "add")
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})


if __name__ == "__main__":
    unittest.main()
