import copy
import unittest

from repo_ready.json_patch_engine_d27n2_063 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_escaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer("~01" if False else "/~01"), ["~1"])
        self.assertEqual(parse_pointer(""), [])

    def test_invalid(self) -> None:
        for bad in ("a", "/a~2", "/a~", 5):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)

    def test_resolve(self) -> None:
        doc = {"a/b": [1, {"~": 2}]}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/~0"), 2)
        self.assertEqual(resolve_pointer(doc, ""), doc)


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
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 9}]), {"a": 9})
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 5}]), [1, 5])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)

    def test_move(self) -> None:
        self.assertEqual(
            apply_patch({"a": {"b": 1}, "c": {}}, [{"op": "move", "from": "/a/b", "path": "/c/d"}]),
            {"a": {}, "c": {"d": 1}},
        )

    def test_copy_is_independent(self) -> None:
        out = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}, {"op": "add", "path": "/b/-", "value": 2}])
        self.assertEqual(out, {"a": [1], "b": [1, 2]})

    def test_test(self) -> None:
        doc = {"a": [1, {"b": None}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": None}]), doc)
        for value in (2, True):
            with self.assertRaises(JsonPatchError):
                apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2 if value == 2 else True}])

    def test_bool_not_equal_int(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])


class TestAtomicity(unittest.TestCase):
    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": [1, 2], "b": 1}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_input_not_mutated_on_success(self) -> None:
        doc = {"a": [1]}
        value = {"x": 1}
        out = apply_patch(doc, [{"op": "add", "path": "/b", "value": value}])
        out["b"]["x"] = 2
        self.assertEqual(doc, {"a": [1]})
        self.assertEqual(value, {"x": 1})


class TestErrors(unittest.TestCase):
    def check(self, doc, patch) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)

    def test_bad_indices(self) -> None:
        self.check([1], [{"op": "add", "path": "/2", "value": 0}])
        self.check([1], [{"op": "add", "path": "/01", "value": 0}])
        self.check([1], [{"op": "add", "path": "/-1", "value": 0}])
        self.check([1], [{"op": "add", "path": "/x", "value": 0}])
        self.check([1], [{"op": "remove", "path": "/1"}])
        self.check([1], [{"op": "remove", "path": "/-"}])
        self.check([1], [{"op": "replace", "path": "/1", "value": 0}])

    def test_missing_parent_and_target(self) -> None:
        self.check({}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.check({}, [{"op": "remove", "path": "/a"}])
        self.check({}, [{"op": "replace", "path": "/a", "value": 1}])
        self.check({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.check({}, [{"op": "copy", "from": "/a", "path": "/b"}])

    def test_move_into_descendant(self) -> None:
        self.check({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_to_self_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_malformed_ops(self) -> None:
        self.check({}, "nope")
        self.check({}, [1])
        self.check({}, [{"op": "bogus", "path": ""}])
        self.check({}, [{"op": "add", "path": "/a"}])
        self.check({}, [{"op": "move", "path": "/a"}])
        self.check({}, [{"op": "remove"}])
        self.check({"a": 1}, [{"op": "remove", "path": ""}])


if __name__ == "__main__":
    unittest.main()
