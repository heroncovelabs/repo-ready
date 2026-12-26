import copy
import unittest

from repo_ready.json_patch_engine_d26o7a_176 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_root_and_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0/"), ["a", "0", ""])

    def test_unescaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~", "/a~2", 5):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)

    def test_resolve_dicts_and_lists_without_mutation(self) -> None:
        doc = {"a/b": [{"m~n": 1}], "": 2}
        snapshot = copy.deepcopy(doc)
        self.assertEqual(resolve_pointer(doc, "/a~1b/0/m~0n"), 1)
        self.assertEqual(resolve_pointer(doc, "/"), 2)
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(doc, snapshot)

    def test_resolve_errors(self) -> None:
        doc = {"a": [1, 2], "s": "x"}
        for pointer in ("/missing", "/a/2", "/a/-", "/a/01", "/a/-1", "/a/x", "/s/0"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/b", "value": None},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4], "b": None})
        self.assertEqual(doc, {"a": [1, 3]})

    def test_add_replaces_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2, 3]},
            [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}],
        )
        self.assertEqual(result, {"b": [1, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2]},
            [{"op": "replace", "path": "/a", "value": {"x": 1}}, {"op": "replace", "path": "/b/0", "value": 9}],
        )
        self.assertEqual(result, {"a": {"x": 1}, "b": [9, 2]})

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
                {"op": "move", "from": "/a", "path": "/a"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": "c"}], "n": 1, "f": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "c"}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/f", "value": 1}])

    def test_values_are_copied_from_patch(self) -> None:
        value = {"x": 1}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"] = 2
        self.assertEqual(value, {"x": 1})


class TestAtomicityAndErrors(unittest.TestCase):
    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_rollback_after_failed_operation(self) -> None:
        doc = {"a": [1]}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "add", "path": "/a/0", "value": 0}, {"op": "remove", "path": "/zz"}])
        self.assertEqual(doc, {"a": [1]})

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for patch in (
            [{"op": "add", "path": "/a/3", "value": 0}],
            [{"op": "add", "path": "/a/01", "value": 0}],
            [{"op": "replace", "path": "/a/2", "value": 0}],
            [{"op": "remove", "path": "/a/-"}],
            [{"op": "remove", "path": "/a/-1"}],
        ):
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, patch)

    def test_missing_parents(self) -> None:
        for patch in (
            [{"op": "add", "path": "/x/y", "value": 1}],
            [{"op": "add", "path": "/s/y", "value": 1}],
            [{"op": "copy", "from": "/x", "path": "/y"}],
            [{"op": "replace", "path": "/x", "value": 1}],
        ):
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError):
                    apply_patch({"s": "str"}, patch)

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "", "path": "/a"}])
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_malformed_operations(self) -> None:
        for patch in (
            {"op": "add"},
            ["not-an-object"],
            [{"op": "frobnicate", "path": "/a"}],
            [{"op": "add", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            [{"op": "remove", "path": "a"}],
            [{"op": "remove", "path": ""}],
        ):
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError):
                    apply_patch({"a": 1}, patch)


if __name__ == "__main__":
    unittest.main()
