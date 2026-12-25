import copy
import unittest

from repo_ready.json_patch_engine_d25o2_161 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_root_pointer(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        doc = {"a": 1}
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_unescaping_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_empty_token(self) -> None:
        self.assertEqual(resolve_pointer({"": 5}, "/"), 5)

    def test_traverses_dicts_and_lists(self) -> None:
        doc = {"a/b": [{"c~d": 1}, {"e": [10, 20]}]}
        self.assertEqual(resolve_pointer(doc, "/a~1b/0/c~0d"), 1)
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/e/1"), 20)

    def test_resolve_does_not_mutate(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        before = copy.deepcopy(doc)
        resolve_pointer(doc, "/a/1/b")
        self.assertEqual(doc, before)

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~", "/a~2", "/~x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)

    def test_invalid_indices(self) -> None:
        doc = {"a": [1, 2]}
        for pointer in ("/a/01", "/a/-1", "/a/+1", "/a/x", "/a/2", "/a/-"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(doc, pointer)

    def test_missing_member_and_scalar_traversal(self) -> None:
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": 1}, "/b")
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": 1}, "/a/b")


class TestOperations(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/b", "value": {"c": 1}},
                {"op": "add", "path": "/a/4", "value": 5},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4, 5], "b": {"c": 1}})
        self.assertEqual(doc, {"a": [1, 3]})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": [1, 2, 3], "b": 1},
            [{"op": "remove", "path": "/a/1"}, {"op": "remove", "path": "/b"}],
        )
        self.assertEqual(result, {"a": [1, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": [1, 2], "b": 1},
            [
                {"op": "replace", "path": "/a/0", "value": 9},
                {"op": "replace", "path": "/b", "value": None},
            ],
        )
        self.assertEqual(result, {"a": [9, 2], "b": None})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)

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
        result = apply_patch({"a": {"b": [1]}}, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        self.assertIsNot(result["a"], result["c"])

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": "x"}], "n": 1}
        self.assertEqual(
            apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "x"}]}]), doc
        )
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/n", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": "y"}])

    def test_escaped_paths(self) -> None:
        result = apply_patch(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "move", "from": "/m~0n", "path": "/x~1y"},
            ],
        )
        self.assertEqual(result, {"a/b": 10, "x/y": 2})

    def test_added_value_is_copied(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class TestAtomicity(unittest.TestCase):
    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        before = copy.deepcopy(doc)
        with self.assertRaisesRegex(JsonPatchError, "operation 2"):
            apply_patch(
                doc,
                [
                    {"op": "add", "path": "/a/-", "value": 3},
                    {"op": "remove", "path": "/b/c"},
                    {"op": "test", "path": "/a/0", "value": 99},
                ],
            )
        self.assertEqual(doc, before)

    def test_rollback_after_failed_remove(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "replace", "path": "/a", "value": 2}, {"op": "remove", "path": "/zz"}])
        self.assertEqual(doc, {"a": 1})


class TestErrors(unittest.TestCase):
    def assertPatchFails(self, doc, patch) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)

    def test_invalid_array_indices(self) -> None:
        self.assertPatchFails([1], [{"op": "add", "path": "/2", "value": 0}])
        self.assertPatchFails([1], [{"op": "add", "path": "/01", "value": 0}])
        self.assertPatchFails([1], [{"op": "remove", "path": "/1"}])
        self.assertPatchFails([1], [{"op": "remove", "path": "/-"}])
        self.assertPatchFails([1], [{"op": "replace", "path": "/-1", "value": 0}])

    def test_missing_parent(self) -> None:
        self.assertPatchFails({}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.assertPatchFails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.assertPatchFails({}, [{"op": "copy", "from": "/x", "path": "/y"}])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "", "path": "/a"}])
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_move_to_sibling_with_shared_name_prefix(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_replace_or_remove_missing_target(self) -> None:
        self.assertPatchFails({}, [{"op": "replace", "path": "/a", "value": 1}])
        self.assertPatchFails({}, [{"op": "remove", "path": "/a"}])
        self.assertPatchFails({}, [{"op": "remove", "path": ""}])

    def test_malformed_operations(self) -> None:
        self.assertPatchFails({}, {"op": "add", "path": "/a", "value": 1})
        self.assertPatchFails({}, ["add"])
        self.assertPatchFails({}, [{"op": "frobnicate", "path": "/a"}])
        self.assertPatchFails({}, [{"op": "add", "value": 1}])
        self.assertPatchFails({}, [{"op": "add", "path": "/a"}])
        self.assertPatchFails({}, [{"op": "move", "path": "/a"}])
        self.assertPatchFails({}, [{"op": "add", "path": 3, "value": 1}])


if __name__ == "__main__":
    unittest.main()
