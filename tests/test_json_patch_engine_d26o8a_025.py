import copy
import unittest

from repo_ready.json_patch_engine_d26o8a_025 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestJsonPointer(unittest.TestCase):
    def test_root_pointer_has_no_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_empty_token_refers_to_empty_key(self) -> None:
        self.assertEqual(resolve_pointer({"": 1}, "/"), 1)

    def test_traverses_dicts_and_lists(self) -> None:
        doc = {"a": [{"b": 1}, {"c/d": 2, "e~f": 3}]}
        snapshot = copy.deepcopy(doc)
        self.assertEqual(resolve_pointer(doc, "/a/0/b"), 1)
        self.assertEqual(resolve_pointer(doc, "/a/1/c~1d"), 2)
        self.assertEqual(resolve_pointer(doc, "/a/1/e~0f"), 3)
        self.assertEqual(doc, snapshot)

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a/b", "/a~2", "/a~"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_rejects_invalid_array_tokens(self) -> None:
        for pointer in ("/01", "/-", "/-1", "/x", "/3"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer([0, 1, 2], pointer)

    def test_rejects_traversal_into_scalar(self) -> None:
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": 1}, "/a/b")


class TestOperations(unittest.TestCase):
    def test_add_object_member_and_array_elements(self) -> None:
        doc = {"list": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/new", "value": "x"},
                {"op": "add", "path": "/list/1", "value": 2},
                {"op": "add", "path": "/list/-", "value": 4},
                {"op": "add", "path": "/list/4", "value": 5},
            ],
        )
        self.assertEqual(result, {"list": [1, 2, 3, 4, 5], "new": "x"})
        self.assertEqual(doc, {"list": [1, 3]})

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
            [{"op": "replace", "path": "/a", "value": 9}, {"op": "replace", "path": "/b/0", "value": 0}],
        )
        self.assertEqual(result, {"a": 9, "b": [0, 2]})

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"b": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/c"},
                {"op": "add", "path": "/c/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_operation(self) -> None:
        doc = {"a/b": [1, {"c": None}], "~": True}
        patch = [
            {"op": "test", "path": "/a~1b", "value": [1, {"c": None}]},
            {"op": "test", "path": "/~0", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_added_value_is_not_shared_with_patch(self) -> None:
        value = {"x": []}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(1)
        self.assertEqual(value, {"x": []})


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 3},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, snapshot)

    def test_failure_midway_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "add", "path": "/a/c", "value": 2}, {"op": "remove", "path": "/zz"}])
        self.assertEqual(doc, {"a": {"b": 1}})


class TestEdgeErrors(unittest.TestCase):
    def assertPatchFails(self, doc, operation) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [operation])

    def test_missing_parent(self) -> None:
        self.assertPatchFails({}, {"op": "add", "path": "/a/b", "value": 1})

    def test_add_index_out_of_range(self) -> None:
        self.assertPatchFails([1], {"op": "add", "path": "/2", "value": 1})

    def test_add_with_leading_zero_index(self) -> None:
        self.assertPatchFails([1, 2], {"op": "add", "path": "/01", "value": 1})

    def test_remove_and_replace_reject_end_marker(self) -> None:
        self.assertPatchFails([1], {"op": "remove", "path": "/-"})
        self.assertPatchFails([1], {"op": "replace", "path": "/-", "value": 0})

    def test_remove_missing_member_and_root(self) -> None:
        self.assertPatchFails({}, {"op": "remove", "path": "/a"})
        self.assertPatchFails({}, {"op": "remove", "path": ""})

    def test_replace_missing_member(self) -> None:
        self.assertPatchFails({}, {"op": "replace", "path": "/a", "value": 1})

    def test_move_into_own_descendant(self) -> None:
        self.assertPatchFails({"a": {"b": {}}}, {"op": "move", "from": "/a", "path": "/a/b/c"})

    def test_move_and_copy_missing_source(self) -> None:
        self.assertPatchFails({}, {"op": "move", "from": "/x", "path": "/y"})
        self.assertPatchFails({}, {"op": "copy", "from": "/x", "path": "/y"})

    def test_add_into_scalar_parent(self) -> None:
        self.assertPatchFails({"a": 1}, {"op": "add", "path": "/a/b", "value": 1})

    def test_malformed_operations(self) -> None:
        self.assertPatchFails({}, {"op": "bogus", "path": "/a"})
        self.assertPatchFails({}, {"op": "add", "path": "/a"})
        self.assertPatchFails({}, {"op": "move", "path": "/a"})
        self.assertPatchFails({}, {"op": "add", "value": 1})
        self.assertPatchFails({}, "not an operation")

    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})


if __name__ == "__main__":
    unittest.main()
