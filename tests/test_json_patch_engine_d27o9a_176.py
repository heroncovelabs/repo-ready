import copy
import unittest

from repo_ready.json_patch_engine_d27o9a_176 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTests(unittest.TestCase):
    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), [])

    def test_unescape_tilde_one_to_slash(self):
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])

    def test_unescape_tilde_zero_to_tilde(self):
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])

    def test_unescape_order_tilde_one_then_tilde_zero(self):
        # "~01" must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_tilde_escape_rejected(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("/a~2")

    def test_trailing_tilde_rejected(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("/a~")

    def test_pointer_without_leading_slash_rejected(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_resolve_dict_and_list(self):
        doc = {"a/b": [10, {"c~d": 5}]}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/c~0d"), 5)

    def test_resolve_missing_key_raises(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/b")

    def test_resolve_array_out_of_range_raises(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": [1]}, "/a/1")

    def test_resolve_traverse_scalar_raises(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/a/b")


class InputNotMutatedTests(unittest.TestCase):
    def test_input_document_unchanged_after_success(self):
        doc = {"a": [1, 2], "b": {"c": 3}}
        snapshot = copy.deepcopy(doc)
        result = apply_patch(doc, [
            {"op": "add", "path": "/a/-", "value": {"x": 1}},
            {"op": "replace", "path": "/b/c", "value": 9},
        ])
        self.assertEqual(doc, snapshot)
        self.assertEqual(result, {"a": [1, 2, {"x": 1}], "b": {"c": 9}})

    def test_result_does_not_share_value_with_patch(self):
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class AddTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": 1}]), {"a": 1})

    def test_add_array_middle(self):
        self.assertEqual(
            apply_patch({"a": [1, 3]}, [{"op": "add", "path": "/a/1", "value": 2}]),
            {"a": [1, 2, 3]},
        )

    def test_add_array_end_with_dash(self):
        self.assertEqual(
            apply_patch({"a": [1]}, [{"op": "add", "path": "/a/-", "value": 2}]),
            {"a": [1, 2]},
        )

    def test_add_array_at_length_index(self):
        self.assertEqual(
            apply_patch({"a": [1]}, [{"op": "add", "path": "/a/1", "value": 2}]),
            {"a": [1, 2]},
        )

    def test_add_root(self):
        self.assertEqual(apply_patch({"x": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_rejects_index_past_end(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1]}, [{"op": "add", "path": "/a/2", "value": 2}])

    def test_add_rejects_negative_index(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1]}, [{"op": "add", "path": "/a/-1", "value": 2}])

    def test_add_rejects_leading_zero_index(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1, 2]}, [{"op": "add", "path": "/a/01", "value": 2}])

    def test_add_rejects_non_numeric_index(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1]}, [{"op": "add", "path": "/a/x", "value": 2}])

    def test_add_rejects_missing_parent(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_rejects_scalar_parent(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_requires_value(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])


class RemoveTests(unittest.TestCase):
    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self):
        self.assertEqual(apply_patch({"a": [1, 2, 3]}, [{"op": "remove", "path": "/a/1"}]), {"a": [1, 3]})

    def test_remove_missing_member_raises(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_array_out_of_range_raises(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1]}, [{"op": "remove", "path": "/a/1"}])

    def test_remove_root_raises(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 2}]), {"a": 2})

    def test_replace_array_element(self):
        self.assertEqual(apply_patch({"a": [1, 2]}, [{"op": "replace", "path": "/a/0", "value": 9}]), {"a": [9, 2]})

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_replace_missing_member_raises(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_array_index_equal_length_raises(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1]}, [{"op": "replace", "path": "/a/1", "value": 1}])


class MoveTests(unittest.TestCase):
    def test_move_object_member(self):
        self.assertEqual(
            apply_patch({"a": {"x": 1}, "b": {}}, [{"op": "move", "from": "/a/x", "path": "/b/y"}]),
            {"a": {}, "b": {"y": 1}},
        )

    def test_move_within_array(self):
        self.assertEqual(
            apply_patch({"a": [1, 2, 3]}, [{"op": "move", "from": "/a/0", "path": "/a/2"}]),
            {"a": [2, 3, 1]},
        )

    def test_move_into_own_descendant_rejected(self):
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertEqual(doc, {"a": {"b": 1}})

    def test_move_from_missing_raises(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])

    def test_move_requires_from(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "path": "/b"}])


class CopyTests(unittest.TestCase):
    def test_copy_member(self):
        self.assertEqual(
            apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a/x", "path": "/b"}]),
            {"a": {"x": [1]}, "b": [1]},
        )

    def test_copy_is_deep(self):
        result = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        result["b"].append(2)
        self.assertEqual(result["a"], [1])

    def test_copy_missing_source_raises(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])

    def test_copy_into_missing_parent_raises(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/x/y"}])


class TestOpTests(unittest.TestCase):
    def test_test_equal_passes(self):
        doc = {"a": [1, {"b": "c"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "c"}]}]), doc)

    def test_test_fails_raises(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_bool_not_equal_to_int(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_test_missing_path_raises(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])

    def test_atomic_rollback_after_failed_test_op(self):
        doc = {"a": 1, "b": [1]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/b/-", "value": 2},
            {"op": "test", "path": "/a", "value": 999},
            {"op": "remove", "path": "/b/0"},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_atomic_rollback_after_failed_later_op(self):
        doc = {"a": [1]}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "add", "path": "/a/-", "value": 2},
                {"op": "move", "from": "/a", "path": "/a/0/x"},
            ])
        self.assertEqual(doc, snapshot)


class PatchValidationTests(unittest.TestCase):
    def test_patch_must_be_list(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})

    def test_operation_must_be_object(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_unsupported_op_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])

    def test_missing_path_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove"}])


if __name__ == "__main__":
    unittest.main()
