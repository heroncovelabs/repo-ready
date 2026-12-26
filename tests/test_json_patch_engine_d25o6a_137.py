import copy
import unittest

from repo_ready.json_patch_engine_d25o6a_137 import (
    JsonPatchError,
    JsonPointerError,
    PatchTestFailed,
    apply_patch,
    json_equal,
    parse_pointer,
)


class PointerTests(unittest.TestCase):
    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), [])

    def test_tilde_one_unescapes_to_slash(self):
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])

    def test_tilde_zero_unescapes_to_tilde(self):
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])

    def test_escape_order_is_not_double_applied(self):
        # "~01" must become "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_escape_rejected(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("/a~2b")

    def test_trailing_tilde_rejected(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("/a~")

    def test_pointer_without_leading_slash_rejected(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_non_string_pointer_rejected(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer(None)

    def test_escaped_keys_are_traversed(self):
        doc = {"a/b": {"m~n": 1}}
        out = apply_patch(doc, [{"op": "replace", "path": "/a~1b/m~0n", "value": 2}])
        self.assertEqual(out, {"a/b": {"m~n": 2}})

    def test_input_not_mutated(self):
        doc = {"a": [1, {"b": 2}]}
        patch = [{"op": "add", "path": "/a/1/c", "value": [3]}]
        doc_before = copy.deepcopy(doc)
        patch_before = copy.deepcopy(patch)
        out = apply_patch(doc, patch)
        self.assertEqual(doc, doc_before)
        self.assertEqual(patch, patch_before)
        self.assertEqual(out, {"a": [1, {"b": 2, "c": [3]}]})

    def test_added_value_not_aliased_to_patch(self):
        value = {"x": [1]}
        out = apply_patch({}, [{"op": "add", "path": "/k", "value": value}])
        out["k"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class AddTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": 1}]), {"a": 1})

    def test_add_overwrites_existing_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})

    def test_add_array_inserts_at_index(self):
        out = apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}])
        self.assertEqual(out, [1, 2, 3])

    def test_add_array_end_with_dash(self):
        out = apply_patch([1], [{"op": "add", "path": "/-", "value": 2}])
        self.assertEqual(out, [1, 2])

    def test_add_array_at_length_index(self):
        out = apply_patch([1], [{"op": "add", "path": "/1", "value": 2}])
        self.assertEqual(out, [1, 2])

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])


class RemoveTests(unittest.TestCase):
    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self):
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_member_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_root_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_array_element(self):
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 0}]), [0, 2])

    def test_replace_missing_member_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 5}])

    def test_replace_array_past_end_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 5}])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")


class MoveCopyTests(unittest.TestCase):
    def test_move_object_member(self):
        out = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}])
        self.assertEqual(out, {"b": 1})

    def test_move_array_element(self):
        out = apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/-"}])
        self.assertEqual(out, [2, 3, 1])

    def test_move_missing_source_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])

    def test_move_into_own_descendant_rejected(self):
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_prefix_string_sibling_is_allowed(self):
        # "/ab" is not a descendant of "/a" even though the strings share a prefix.
        out = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(out, {"ab": 1})

    def test_copy_object_member(self):
        out = apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(out, {"a": {"x": [1]}, "b": {"x": [1]}})

    def test_copy_is_deep(self):
        out = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        out["b"].append(2)
        self.assertEqual(out["a"], [1])

    def test_copy_missing_source_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])


class TestOpTests(unittest.TestCase):
    def test_test_passes_on_equal_value(self):
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "x"}]}]), doc)

    def test_test_fails_on_unequal_value(self):
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_distinguishes_bool_from_int(self):
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])

    def test_json_equal_nested(self):
        self.assertTrue(json_equal({"a": [1.0]}, {"a": [1]}))
        self.assertFalse(json_equal({"a": [1]}, {"a": [1, 2]}))
        self.assertFalse(json_equal({"a": None}, {"a": 0}))
        self.assertFalse(json_equal([], {}))

    def test_test_missing_path_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])


class AtomicRollbackTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "list": [1, 2]}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 99},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "test", "path": "/a", "value": 1},  # fails: /a was already replaced with 99
        ]
        with self.assertRaises(PatchTestFailed):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_failure_in_last_op_leaves_input_unchanged(self):
        doc = {"a": {"b": [1]}}
        before = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "remove", "path": "/a/b/0"},
                {"op": "move", "from": "/a", "path": "/a/x"},
            ])
        self.assertEqual(doc, before)

    def test_successful_patch_returns_new_object(self):
        doc = {"a": 1}
        out = apply_patch(doc, [{"op": "replace", "path": "/a", "value": 2}])
        self.assertIsNot(out, doc)
        self.assertEqual(doc, {"a": 1})

    def test_empty_patch_returns_copy(self):
        doc = {"a": [1]}
        out = apply_patch(doc, [])
        self.assertEqual(out, doc)
        self.assertIsNot(out, doc)


class ArrayIndexErrorTests(unittest.TestCase):
    def test_leading_zero_index_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_negative_index_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch([1, 2], [{"op": "replace", "path": "/-1", "value": 0}])

    def test_non_numeric_index_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch([1, 2], [{"op": "add", "path": "/x", "value": 0}])

    def test_index_past_end_on_add_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch([1], [{"op": "add", "path": "/5", "value": 0}])

    def test_dash_not_allowed_for_remove(self):
        with self.assertRaises(JsonPointerError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_dash_not_allowed_for_replace(self):
        with self.assertRaises(JsonPointerError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 0}])

    def test_dash_not_allowed_as_intermediate_token(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [[1]]}, [{"op": "add", "path": "/a/-/0", "value": 0}])


class MissingParentTests(unittest.TestCase):
    def test_add_missing_parent_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_traverse_scalar_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])


class OperationValidationTests(unittest.TestCase):
    def test_patch_must_be_list(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})

    def test_unknown_op_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "upsert", "path": "/a", "value": 1}])

    def test_operation_must_be_object(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_missing_path_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "value": 1}])

    def test_missing_value_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "path": "/a"}])

    def test_error_message_names_operation_index(self):
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch({}, [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/zzz"},
            ])
        self.assertIn("operation 1", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
