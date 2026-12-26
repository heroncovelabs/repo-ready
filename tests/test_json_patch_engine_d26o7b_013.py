import copy
import unittest

from repo_ready.json_patch_engine_d26o7b_013 import (
    JsonPatchError,
    PatchOperationError,
    PatchTestFailed,
    PatchValidationError,
    PointerError,
    apply_patch,
    parse_pointer,
)


class PointerTests(unittest.TestCase):
    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), ())

    def test_simple_tokens(self):
        self.assertEqual(parse_pointer("/a/b"), ("a", "b"))

    def test_tilde_one_decodes_to_slash(self):
        self.assertEqual(parse_pointer("/a~1b"), ("a/b",))

    def test_tilde_zero_decodes_to_tilde(self):
        self.assertEqual(parse_pointer("/m~0n"), ("m~n",))

    def test_tilde_one_decoded_before_tilde_zero(self):
        # "~01" must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_pointer_without_leading_slash_rejected(self):
        with self.assertRaises(PointerError):
            parse_pointer("a/b")

    def test_invalid_tilde_escape_rejected(self):
        with self.assertRaises(PointerError):
            parse_pointer("/a~2")
        with self.assertRaises(PointerError):
            parse_pointer("/a~")

    def test_traversal_over_list_and_dict(self):
        doc = {"x": [{"y": 7}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/x/0/y", "value": 7}]), doc)

    def test_input_not_mutated(self):
        doc = {"a": [1, {"b": 2}]}
        patch = [
            {"op": "add", "path": "/a/1/c", "value": [3]},
            {"op": "replace", "path": "/a/0", "value": 9},
        ]
        doc_before = copy.deepcopy(doc)
        patch_before = copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        self.assertEqual(doc, doc_before)
        self.assertEqual(patch, patch_before)
        self.assertEqual(result, {"a": [9, {"b": 2, "c": [3]}]})

    def test_added_value_is_not_aliased_to_patch(self):
        patch = [{"op": "add", "path": "/v", "value": {"k": 1}}]
        result = apply_patch({}, patch)
        result["v"]["k"] = 99
        self.assertEqual(patch[0]["value"], {"k": 1})


class AddTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": 1}]), {"a": 1})

    def test_add_replaces_existing_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2}
        )

    def test_add_list_inserts_at_index(self):
        self.assertEqual(
            apply_patch({"l": [1, 3]}, [{"op": "add", "path": "/l/1", "value": 2}]),
            {"l": [1, 2, 3]},
        )

    def test_add_list_dash_appends(self):
        self.assertEqual(
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/-", "value": 2}]),
            {"l": [1, 2]},
        )

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_missing_parent_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_list_index_past_end_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/2", "value": 1}])


class RemoveTests(unittest.TestCase):
    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element(self):
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/1"}]), {"l": [1, 3]})

    def test_remove_missing_member_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])

    def test_remove_root_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"}
        )

    def test_replace_list_element(self):
        self.assertEqual(
            apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/0", "value": 5}]),
            {"l": [5, 2]},
        )

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)

    def test_replace_missing_target_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_list_index_out_of_range_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/1", "value": 1}])


class MoveTests(unittest.TestCase):
    def test_move_object_member(self):
        self.assertEqual(
            apply_patch({"a": {"v": 1}}, [{"op": "move", "from": "/a/v", "path": "/b"}]),
            {"a": {}, "b": 1},
        )

    def test_move_within_list(self):
        self.assertEqual(
            apply_patch({"l": [1, 2, 3]}, [{"op": "move", "from": "/l/0", "path": "/l/2"}]),
            {"l": [2, 3, 1]},
        )

    def test_move_onto_itself_is_noop(self):
        doc = {"a": 1}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_move_prefix_into_own_descendant_rejected(self):
        doc = {"a": {"b": 1}}
        with self.assertRaises(PatchOperationError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_root_into_descendant_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "move", "from": "", "path": "/a"}])

    def test_move_missing_source_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "move", "from": "/x", "path": "/y"}])


class CopyTests(unittest.TestCase):
    def test_copy_object_member(self):
        self.assertEqual(
            apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}]),
            {"a": [1], "b": [1]},
        )

    def test_copy_is_deep(self):
        result = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        result["b"].append(2)
        self.assertEqual(result["a"], [1])

    def test_copy_missing_source_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "copy", "from": "/x", "path": "/y"}])


class TestOpTests(unittest.TestCase):
    def test_test_passes_on_equal_value(self):
        doc = {"a": [1, "x"]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, "x"]}]), doc)

    def test_test_fails_on_unequal_value(self):
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_bool_is_not_number(self):
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])

    def test_test_missing_path_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])


class AtomicRollbackTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "l": [1]}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/l/-", "value": 2},
            {"op": "test", "path": "/a", "value": 999},
        ]
        with self.assertRaises(PatchTestFailed):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_failed_later_op_rolls_back_moves_and_copies(self):
        doc = {"a": {"x": 1}}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "move", "from": "/a/x", "path": "/b"},
            {"op": "copy", "from": "/b", "path": "/c"},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(PatchOperationError):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_error_message_names_failing_operation(self):
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1}, {"op": "remove", "path": "/z"}])
        self.assertIn("operation 1", str(ctx.exception))


class EdgeErrorTests(unittest.TestCase):
    def test_leading_zero_index_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({"l": [1, 2]}, [{"op": "test", "path": "/l/01", "value": 2}])

    def test_negative_index_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({"l": [1, 2]}, [{"op": "test", "path": "/l/-1", "value": 2}])

    def test_non_numeric_index_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({"l": [1, 2]}, [{"op": "test", "path": "/l/x", "value": 2}])

    def test_dash_invalid_outside_add(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/-"}])
        with self.assertRaises(PatchOperationError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/-", "value": 1}])

    def test_traverse_into_scalar_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a/b", "value": 1}])

    def test_unknown_op_rejected(self):
        with self.assertRaises(PatchValidationError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])

    def test_missing_op_member_rejected(self):
        with self.assertRaises(PatchValidationError):
            apply_patch({}, [{"path": "/a"}])

    def test_missing_path_member_rejected(self):
        with self.assertRaises(PatchValidationError):
            apply_patch({}, [{"op": "add", "value": 1}])

    def test_missing_value_member_rejected(self):
        with self.assertRaises(PatchValidationError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_member_rejected(self):
        with self.assertRaises(PatchValidationError):
            apply_patch({}, [{"op": "move", "path": "/a"}])

    def test_patch_must_be_list(self):
        with self.assertRaises(PatchValidationError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})

    def test_operation_must_be_object(self):
        with self.assertRaises(PatchValidationError):
            apply_patch({}, ["add"])

    def test_escaped_key_addressed_correctly(self):
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}]),
            {"a/b~c": 1},
        )


if __name__ == "__main__":
    unittest.main()
