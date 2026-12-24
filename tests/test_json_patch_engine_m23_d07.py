import copy
import unittest

from repo_ready.json_patch_engine_m23_d07 import (
    JsonPatchError,
    JsonPointerError,
    PatchOperationError,
    PatchTestError,
    apply_patch,
    parse_pointer,
)


class ParsePointerTest(unittest.TestCase):
    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_one_and_tilde_zero(self):
        self.assertEqual(parse_pointer("/a~1b/c~0d"), ["a/b", "c~d"])

    def test_tilde_zero_one_is_not_a_slash(self):
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_empty_token_is_allowed(self):
        self.assertEqual(parse_pointer("/"), [""])

    def test_requires_leading_slash(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_rejects_invalid_escape(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("/a~2b")

    def test_rejects_trailing_tilde(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("/a~")

    def test_rejects_non_string(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer(None)


class AddTest(unittest.TestCase):
    def test_add_member(self):
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": 1}]), {"a": 1})

    def test_add_list_index_inserts(self):
        doc = {"l": [1, 3]}
        out = apply_patch(doc, [{"op": "add", "path": "/l/1", "value": 2}])
        self.assertEqual(out, {"l": [1, 2, 3]})

    def test_add_list_end_with_dash(self):
        out = apply_patch({"l": [1]}, [{"op": "add", "path": "/l/-", "value": 2}])
        self.assertEqual(out, {"l": [1, 2]})

    def test_add_list_at_length_index(self):
        out = apply_patch({"l": [1]}, [{"op": "add", "path": "/l/1", "value": 2}])
        self.assertEqual(out, {"l": [1, 2]})

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_escaped_key(self):
        out = apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1}])
        self.assertEqual(out, {"a/b": 1})

    def test_add_missing_parent_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_index_past_end_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/2", "value": 1}])

    def test_add_negative_index_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/-1", "value": 1}])

    def test_add_leading_zero_index_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": [1, 2]}, [{"op": "add", "path": "/l/01", "value": 1}])

    def test_add_into_scalar_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_missing_value_fails(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "add", "path": "/a"}])


class RemoveTest(unittest.TestCase):
    def test_remove_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_item(self):
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/1"}]), {"l": [1, 3]})

    def test_remove_missing_member_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])

    def test_remove_list_index_out_of_range_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/1"}])

    def test_remove_list_dash_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/-"}])

    def test_remove_root_fails(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTest(unittest.TestCase):
    def test_replace_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_list_item(self):
        out = apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/0", "value": "x"}])
        self.assertEqual(out, {"l": ["x", 2]})

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 2}]), 2)

    def test_replace_missing_member_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_list_index_out_of_range_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": []}, [{"op": "replace", "path": "/l/0", "value": 1}])


class MoveTest(unittest.TestCase):
    def test_move_member(self):
        out = apply_patch({"a": {"x": 1}}, [{"op": "move", "from": "/a/x", "path": "/b"}])
        self.assertEqual(out, {"a": {}, "b": 1})

    def test_move_list_item(self):
        out = apply_patch({"l": [1, 2, 3]}, [{"op": "move", "from": "/l/0", "path": "/l/2"}])
        self.assertEqual(out, {"l": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self):
        doc = {"a": 1}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_into_own_descendant_fails(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_root_into_descendant_fails(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "move", "from": "", "path": "/a"}])

    def test_move_missing_source_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])

    def test_move_missing_from_member_fails(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "move", "path": "/b"}])


class CopyTest(unittest.TestCase):
    def test_copy_member(self):
        out = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(out, {"a": [1], "b": [1]})

    def test_copy_is_deep(self):
        out = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}, {"op": "add", "path": "/b/-", "value": 2}])
        self.assertEqual(out, {"a": [1], "b": [1, 2]})

    def test_copy_missing_source_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])


class TestOpTest(unittest.TestCase):
    def test_test_passes_on_equal_value(self):
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "x"}]}]), doc)

    def test_test_fails_on_different_value(self):
        with self.assertRaises(PatchTestError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_distinguishes_bool_from_number(self):
        with self.assertRaises(PatchTestError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchTestError):
            apply_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])

    def test_test_distinguishes_null_from_missing_and_lists_by_length(self):
        with self.assertRaises(PatchTestError):
            apply_patch({"a": [1]}, [{"op": "test", "path": "/a", "value": [1, 1]}])
        with self.assertRaises(PatchTestError):
            apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": ""}])

    def test_test_root(self):
        self.assertEqual(apply_patch([1], [{"op": "test", "path": "", "value": [1]}]), [1])

    def test_test_missing_path_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])


class AtomicityTest(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self):
        doc = {"a": 1, "l": [1]}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/l/-", "value": 9},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(PatchTestError):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_failure_in_middle_does_not_return_partial_result(self):
        doc = {"a": 1}
        with self.assertRaises(JsonPointerError):
            apply_patch(doc, [{"op": "add", "path": "/b", "value": 2}, {"op": "remove", "path": "/zzz"}])
        self.assertEqual(doc, {"a": 1})

    def test_input_document_and_value_are_not_mutated_or_aliased(self):
        doc = {"a": {"x": [1]}}
        value = {"y": [2]}
        patch = [
            {"op": "add", "path": "/b", "value": value},
            {"op": "move", "from": "/a/x", "path": "/c"},
            {"op": "copy", "from": "/b", "path": "/d"},
        ]
        patch_before = copy.deepcopy(patch)
        out = apply_patch(doc, patch)
        self.assertEqual(out, {"a": {}, "b": {"y": [2]}, "c": [1], "d": {"y": [2]}})
        self.assertEqual(doc, {"a": {"x": [1]}})
        self.assertEqual(patch, patch_before)
        out["b"]["y"].append(3)
        self.assertEqual(value, {"y": [2]})


class PatchShapeTest(unittest.TestCase):
    def test_patch_must_be_list(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, {"op": "add"})

    def test_operation_must_be_object(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, ["add"])

    def test_unknown_op_fails(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "merge", "path": ""}])

    def test_path_must_be_string(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "add", "path": 1, "value": 1}])

    def test_errors_share_base_class(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": "/x"}])


if __name__ == "__main__":
    unittest.main()
