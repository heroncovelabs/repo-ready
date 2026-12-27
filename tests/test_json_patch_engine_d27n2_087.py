import copy
import unittest

from repo_ready.json_patch_engine_d27n2_087 import (
    JSONPatchError,
    apply_patch,
    parse_pointer,
)


class PointerTests(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self):
        self.assertEqual(parse_pointer(""), [])

    def test_tilde_one_unescapes_to_slash(self):
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])

    def test_tilde_zero_unescapes_to_tilde(self):
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])

    def test_unescape_order_tilde_one_before_tilde_zero(self):
        # "~01" must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_escape_is_rejected(self):
        with self.assertRaises(JSONPatchError):
            parse_pointer("/a~2b")

    def test_trailing_tilde_is_rejected(self):
        with self.assertRaises(JSONPatchError):
            parse_pointer("/a~")

    def test_pointer_without_leading_slash_is_rejected(self):
        with self.assertRaises(JSONPatchError):
            parse_pointer("a/b")

    def test_traversal_over_dicts_and_lists(self):
        doc = {"a": [{"b": 1}, {"b": 2}]}
        result = apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": 2}])
        self.assertEqual(result, doc)

    def test_input_document_is_not_mutated(self):
        doc = {"a": [1, 2], "b": {"c": 3}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": {"x": [9]}},
            {"op": "replace", "path": "/b/c", "value": 4},
        ]
        patch_snapshot = copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)
        self.assertEqual(patch, patch_snapshot)
        self.assertEqual(result, {"a": [1, 2, {"x": [9]}], "b": {"c": 4}})

    def test_added_value_is_copied_not_aliased(self):
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class OperationTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
            {"a": 1, "b": 2},
        )

    def test_add_array_element_inserts_at_index(self):
        self.assertEqual(
            apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3]
        )

    def test_add_array_dash_appends(self):
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2]
        )

    def test_add_at_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_overwrites_existing_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 5}]), {"a": 5}
        )

    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self):
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_member_fails(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_replace_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 9}]), {"a": 9}
        )

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 7}]), 7)

    def test_replace_missing_target_fails(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 9}])

    def test_move_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}]), {"b": 1}
        )

    def test_move_array_element(self):
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/-"}]), [2, 3, 1]
        )

    def test_move_into_own_descendant_fails(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_to_missing_target_parent_fails(self):
        doc = {"a": {"b": 1}}
        with self.assertRaises(JSONPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a/b", "path": "/a/c/d"}])
        self.assertEqual(doc, {"a": {"b": 1}})

    def test_copy_member_is_deep(self):
        result = apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})

    def test_copy_missing_source_fails(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])

    def test_test_op_success_leaves_document_unchanged(self):
        self.assertEqual(
            apply_patch({"a": [1, {"b": "x"}]}, [{"op": "test", "path": "/a", "value": [1, {"b": "x"}]}]),
            {"a": [1, {"b": "x"}]},
        )

    def test_test_op_failure_raises(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_op_distinguishes_bool_from_number(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])

    def test_test_op_null_matches_null(self):
        apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": None}])


class RollbackTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 999},
        ]
        with self.assertRaises(JSONPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failure_in_middle_returns_no_partial_result(self):
        doc = {"a": 1}
        with self.assertRaises(JSONPatchError):
            apply_patch(doc, [
                {"op": "replace", "path": "/a", "value": 2},
                {"op": "remove", "path": "/missing"},
            ])
        self.assertEqual(doc, {"a": 1})

    def test_failed_move_does_not_remove_source(self):
        doc = {"a": {"b": 1}}
        with self.assertRaises(JSONPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertEqual(doc, {"a": {"b": 1}})


class EscapingTests(unittest.TestCase):
    def test_slash_in_key_is_addressed_with_tilde_one(self):
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1}]), {"a/b": 1}
        )

    def test_tilde_in_key_is_addressed_with_tilde_zero(self):
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/m~0n", "value": 1}]), {"m~n": 1}
        )

    def test_escaped_key_is_resolved_on_test_op(self):
        apply_patch({"~1": 5}, [{"op": "test", "path": "/~01", "value": 5}])


class ArrayIndexTests(unittest.TestCase):
    def test_leading_zero_index_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch([1, 2], [{"op": "remove", "path": "/01"}])

    def test_trailing_newline_index_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch([1, 2], [{"op": "remove", "path": "/1\n"}])

    def test_signed_index_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch([1, 2], [{"op": "remove", "path": "/+1"}])

    def test_non_numeric_index_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/x", "value": 0}])

    def test_index_out_of_range_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch([1, 2], [{"op": "remove", "path": "/2"}])

    def test_add_index_past_end_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch([1, 2], [{"op": "add", "path": "/3", "value": 0}])

    def test_dash_not_valid_for_remove(self):
        with self.assertRaises(JSONPatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_dash_not_valid_for_traversal(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": [1]}, [{"op": "test", "path": "/a/-/x", "value": 1}])


class EdgeErrorTests(unittest.TestCase):
    def test_missing_parent_rejected_for_add(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_missing_parent_rejected_for_copy_target(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/x/y"}])

    def test_traverse_into_scalar_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_remove_root_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_unknown_op_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])

    def test_missing_value_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, [{"op": "move", "path": "/a"}])

    def test_patch_must_be_list(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})

    def test_operation_must_be_object(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, ["add"])


if __name__ == "__main__":
    unittest.main()
