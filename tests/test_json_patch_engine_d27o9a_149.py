import copy
import unittest

from repo_ready.json_patch_engine_d27o9a_149 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    escape_token,
    json_equal,
    parse_pointer,
    unescape_token,
)


class PointerTests(unittest.TestCase):
    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), [])

    def test_tilde_one_unescapes_to_slash(self):
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_tilde_zero_unescapes_to_tilde(self):
        self.assertEqual(unescape_token("m~0n"), "m~n")

    def test_tilde_one_applied_before_tilde_zero(self):
        # "~01" must decode to "~1" (escaped tilde followed by "1"), not "/".
        self.assertEqual(unescape_token("~01"), "~1")

    def test_escape_roundtrip(self):
        raw = "a/b~c~1"
        self.assertEqual(unescape_token(escape_token(raw)), raw)

    def test_invalid_tilde_escape_rejected(self):
        with self.assertRaises(JsonPointerError):
            unescape_token("a~2b")

    def test_trailing_tilde_rejected(self):
        with self.assertRaises(JsonPointerError):
            unescape_token("ab~")

    def test_pointer_must_start_with_slash(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_pointer_must_be_string(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer(None)

    def test_traversal_over_dict_and_list(self):
        doc = {"a": [{"b": 1}]}
        result = apply_patch(doc, [{"op": "replace", "path": "/a/0/b", "value": 2}])
        self.assertEqual(result, {"a": [{"b": 2}]})

    def test_escaped_keys_traverse(self):
        doc = {"a/b": {"m~n": 1}}
        result = apply_patch(doc, [{"op": "replace", "path": "/a~1b/m~0n", "value": 5}])
        self.assertEqual(result, {"a/b": {"m~n": 5}})

    def test_input_not_mutated(self):
        doc = {"a": [1, {"b": 2}]}
        patch = [
            {"op": "add", "path": "/a/-", "value": {"c": [3]}},
            {"op": "replace", "path": "/a/1/b", "value": 9},
            {"op": "remove", "path": "/a/0"},
        ]
        doc_before = copy.deepcopy(doc)
        patch_before = copy.deepcopy(patch)
        apply_patch(doc, patch)
        self.assertEqual(doc, doc_before)
        self.assertEqual(patch, patch_before)

    def test_added_value_is_copied_not_aliased(self):
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/k", "value": value}])
        result["k"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class AddTests(unittest.TestCase):
    def test_add_dict_member(self):
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": 1}]), {"a": 1})

    def test_add_list_insert_at_index(self):
        result = apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}])
        self.assertEqual(result, [1, 2, 3])

    def test_add_list_append_with_dash(self):
        result = apply_patch([1], [{"op": "add", "path": "/-", "value": 2}])
        self.assertEqual(result, [1, 2])

    def test_add_list_at_length_allowed(self):
        result = apply_patch([1], [{"op": "add", "path": "/1", "value": 2}])
        self.assertEqual(result, [1, 2])

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [7]}]), [7])


class RemoveTests(unittest.TestCase):
    def test_remove_dict_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element(self):
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_key_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])

    def test_remove_root_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_dict_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 2}]), {"a": 2})

    def test_replace_list_element(self):
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 9}]), [9, 2])

    def test_replace_missing_key_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 5}]), 5)


class MoveTests(unittest.TestCase):
    def test_move_dict_member(self):
        result = apply_patch({"a": {"x": 1}}, [{"op": "move", "from": "/a/x", "path": "/b"}])
        self.assertEqual(result, {"a": {}, "b": 1})

    def test_move_list_element(self):
        result = apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/-"}])
        self.assertEqual(result, [2, 3, 1])

    def test_move_onto_self_is_noop(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_into_own_descendant_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/c"}])

    def test_move_prefix_similar_name_not_descendant(self):
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_move_missing_source_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])


class CopyTests(unittest.TestCase):
    def test_copy_dict_member(self):
        result = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": [1], "b": [1]})

    def test_copy_is_deep(self):
        result = apply_patch({"a": [1]}, [
            {"op": "copy", "from": "/a", "path": "/b"},
            {"op": "add", "path": "/b/-", "value": 2},
        ])
        self.assertEqual(result, {"a": [1], "b": [1, 2]})

    def test_copy_missing_source_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])


class TestOpTests(unittest.TestCase):
    def test_test_passes_on_equal_value(self):
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "x"}]}]), doc)

    def test_test_fails_on_different_value(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_distinguishes_bool_from_int(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])

    def test_test_distinguishes_null_from_missing(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])

    def test_json_equal_numeric_int_float(self):
        self.assertTrue(json_equal(1, 1.0))
        self.assertFalse(json_equal([1], [1, 2]))


class AtomicRollbackTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "list": [1, 2]}
        patch = [
            {"op": "replace", "path": "/a", "value": 100},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "test", "path": "/a", "value": 999},
        ]
        before = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, before)

    def test_failed_op_returns_no_partial_result(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "remove", "path": "/missing"},
            ])

    def test_later_failure_in_move_leaves_input_intact(self):
        doc = {"a": {"x": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "move", "from": "/a/x", "path": "/b"},
                {"op": "move", "from": "/a", "path": "/a/c"},
            ])
        self.assertEqual(doc, {"a": {"x": 1}})


class ErrorTests(unittest.TestCase):
    def test_array_index_leading_zero_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_array_index_non_numeric_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/x", "value": 0}])

    def test_array_index_negative_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/-1", "value": 0}])

    def test_array_index_out_of_range_add_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/5", "value": 0}])

    def test_array_index_out_of_range_remove_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_dash_not_valid_for_replace(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 0}])

    def test_dash_not_valid_for_traversal(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "test", "path": "/a/-", "value": 1}])

    def test_missing_parent_add_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_missing_parent_replace_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a/b", "value": 1}])

    def test_descend_into_scalar_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_unknown_operation_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])

    def test_missing_op_member_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"path": "/a"}])

    def test_missing_path_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "value": 1}])

    def test_missing_value_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "path": "/a"}])

    def test_patch_must_be_list(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})

    def test_operation_must_be_object(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_invalid_escape_in_patch_path_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a~2", "value": 1}])


if __name__ == "__main__":
    unittest.main()
