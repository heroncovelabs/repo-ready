import copy
import unittest

from repo_ready.json_patch_engine_d26o7a_149 import (
    JsonPatchError,
    apply_patch,
    escape_token,
    get_value,
    json_equal,
    parse_pointer,
    unescape_token,
)


class PointerTests(unittest.TestCase):
    def test_unescape_tilde1_is_slash(self):
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_unescape_tilde0_is_tilde(self):
        self.assertEqual(unescape_token("m~0n"), "m~n")

    def test_unescape_order_tilde01_is_tilde1(self):
        self.assertEqual(unescape_token("~01"), "~1")

    def test_invalid_escape_rejected(self):
        with self.assertRaises(JsonPatchError):
            unescape_token("a~2b")

    def test_trailing_tilde_rejected(self):
        with self.assertRaises(JsonPatchError):
            parse_pointer("/a~")

    def test_escape_roundtrip(self):
        raw = "x/y~z"
        self.assertEqual(unescape_token(escape_token(raw)), raw)

    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), [])

    def test_pointer_must_start_with_slash(self):
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_pointer_must_be_string(self):
        with self.assertRaises(JsonPatchError):
            parse_pointer(None)

    def test_get_value_traverses_dicts_and_lists(self):
        doc = {"a": [{"b": 7}]}
        self.assertEqual(get_value(doc, "/a/0/b"), 7)

    def test_get_value_escaped_keys(self):
        doc = {"a/b": 1, "m~n": 2}
        self.assertEqual(get_value(doc, "/a~1b"), 1)
        self.assertEqual(get_value(doc, "/m~0n"), 2)

    def test_get_value_rejects_bad_index(self):
        with self.assertRaises(JsonPatchError):
            get_value({"a": [1]}, "/a/01")
        with self.assertRaises(JsonPatchError):
            get_value({"a": [1]}, "/a/-")
        with self.assertRaises(JsonPatchError):
            get_value({"a": [1]}, "/a/1")

    def test_traversal_does_not_mutate_input(self):
        doc = {"a": {"b": [1, 2]}}
        before = copy.deepcopy(doc)
        get_value(doc, "/a/b/0")
        self.assertEqual(doc, before)


class AddTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": 1}]), {"a": 1})

    def test_add_array_insert_middle(self):
        out = apply_patch({"l": [1, 3]}, [{"op": "add", "path": "/l/1", "value": 2}])
        self.assertEqual(out, {"l": [1, 2, 3]})

    def test_add_array_end_with_dash(self):
        out = apply_patch({"l": [1]}, [{"op": "add", "path": "/l/-", "value": 2}])
        self.assertEqual(out, {"l": [1, 2]})

    def test_add_array_index_equal_length_allowed(self):
        out = apply_patch({"l": [1]}, [{"op": "add", "path": "/l/1", "value": 2}])
        self.assertEqual(out, {"l": [1, 2]})

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_escaped_key(self):
        out = apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1}])
        self.assertEqual(out, {"a/b": 1})


class RemoveTests(unittest.TestCase):
    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self):
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/1"}]), {"l": [1, 3]})

    def test_remove_missing_member_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_array_out_of_range_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/1"}])

    def test_remove_root_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 2}]), {"a": 2})

    def test_replace_array_element(self):
        self.assertEqual(apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/0", "value": 5}]), {"l": [5, 2]})

    def test_replace_missing_member_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")


class MoveTests(unittest.TestCase):
    def test_move_member(self):
        out = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}])
        self.assertEqual(out, {"b": 1})

    def test_move_array_element(self):
        out = apply_patch({"l": [1, 2, 3]}, [{"op": "move", "from": "/l/0", "path": "/l/2"}])
        self.assertEqual(out, {"l": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self):
        out = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}])
        self.assertEqual(out, {"a": 1})

    def test_move_into_own_descendant_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/c"}])

    def test_move_prefix_string_sibling_is_allowed(self):
        out = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(out, {"ab": 1})

    def test_move_missing_source_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])


class CopyTests(unittest.TestCase):
    def test_copy_member(self):
        out = apply_patch({"a": {"x": 1}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(out, {"a": {"x": 1}, "b": {"x": 1}})

    def test_copy_is_deep(self):
        out = apply_patch(
            {"a": [1]},
            [
                {"op": "copy", "from": "/a", "path": "/b"},
                {"op": "add", "path": "/b/-", "value": 2},
            ],
        )
        self.assertEqual(out, {"a": [1], "b": [1, 2]})

    def test_copy_missing_source_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])


class TestOpTests(unittest.TestCase):
    def test_test_passes_and_returns_document(self):
        out = apply_patch({"a": [1, {"b": "x"}]}, [{"op": "test", "path": "/a/1/b", "value": "x"}])
        self.assertEqual(out, {"a": [1, {"b": "x"}]})

    def test_test_failure_raises(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_bool_not_equal_to_int(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_test_int_equals_float(self):
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}])

    def test_test_nested_object_equality_ignores_key_order(self):
        apply_patch({"a": {"x": 1, "y": 2}}, [{"op": "test", "path": "/a", "value": {"y": 2, "x": 1}}])

    def test_test_missing_path_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])

    def test_json_equal_null_and_false(self):
        self.assertFalse(json_equal(None, False))
        self.assertFalse(json_equal(0, False))


class AtomicityTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "l": [1]}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 99},
            {"op": "add", "path": "/l/-", "value": 2},
            {"op": "test", "path": "/a", "value": 1},  # fails: a is 99 by now
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_failure_in_middle_returns_no_partial_result(self):
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "add", "path": "/b", "value": 2}, {"op": "remove", "path": "/zzz"}])
        self.assertEqual(doc, {"a": 1})

    def test_input_document_not_mutated_on_success(self):
        doc = {"a": [1, {"b": 2}]}
        before = copy.deepcopy(doc)
        out = apply_patch(doc, [{"op": "replace", "path": "/a/1/b", "value": 3}])
        self.assertEqual(doc, before)
        self.assertEqual(out, {"a": [1, {"b": 3}]})

    def test_patch_value_not_aliased(self):
        value = {"x": [1]}
        patch = [{"op": "add", "path": "/a", "value": value}]
        out = apply_patch({}, patch)
        out["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class EdgeErrorTests(unittest.TestCase):
    def assertPatchError(self, doc, patch):
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)

    def test_leading_zero_index_rejected(self):
        self.assertPatchError({"l": [1, 2]}, [{"op": "replace", "path": "/l/01", "value": 0}])

    def test_negative_index_rejected(self):
        self.assertPatchError({"l": [1, 2]}, [{"op": "replace", "path": "/l/-1", "value": 0}])

    def test_non_numeric_index_rejected(self):
        self.assertPatchError({"l": [1, 2]}, [{"op": "add", "path": "/l/x", "value": 0}])

    def test_index_past_end_rejected(self):
        self.assertPatchError({"l": [1, 2]}, [{"op": "add", "path": "/l/3", "value": 0}])

    def test_dash_not_valid_for_replace(self):
        self.assertPatchError({"l": [1]}, [{"op": "replace", "path": "/l/-", "value": 0}])

    def test_missing_parent_rejected(self):
        self.assertPatchError({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_missing_parent_in_array_rejected(self):
        self.assertPatchError({"l": []}, [{"op": "add", "path": "/l/0/x", "value": 1}])

    def test_traverse_scalar_rejected(self):
        self.assertPatchError({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_unknown_op_rejected(self):
        self.assertPatchError({}, [{"op": "frobnicate", "path": "/a"}])

    def test_missing_op_rejected(self):
        self.assertPatchError({}, [{"path": "/a"}])

    def test_missing_path_rejected(self):
        self.assertPatchError({}, [{"op": "add", "value": 1}])

    def test_missing_value_rejected(self):
        self.assertPatchError({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_rejected(self):
        self.assertPatchError({"a": 1}, [{"op": "copy", "path": "/b"}])

    def test_operation_not_object_rejected(self):
        self.assertPatchError({}, ["add"])

    def test_patch_not_list_rejected(self):
        self.assertPatchError({}, {"op": "add", "path": "/a", "value": 1})

    def test_error_message_does_not_echo_value(self):
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": "secret-token"}])
        self.assertNotIn("secret-token", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
