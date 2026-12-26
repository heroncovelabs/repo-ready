import copy
import unittest

from repo_ready.json_patch_engine_d26o7a_161 import (
    JsonPatchError,
    JsonPointerError,
    PatchOperationError,
    PatchTestFailed,
    apply_patch,
    escape_token,
    json_equal,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


def base():
    return {"foo": ["bar", "baz"], "a/b": 1, "c%d": 2, "m~n": 3, "nested": {"k": [1, {"x": 1}]}}


class PointerTests(unittest.TestCase):
    def test_unescape_tilde_one_to_slash(self):
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_unescape_tilde_zero_to_tilde(self):
        self.assertEqual(unescape_token("m~0n"), "m~n")

    def test_unescape_order_tilde_one_then_zero(self):
        # "~01" must become "~1", not "/"
        self.assertEqual(unescape_token("~01"), "~1")

    def test_escape_roundtrip(self):
        for tok in ["a/b", "m~n", "~1", "/~0"]:
            self.assertEqual(unescape_token(escape_token(tok)), tok)

    def test_invalid_escape_rejected(self):
        with self.assertRaises(JsonPointerError):
            unescape_token("a~2b")

    def test_trailing_tilde_rejected(self):
        with self.assertRaises(JsonPointerError):
            unescape_token("a~")

    def test_parse_pointer_root_and_tokens(self):
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a~1b/c"), ["a/b", "c"])

    def test_pointer_without_leading_slash_rejected(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("foo")

    def test_resolve_dict_and_list_traversal(self):
        doc = base()
        self.assertEqual(resolve_pointer(doc, "/foo/1"), "baz")
        self.assertEqual(resolve_pointer(doc, "/nested/k/1/x"), 1)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 3)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_missing_key_rejected(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer(base(), "/nope")

    def test_resolve_index_out_of_range_rejected(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer(base(), "/foo/2")

    def test_resolve_leading_zero_index_rejected(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer(base(), "/foo/01")

    def test_resolve_dash_index_rejected(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer(base(), "/foo/-")

    def test_resolve_negative_index_rejected(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer(base(), "/foo/-1")

    def test_traverse_scalar_rejected(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer(base(), "/a~1b/x")

    def test_json_equal_distinguishes_bool_and_number(self):
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(0, False))
        self.assertTrue(json_equal(1, 1.0))
        self.assertFalse(json_equal(None, 0))
        self.assertFalse(json_equal([1], {"0": 1}))


class OperationTests(unittest.TestCase):
    def test_add_object_member(self):
        out = apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}])
        self.assertEqual(out, {"a": 1, "b": 2})

    def test_add_list_insert_middle(self):
        out = apply_patch({"l": [1, 3]}, [{"op": "add", "path": "/l/1", "value": 2}])
        self.assertEqual(out, {"l": [1, 2, 3]})

    def test_add_list_append_with_dash(self):
        out = apply_patch({"l": [1]}, [{"op": "add", "path": "/l/-", "value": 2}])
        self.assertEqual(out, {"l": [1, 2]})

    def test_add_list_at_length_index(self):
        out = apply_patch({"l": [1]}, [{"op": "add", "path": "/l/1", "value": 2}])
        self.assertEqual(out, {"l": [1, 2]})

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element(self):
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/1"}]), {"l": [1, 3]})

    def test_replace_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"})

    def test_replace_list_element(self):
        self.assertEqual(apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/0", "value": 9}]), {"l": [9, 2]})

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_move_object_member(self):
        out = apply_patch({"a": {"v": 1}, "b": {}}, [{"op": "move", "from": "/a", "path": "/b/c"}])
        self.assertEqual(out, {"b": {"c": {"v": 1}}})

    def test_move_list_element(self):
        out = apply_patch({"l": [1, 2, 3]}, [{"op": "move", "from": "/l/0", "path": "/l/-"}])
        self.assertEqual(out, {"l": [2, 3, 1]})

    def test_move_onto_same_path_is_noop(self):
        doc = {"a": 1}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_object_member_is_deep(self):
        out = apply_patch({"a": {"v": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(out, {"a": {"v": [1]}, "b": {"v": [1]}})
        out["b"]["v"].append(2)
        self.assertEqual(out["a"], {"v": [1]})

    def test_copy_list_element(self):
        out = apply_patch({"l": [1]}, [{"op": "copy", "from": "/l/0", "path": "/l/-"}])
        self.assertEqual(out, {"l": [1, 1]})

    def test_test_op_success_leaves_doc_unchanged(self):
        self.assertEqual(apply_patch({"a": [1, 2]}, [{"op": "test", "path": "/a", "value": [1, 2]}]), {"a": [1, 2]})

    def test_test_op_failure_raises(self):
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_op_bool_is_not_number(self):
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])

    def test_sequential_operations_apply_in_order(self):
        patch = [
            {"op": "add", "path": "/x", "value": 1},
            {"op": "replace", "path": "/x", "value": 2},
            {"op": "copy", "from": "/x", "path": "/y"},
        ]
        self.assertEqual(apply_patch({}, patch), {"x": 2, "y": 2})

    def test_escaped_keys_in_operations(self):
        out = apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1}, {"op": "add", "path": "/m~0n", "value": 2}])
        self.assertEqual(out, {"a/b": 1, "m~n": 2})


class InputImmutabilityTests(unittest.TestCase):
    def test_input_not_mutated_on_success(self):
        doc = base()
        snapshot = copy.deepcopy(doc)
        apply_patch(doc, [
            {"op": "add", "path": "/foo/-", "value": "q"},
            {"op": "remove", "path": "/nested"},
            {"op": "move", "from": "/a~1b", "path": "/moved"},
        ])
        self.assertEqual(doc, snapshot)

    def test_added_value_is_not_aliased_to_patch(self):
        value = {"v": [1]}
        out = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        out["a"]["v"].append(2)
        self.assertEqual(value, {"v": [1]})


class AtomicRollbackTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "b": 2}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 100},
            {"op": "remove", "path": "/b"},
            {"op": "test", "path": "/a", "value": 999},
        ]
        with self.assertRaises(PatchTestFailed):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failed_move_midway_leaves_input_unchanged(self):
        doc = {"a": [1, 2], "b": {}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "move", "from": "/a/0", "path": "/b/x"},
                {"op": "add", "path": "/missing/child", "value": 1},
            ])
        self.assertEqual(doc, snapshot)

    def test_failed_op_discards_partial_result(self):
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "add", "path": "/b", "value": 2}, {"op": "remove", "path": "/zzz"}])
        # Re-applying a valid patch to the same input gives a clean result.
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})


class ValidationTests(unittest.TestCase):
    def test_array_index_out_of_range_add(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/5", "value": 2}])

    def test_array_index_negative_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/-1", "value": 2}])

    def test_array_index_leading_zero_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/01", "value": 2}])

    def test_array_index_non_numeric_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/x"}])

    def test_dash_invalid_for_remove_and_replace(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/-"}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/-", "value": 2}])

    def test_missing_parent_add_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_missing_parent_move_target_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/x/y"}])

    def test_missing_source_move_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/nope", "path": "/b"}])

    def test_missing_source_copy_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/nope", "path": "/b"}])

    def test_remove_missing_member_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_replace_missing_member_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_move_prefix_into_own_descendant_rejected(self):
        doc = {"a": {"b": {"c": 1}}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(PatchOperationError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/x"}])
        self.assertEqual(doc, snapshot)

    def test_move_prefix_into_own_descendant_list_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"l": [[1]]}, [{"op": "move", "from": "/l/0", "path": "/l/0/0"}])

    def test_copy_prefix_into_own_descendant_allowed_by_value_semantics(self):
        # copy of a prefix into its descendant is fine: the source value is captured first
        out = apply_patch({"a": {"b": 1}}, [{"op": "copy", "from": "/a", "path": "/a/c"}])
        self.assertEqual(out, {"a": {"b": 1, "c": {"b": 1}}})

    def test_unknown_op_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "frob", "path": "/a"}])

    def test_missing_value_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "move", "path": "/a"}])

    def test_patch_must_be_list(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})

    def test_operation_must_be_object(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, ["add"])

    def test_invalid_escape_in_patch_path_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/a~2"}])

    def test_remove_root_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


if __name__ == "__main__":
    unittest.main()
