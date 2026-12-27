import copy
import unittest

from repo_ready.json_patch_engine_d27o9b_025 import (
    JsonPatchError,
    JsonPointerError,
    PatchOperationError,
    PatchTestFailed,
    apply_patch,
    escape_token,
    json_equal,
    parse_pointer,
    unescape_token,
)


class PointerTests(unittest.TestCase):
    def test_unescape_tilde1_to_slash(self):
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_unescape_tilde0_to_tilde(self):
        self.assertEqual(unescape_token("a~0b"), "a~b")

    def test_unescape_order_is_not_double_decoded(self):
        # "~01" must decode to "~1", not to "/".
        self.assertEqual(unescape_token("~01"), "~1")

    def test_invalid_escape_rejected(self):
        with self.assertRaises(JsonPointerError):
            unescape_token("a~2b")

    def test_trailing_tilde_rejected(self):
        with self.assertRaises(JsonPointerError):
            unescape_token("a~")

    def test_escape_token_round_trip(self):
        raw = "a/b~c"
        self.assertEqual(escape_token(raw), "a~1b~0c")
        self.assertEqual(unescape_token(escape_token(raw)), raw)

    def test_parse_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), [])

    def test_parse_pointer_splits_and_unescapes(self):
        self.assertEqual(parse_pointer("/a~1b/c~0d/0"), ["a/b", "c~d", "0"])

    def test_pointer_without_leading_slash_rejected(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_pointer_must_be_string(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer(None)

    def test_traversal_into_scalar_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a/b", "value": 1}])

    def test_traversal_missing_key_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/zz", "value": 1}])

    def test_traversal_does_not_mutate_input(self):
        doc = {"a": {"b": [1, 2]}}
        snapshot = copy.deepcopy(doc)
        apply_patch(doc, [{"op": "replace", "path": "/a/b/0", "value": 9}])
        self.assertEqual(doc, snapshot)

    def test_escaped_keys_resolve_in_documents(self):
        doc = {"a/b": {"c~d": 5}}
        out = apply_patch(doc, [{"op": "test", "path": "/a~1b/c~0d", "value": 5}])
        self.assertEqual(out, doc)


class IndexTests(unittest.TestCase):
    def test_leading_zero_index_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1, 2]}, [{"op": "test", "path": "/a/01", "value": 2}])

    def test_negative_index_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1, 2]}, [{"op": "test", "path": "/a/-1", "value": 2}])

    def test_non_numeric_index_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1, 2]}, [{"op": "test", "path": "/a/x", "value": 2}])

    def test_index_past_end_rejected_for_add(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1, 2]}, [{"op": "add", "path": "/a/3", "value": 0}])

    def test_add_at_length_index_appends(self):
        out = apply_patch({"a": [1, 2]}, [{"op": "add", "path": "/a/2", "value": 3}])
        self.assertEqual(out, {"a": [1, 2, 3]})

    def test_dash_is_append_for_add(self):
        out = apply_patch({"a": [1]}, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(out, {"a": [1, 2]})

    def test_dash_rejected_for_remove(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1]}, [{"op": "remove", "path": "/a/-"}])

    def test_dash_rejected_for_replace(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1]}, [{"op": "replace", "path": "/a/-", "value": 2}])

    def test_remove_index_out_of_range_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1]}, [{"op": "remove", "path": "/a/1"}])


class AddTests(unittest.TestCase):
    def test_add_new_key(self):
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/k", "value": 1}]), {"k": 1})

    def test_add_replaces_existing_key(self):
        self.assertEqual(apply_patch({"k": 1}, [{"op": "add", "path": "/k", "value": 2}]), {"k": 2})

    def test_add_inserts_into_list_middle(self):
        out = apply_patch({"a": [1, 3]}, [{"op": "add", "path": "/a/1", "value": 2}])
        self.assertEqual(out, {"a": [1, 2, 3]})

    def test_add_missing_parent_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_value_is_copied_from_patch(self):
        patch = [{"op": "add", "path": "/a", "value": {"x": [1]}}]
        out = apply_patch({}, patch)
        out["a"]["x"].append(2)
        self.assertEqual(patch[0]["value"], {"x": [1]})

    def test_add_missing_value_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "add", "path": "/a"}])


class RemoveTests(unittest.TestCase):
    def test_remove_key(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element(self):
        self.assertEqual(apply_patch({"a": [1, 2, 3]}, [{"op": "remove", "path": "/a/1"}]), {"a": [1, 3]})

    def test_remove_missing_key_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_root_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_key(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_list_element(self):
        out = apply_patch({"a": [1, 2]}, [{"op": "replace", "path": "/a/0", "value": 9}])
        self.assertEqual(out, {"a": [9, 2]})

    def test_replace_missing_key_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 5}])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 7}]), 7)


class MoveTests(unittest.TestCase):
    def test_move_key(self):
        out = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}])
        self.assertEqual(out, {"b": 1})

    def test_move_list_element(self):
        out = apply_patch({"a": [1, 2, 3]}, [{"op": "move", "from": "/a/0", "path": "/a/2"}])
        self.assertEqual(out, {"a": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self):
        doc = {"a": {"b": 1}}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_move_prefix_into_own_descendant_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_root_into_descendant_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "move", "from": "", "path": "/a"}])

    def test_move_sibling_with_shared_prefix_allowed(self):
        out = apply_patch({"ab": 1}, [{"op": "move", "from": "/ab", "path": "/a"}])
        self.assertEqual(out, {"a": 1})

    def test_move_missing_source_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])

    def test_move_missing_from_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "move", "path": "/b"}])


class CopyTests(unittest.TestCase):
    def test_copy_key(self):
        out = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(out, {"a": [1], "b": [1]})

    def test_copy_is_deep(self):
        out = apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        out["b"]["x"].append(2)
        self.assertEqual(out["a"], {"x": [1]})

    def test_copy_missing_source_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])

    def test_copy_missing_parent_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/x/y"}])


class TestOpTests(unittest.TestCase):
    def test_test_passes_on_equal_value(self):
        doc = {"a": [1, {"b": "c"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "c"}]}]), doc)

    def test_test_fails_on_unequal_value(self):
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_bool_not_equal_to_int(self):
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])

    def test_test_null_not_equal_to_false(self):
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": False}])

    def test_test_string_not_equal_to_number(self):
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": "1"}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_missing_value_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a"}])

    def test_json_equal_nested_mismatch(self):
        self.assertFalse(json_equal({"a": [1, 2]}, {"a": [1, 3]}))
        self.assertFalse(json_equal({"a": 1}, {"b": 1}))
        self.assertTrue(json_equal({"a": [1, {"b": None}]}, {"a": [1, {"b": None}]}))


class AtomicRollbackTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 99},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "test", "path": "/a", "value": 1},  # fails: a is 1 in input, but 99 now
        ]
        with self.assertRaises(PatchTestFailed):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failed_test_op_returns_no_partial_result(self):
        doc = {"a": 1}
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "test", "path": "/a", "value": 2},
        ]
        with self.assertRaises(PatchTestFailed):
            apply_patch(doc, patch)
        self.assertEqual(doc, {"a": 1})

    def test_failed_later_op_rolls_back_move(self):
        doc = {"a": 1, "b": {}}
        patch = [
            {"op": "move", "from": "/a", "path": "/b/c"},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, {"a": 1, "b": {}})

    def test_error_message_names_failing_operation(self):
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/x", "value": 1}, {"op": "remove", "path": "/zz"}])
        self.assertIn("operation 0", str(ctx.exception))

    def test_patch_not_mutated(self):
        patch = [{"op": "copy", "from": "/a", "path": "/b"}, {"op": "add", "path": "/c", "value": [1]}]
        snapshot = copy.deepcopy(patch)
        apply_patch({"a": 1}, patch)
        self.assertEqual(patch, snapshot)


class EdgeErrorTests(unittest.TestCase):
    def test_unknown_op_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "upsert", "path": "/a", "value": 1}])

    def test_operation_must_be_object(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, ["add"])

    def test_missing_op_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"path": "/a", "value": 1}])

    def test_missing_path_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "add", "value": 1}])

    def test_non_string_path_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "add", "path": 3, "value": 1}])

    def test_patch_must_be_list(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, {"op": "add"})

    def test_all_errors_share_base_class(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": "/x"}])
        with self.assertRaises(JsonPatchError):
            parse_pointer("bad")

    def test_empty_patch_returns_copy(self):
        doc = {"a": [1]}
        out = apply_patch(doc, [])
        self.assertEqual(out, doc)
        self.assertIsNot(out, doc)


if __name__ == "__main__":
    unittest.main()
