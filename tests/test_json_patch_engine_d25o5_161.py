import copy
import unittest

from repo_ready.json_patch_engine_d25o5_161 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    escape_token,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class PointerTests(unittest.TestCase):
    # C1: RFC 6901 escaping and traversal
    def test_empty_pointer_is_whole_document(self):
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(resolve_pointer({"a": 1}, ""), {"a": 1})

    def test_unescape_tilde_one_to_slash(self):
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_unescape_tilde_zero_to_tilde(self):
        self.assertEqual(unescape_token("m~0n"), "m~n")

    def test_unescape_order_tilde_one_before_tilde_zero(self):
        # "~01" must decode to "~1" (not "/"), per RFC 6901 ordering.
        self.assertEqual(unescape_token("~01"), "~1")

    def test_invalid_escape_rejected(self):
        with self.assertRaises(JsonPointerError):
            unescape_token("a~2b")

    def test_trailing_tilde_rejected(self):
        with self.assertRaises(JsonPointerError):
            unescape_token("a~")

    def test_pointer_must_start_with_slash(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_resolve_through_dict_and_list(self):
        doc = {"items": [{"id": 7}, {"id": 8}]}
        self.assertEqual(resolve_pointer(doc, "/items/1/id"), 8)

    def test_resolve_escaped_keys(self):
        doc = {"a/b": {"m~n": "hit"}}
        self.assertEqual(resolve_pointer(doc, "/a~1b/m~0n"), "hit")

    def test_escape_token_roundtrip(self):
        raw = "x/y~z"
        self.assertEqual(unescape_token(escape_token(raw)), raw)

    def test_traversal_does_not_mutate_input(self):
        doc = {"a": [1, {"b": 2}]}
        snapshot = copy.deepcopy(doc)
        resolve_pointer(doc, "/a/1/b")
        apply_patch(doc, [{"op": "replace", "path": "/a/1/b", "value": 3}])
        self.assertEqual(doc, snapshot)


class AddTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/k", "value": 1}]), {"k": 1})

    def test_add_replaces_existing_object_member(self):
        out = apply_patch({"k": 1}, [{"op": "add", "path": "/k", "value": 2}])
        self.assertEqual(out, {"k": 2})

    def test_add_array_inserts_at_index(self):
        out = apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}])
        self.assertEqual(out, [1, 2, 3])

    def test_add_array_dash_appends(self):
        out = apply_patch([1], [{"op": "add", "path": "/-", "value": 2}])
        self.assertEqual(out, [1, 2])

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_value_is_copied(self):
        value = {"x": [1]}
        out = apply_patch({}, [{"op": "add", "path": "/k", "value": value}])
        out["k"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class RemoveTests(unittest.TestCase):
    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self):
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/0"}]), [2, 3])

    def test_remove_missing_key_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": "/nope"}])

    def test_remove_root_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_array_element(self):
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 9}]), [1, 9])

    def test_replace_missing_key_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")


class MoveTests(unittest.TestCase):
    def test_move_object_member(self):
        out = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}])
        self.assertEqual(out, {"b": 1})

    def test_move_array_element(self):
        out = apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/2"}])
        self.assertEqual(out, [2, 3, 1])

    def test_move_to_same_location_is_noop(self):
        out = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}])
        self.assertEqual(out, {"a": 1})

    def test_move_missing_source_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "from": "/x", "path": "/y"}])


class CopyTests(unittest.TestCase):
    def test_copy_object_member(self):
        out = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(out, {"a": [1], "b": [1]})

    def test_copy_is_deep(self):
        out = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        out["b"].append(2)
        self.assertEqual(out["a"], [1])

    def test_copy_missing_source_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": "/x", "path": "/y"}])


class TestOpTests(unittest.TestCase):
    def test_test_passes_on_equal_value(self):
        out = apply_patch({"a": {"b": [1, 2]}}, [{"op": "test", "path": "/a/b", "value": [1, 2]}])
        self.assertEqual(out, {"a": {"b": [1, 2]}})

    def test_test_fails_on_different_value(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_distinguishes_bool_from_int(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_test_missing_path_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])


class AtomicRollbackTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 99},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "test", "path": "/a", "value": 1},  # fails: op 0 already set a to 99
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failed_op_leaves_input_unchanged(self):
        doc = {"a": [1]}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "remove", "path": "/missing"},
            ])
        self.assertEqual(doc, snapshot)

    def test_failed_patch_does_not_return_partial_result(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "test", "path": "/a", "value": 2},
            ])

    def test_successful_patch_is_applied_in_order(self):
        out = apply_patch({}, [
            {"op": "add", "path": "/a", "value": 1},
            {"op": "test", "path": "/a", "value": 1},
            {"op": "replace", "path": "/a", "value": 2},
        ])
        self.assertEqual(out, {"a": 2})


class EscapingPatchTests(unittest.TestCase):
    def test_add_with_escaped_key(self):
        out = apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1}])
        self.assertEqual(out, {"a/b": 1})

    def test_add_with_tilde_key(self):
        out = apply_patch({}, [{"op": "add", "path": "/m~0n", "value": 1}])
        self.assertEqual(out, {"m~n": 1})

    def test_invalid_escape_in_patch_path_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a~2", "value": 1}])


class ArrayIndexErrorTests(unittest.TestCase):
    # C3: invalid array indices
    def test_add_index_past_end_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/5", "value": 2}])

    def test_replace_index_out_of_range_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 2}])

    def test_remove_index_out_of_range_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_negative_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/-1"}])

    def test_leading_zero_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_non_numeric_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "test", "path": "/x", "value": 1}])

    def test_dash_not_valid_for_replace(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 0}])


class MissingParentTests(unittest.TestCase):
    # C3: missing parents
    def test_add_missing_parent_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_resolve_through_scalar_fails(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/a/b")

    def test_copy_into_missing_parent_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/x/y"}])

    def test_move_into_missing_parent_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/x/y"}])


class MovePrefixTests(unittest.TestCase):
    # C3: moving a prefix into its own descendant
    def test_move_into_own_child_fails(self):
        with self.assertRaisesRegex(JsonPatchError, "own descendant"):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_into_direct_child_fails(self):
        with self.assertRaisesRegex(JsonPatchError, "own descendant"):
            apply_patch({"a": {}}, [{"op": "move", "from": "/a", "path": "/a/x"}])

    def test_move_sibling_with_shared_string_prefix_allowed(self):
        # "/ab" is not a descendant of "/a" even though the strings share a prefix.
        out = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(out, {"ab": 1})


class PatchShapeTests(unittest.TestCase):
    def test_unknown_op_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])

    def test_missing_value_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "path": "/a"}])

    def test_operation_not_object_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_pointer_without_leading_slash_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "a", "value": 1}])


if __name__ == "__main__":
    unittest.main()
