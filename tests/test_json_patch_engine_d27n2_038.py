import copy
import unittest

from repo_ready.json_patch_engine_d27n2_038 import (
    JsonPatchError,
    JsonPointerError,
    PatchOperationError,
    apply_patch,
    escape_token,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class PointerTests(unittest.TestCase):
    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), [])

    def test_unescape_tilde_one_and_tilde_zero(self):
        self.assertEqual(unescape_token("a~1b"), "a/b")
        self.assertEqual(unescape_token("m~0n"), "m~n")

    def test_unescape_order_is_tilde_one_then_tilde_zero(self):
        # "~01" must decode to "~1", not "/".
        self.assertEqual(unescape_token("~01"), "~1")

    def test_invalid_escape_rejected(self):
        with self.assertRaises(JsonPointerError):
            unescape_token("a~2b")
        with self.assertRaises(JsonPointerError):
            unescape_token("trailing~")

    def test_pointer_must_start_with_slash(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_escape_round_trip(self):
        for token in ["a/b", "m~n", "~/~1", "plain"]:
            self.assertEqual(unescape_token(escape_token(token)), token)

    def test_resolve_dict_and_list(self):
        doc = {"a/b": [10, {"c~d": 3}]}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/c~0d"), 3)
        self.assertEqual(resolve_pointer(doc, "/a~1b/0"), 10)

    def test_resolve_rejects_bad_index_and_missing_key(self):
        doc = {"l": [1, 2]}
        for pointer in ["/l/2", "/l/-", "/l/01", "/l/-1", "/l/x", "/missing"]:
            with self.assertRaises(JsonPointerError, msg=pointer):
                resolve_pointer(doc, pointer)

    def test_resolve_rejects_traversing_scalar(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/a/b")


class InputNotMutatedTests(unittest.TestCase):
    def test_success_does_not_mutate_input(self):
        doc = {"a": [1, {"b": 2}]}
        snapshot = copy.deepcopy(doc)
        result = apply_patch(doc, [
            {"op": "add", "path": "/a/1/c", "value": 3},
            {"op": "replace", "path": "/a/0", "value": 9},
        ])
        self.assertEqual(doc, snapshot)
        self.assertEqual(result, {"a": [9, {"b": 2, "c": 3}]})

    def test_failure_does_not_mutate_input(self):
        doc = {"a": [1]}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "add", "path": "/a/-", "value": 2},
                {"op": "remove", "path": "/nope"},
            ])
        self.assertEqual(doc, snapshot)

    def test_added_value_is_copied_not_aliased(self):
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class AddTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": 1}]), {"a": 1})

    def test_add_replaces_existing_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})

    def test_add_array_insert_middle(self):
        self.assertEqual(
            apply_patch({"l": [1, 3]}, [{"op": "add", "path": "/l/1", "value": 2}]),
            {"l": [1, 2, 3]},
        )

    def test_add_array_append_with_dash(self):
        self.assertEqual(
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/-", "value": 2}]),
            {"l": [1, 2]},
        )

    def test_add_array_index_equal_to_length_allowed(self):
        self.assertEqual(
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/1", "value": 2}]),
            {"l": [1, 2]},
        )

    def test_add_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_index_beyond_length_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/2", "value": 2}])

    def test_add_missing_parent_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_into_scalar_parent_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_without_value_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "add", "path": "/a"}])


class RemoveTests(unittest.TestCase):
    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self):
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/1"}]), {"l": [1, 3]})

    def test_remove_missing_key_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])

    def test_remove_out_of_range_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/1"}])

    def test_remove_root_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_array_element(self):
        self.assertEqual(apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/0", "value": 0}]), {"l": [0, 2]})

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_replace_missing_key_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_array_index_at_length_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/1", "value": 1}])

    def test_replace_dash_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/-", "value": 1}])


class MoveTests(unittest.TestCase):
    def test_move_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}]),
            {"b": 1},
        )

    def test_move_array_element(self):
        self.assertEqual(
            apply_patch({"l": [1, 2, 3]}, [{"op": "move", "from": "/l/0", "path": "/l/2"}]),
            {"l": [2, 3, 1]},
        )

    def test_move_to_same_path_is_noop(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_prefix_into_own_descendant_rejected(self):
        doc = {"a": {"b": 1}}
        with self.assertRaises(PatchOperationError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/c"}])

    def test_move_prefix_into_own_descendant_not_confused_with_sibling(self):
        # "/ab" is not a descendant of "/a".
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}]),
            {"ab": 1},
        )

    def test_move_missing_source_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])

    def test_move_missing_from_field_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "move", "path": "/b"}])


class CopyTests(unittest.TestCase):
    def test_copy_object_member(self):
        self.assertEqual(
            apply_patch({"a": {"x": 1}}, [{"op": "copy", "from": "/a", "path": "/b"}]),
            {"a": {"x": 1}, "b": {"x": 1}},
        )

    def test_copy_is_deep(self):
        result = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        result["b"].append(2)
        self.assertEqual(result["a"], [1])

    def test_copy_missing_source_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])

    def test_copy_into_missing_parent_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/x/y"}])


class TestOpTests(unittest.TestCase):
    def test_test_passes_and_keeps_document(self):
        self.assertEqual(
            apply_patch({"a": [1, {"b": "c"}]}, [{"op": "test", "path": "/a", "value": [1, {"b": "c"}]}]),
            {"a": [1, {"b": "c"}]},
        )

    def test_test_failure_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_bool_is_not_number(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])

    def test_test_missing_path_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])

    def test_atomic_rollback_after_failed_test(self):
        doc = {"a": 1, "l": [1, 2]}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(PatchOperationError):
            apply_patch(doc, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "remove", "path": "/l/0"},
                {"op": "replace", "path": "/a", "value": 99},
                {"op": "test", "path": "/a", "value": 1},  # fails: /a was replaced with 99
            ])
        self.assertEqual(doc, snapshot)

    def test_failed_test_discards_earlier_changes(self):
        # Earlier ops succeeded; the failing test must prevent any result.
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [
                {"op": "replace", "path": "/a", "value": 2},
                {"op": "test", "path": "/a", "value": 1},
            ])


class ErrorHandlingTests(unittest.TestCase):
    def test_patch_must_be_list(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, {"op": "add"})
        with self.assertRaises(PatchOperationError):
            apply_patch({}, "add")

    def test_operation_must_be_object(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, ["add"])

    def test_unknown_op_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])

    def test_missing_op_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"path": "/a", "value": 1}])

    def test_path_must_be_string(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "add", "path": 3, "value": 1}])

    def test_invalid_escape_in_path_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/a~2"}])

    def test_pointer_without_leading_slash_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "a"}])

    def test_errors_are_json_patch_errors(self):
        self.assertTrue(issubclass(PatchOperationError, JsonPatchError))
        self.assertTrue(issubclass(JsonPointerError, JsonPatchError))


class EscapingInPatchTests(unittest.TestCase):
    def test_escaped_keys_in_operations(self):
        doc = {"a/b": 1, "m~n": 2}
        result = apply_patch(doc, [
            {"op": "replace", "path": "/a~1b", "value": 10},
            {"op": "move", "from": "/m~0n", "path": "/x~1y"},
        ])
        self.assertEqual(result, {"a/b": 10, "x/y": 2})


if __name__ == "__main__":
    unittest.main()
