import copy
import unittest

from repo_ready.json_patch_engine_d26o7a_061 import (
    JsonPatchError,
    PatchOperationError,
    PatchTestFailed,
    PointerError,
    apply_patch,
    escape_token,
    get_value,
    json_equal,
    parse_pointer,
    unescape_token,
)


class PointerTests(unittest.TestCase):
    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), [])

    def test_unescape_tilde_one_to_slash(self):
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_unescape_tilde_zero_to_tilde(self):
        self.assertEqual(unescape_token("m~0n"), "m~n")

    def test_unescape_order_is_not_double_applied(self):
        # "~01" must become "~1" (literal), not "/".
        self.assertEqual(unescape_token("~01"), "~1")

    def test_invalid_escape_rejected(self):
        with self.assertRaises(PointerError):
            unescape_token("a~2b")

    def test_trailing_tilde_rejected(self):
        with self.assertRaises(PointerError):
            unescape_token("a~")

    def test_pointer_must_start_with_slash(self):
        with self.assertRaises(PointerError):
            parse_pointer("a/b")

    def test_escape_roundtrip(self):
        for token in ["a/b", "m~n", "~1", "x~/y"]:
            self.assertEqual(unescape_token(escape_token(token)), token)

    def test_get_value_traverses_dict_and_list(self):
        doc = {"a/b": [10, {"c~d": 7}]}
        self.assertEqual(get_value(doc, "/a~1b/1/c~0d"), 7)

    def test_get_value_missing_key_raises(self):
        with self.assertRaises(PointerError):
            get_value({"a": 1}, "/b")

    def test_get_value_into_scalar_raises(self):
        with self.assertRaises(PointerError):
            get_value({"a": 1}, "/a/b")

    def test_get_value_array_index_out_of_range(self):
        with self.assertRaises(PointerError):
            get_value({"a": [1]}, "/a/1")

    def test_get_value_rejects_leading_zero_index(self):
        with self.assertRaises(PointerError):
            get_value({"a": [1, 2]}, "/a/01")

    def test_get_value_rejects_non_numeric_index(self):
        with self.assertRaises(PointerError):
            get_value({"a": [1, 2]}, "/a/x")

    def test_get_value_rejects_dash(self):
        with self.assertRaises(PointerError):
            get_value({"a": [1, 2]}, "/a/-")

    def test_non_string_pointer_rejected(self):
        with self.assertRaises(PointerError):
            parse_pointer(None)


class EqualityTests(unittest.TestCase):
    def test_bool_is_not_int(self):
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal([False], [0]))

    def test_nested_equality(self):
        self.assertTrue(json_equal({"a": [1, {"b": None}]}, {"a": [1.0, {"b": None}]}))


class AddTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_replaces_existing_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_array_middle(self):
        self.assertEqual(apply_patch({"a": [1, 3]}, [{"op": "add", "path": "/a/1", "value": 2}]), {"a": [1, 2, 3]})

    def test_add_array_dash_appends(self):
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "add", "path": "/a/-", "value": 2}]), {"a": [1, 2]})

    def test_add_array_index_past_end_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({"a": [1]}, [{"op": "add", "path": "/a/2", "value": 2}])

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_missing_parent_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_without_value_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "add", "path": "/a"}])


class RemoveTests(unittest.TestCase):
    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self):
        self.assertEqual(apply_patch({"a": [1, 2, 3]}, [{"op": "remove", "path": "/a/1"}]), {"a": [1, 3]})

    def test_remove_missing_key_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_array_index_out_of_range_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({"a": [1]}, [{"op": "remove", "path": "/a/1"}])

    def test_remove_dash_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({"a": [1]}, [{"op": "remove", "path": "/a/-"}])

    def test_remove_root_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_array_element(self):
        self.assertEqual(apply_patch({"a": [1, 2]}, [{"op": "replace", "path": "/a/0", "value": 0}]), {"a": [0, 2]})

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_replace_missing_key_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_replace_array_index_out_of_range_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({"a": [1]}, [{"op": "replace", "path": "/a/1", "value": 1}])


class MoveCopyTests(unittest.TestCase):
    def test_move_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}]), {"b": 1})

    def test_move_array_element(self):
        doc = {"a": [1, 2, 3]}
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a/0", "path": "/a/2"}]),
            {"a": [2, 3, 1]},
        )

    def test_move_to_same_location_is_noop(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_prefix_into_own_descendant_rejected(self):
        doc = {"a": {"b": 1}}
        with self.assertRaises(PatchOperationError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_missing_source_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/x", "path": "/b"}])

    def test_move_missing_from_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "move", "path": "/b"}])

    def test_copy_member(self):
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}]), {"a": [1], "b": [1]})

    def test_copy_is_deep(self):
        result = apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}, {"op": "add", "path": "/b/x/-", "value": 2}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1, 2]}})

    def test_copy_missing_source_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({}, [{"op": "copy", "from": "/x", "path": "/y"}])


class TestOpTests(unittest.TestCase):
    def test_test_passes_on_equal_value(self):
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "test", "path": "/a", "value": [1]}]), {"a": [1]})

    def test_test_fails_on_unequal_value(self):
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_distinguishes_bool_from_int(self):
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_missing_path_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/b", "value": 1}])


class RollbackTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "list": [1, 2]}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 99},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "test", "path": "/a", "value": 1},  # fails: in-flight /a is 99
        ]
        with self.assertRaises(PatchTestFailed):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_failure_mid_patch_leaves_input_unchanged(self):
        doc = {"a": {"b": [1]}}
        before = copy.deepcopy(doc)
        with self.assertRaises(PointerError):
            apply_patch(doc, [
                {"op": "add", "path": "/a/b/-", "value": 2},
                {"op": "remove", "path": "/missing"},
            ])
        self.assertEqual(doc, before)

    def test_successful_patch_does_not_mutate_input(self):
        doc = {"a": [1, {"b": 2}]}
        before = copy.deepcopy(doc)
        patch = [{"op": "add", "path": "/a/1/c", "value": [3]}]
        patch_before = copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        self.assertEqual(result, {"a": [1, {"b": 2, "c": [3]}]})
        self.assertEqual(doc, before)
        self.assertEqual(patch, patch_before)

    def test_result_does_not_alias_value_in_patch(self):
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class PatchShapeTests(unittest.TestCase):
    def test_patch_must_be_list(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, {"op": "add"})

    def test_operation_must_be_object(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, ["add"])

    def test_unknown_operation_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "upsert", "path": "/a", "value": 1}])

    def test_errors_are_json_patch_errors(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])


class EscapingPatchTests(unittest.TestCase):
    def test_add_with_escaped_key(self):
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}]),
            {"a/b~c": 1},
        )

    def test_remove_with_escaped_key(self):
        self.assertEqual(apply_patch({"a/b": 1}, [{"op": "remove", "path": "/a~1b"}]), {})


if __name__ == "__main__":
    unittest.main()
