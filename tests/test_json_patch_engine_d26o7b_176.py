import copy
import unittest

from repo_ready.json_patch_engine_d26o7b_176 import (
    JsonPatchError,
    JsonPatchOperationError,
    JsonPatchPointerError,
    JsonPatchTestError,
    apply_patch,
    json_equal,
    parse_pointer,
    resolve_pointer,
)


class PointerTests(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self):
        self.assertEqual(parse_pointer(""), [])

    def test_tilde_one_unescapes_to_slash(self):
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])

    def test_tilde_zero_unescapes_to_tilde(self):
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])

    def test_tilde_zero_one_order_is_not_double_decoded(self):
        # "~01" must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_escape_rejected(self):
        with self.assertRaises(JsonPatchPointerError):
            parse_pointer("/a~2b")

    def test_dangling_tilde_rejected(self):
        with self.assertRaises(JsonPatchPointerError):
            parse_pointer("/a~")

    def test_pointer_without_leading_slash_rejected(self):
        with self.assertRaises(JsonPatchPointerError):
            parse_pointer("a/b")

    def test_resolve_through_dicts_and_lists(self):
        doc = {"a": [{"b/c": 7}]}
        self.assertEqual(resolve_pointer(doc, "/a/0/b~1c"), 7)

    def test_resolve_missing_member_rejected(self):
        with self.assertRaises(JsonPatchPointerError):
            resolve_pointer({"a": 1}, "/b")

    def test_resolve_out_of_range_index_rejected(self):
        with self.assertRaises(JsonPatchPointerError):
            resolve_pointer({"a": [1]}, "/a/1")

    def test_resolve_leading_zero_index_rejected(self):
        with self.assertRaises(JsonPatchPointerError):
            resolve_pointer({"a": [1, 2]}, "/a/01")

    def test_resolve_traverse_scalar_rejected(self):
        with self.assertRaises(JsonPatchPointerError):
            resolve_pointer({"a": 1}, "/a/b")


class JsonEqualTests(unittest.TestCase):
    def test_bool_is_not_number(self):
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(0, False))

    def test_int_equals_float(self):
        self.assertTrue(json_equal(1, 1.0))

    def test_nested_structures(self):
        self.assertTrue(json_equal({"a": [1, {"b": None}]}, {"a": [1.0, {"b": None}]}))
        self.assertFalse(json_equal({"a": [1]}, {"a": [1, 2]}))


class AddTests(unittest.TestCase):
    def test_add_dict_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_list_insert_at_index(self):
        self.assertEqual(apply_patch({"a": [1, 3]}, [{"op": "add", "path": "/a/1", "value": 2}]), {"a": [1, 2, 3]})

    def test_add_list_dash_appends(self):
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "add", "path": "/a/-", "value": 2}]), {"a": [1, 2]})

    def test_add_list_index_at_length_allowed(self):
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "add", "path": "/a/1", "value": 2}]), {"a": [1, 2]})

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_invalid_index_beyond_length_rejected(self):
        with self.assertRaises(JsonPatchOperationError):
            apply_patch({"a": [1]}, [{"op": "add", "path": "/a/2", "value": 2}])

    def test_add_negative_index_rejected(self):
        with self.assertRaises(JsonPatchOperationError):
            apply_patch({"a": [1]}, [{"op": "add", "path": "/a/-1", "value": 2}])

    def test_add_missing_parent_rejected(self):
        with self.assertRaises(JsonPatchPointerError):
            apply_patch({}, [{"op": "add", "path": "/x/y", "value": 1}])

    def test_add_into_scalar_parent_rejected(self):
        with self.assertRaises(JsonPatchOperationError):
            apply_patch({"x": 1}, [{"op": "add", "path": "/x/y", "value": 1}])

    def test_add_missing_value_rejected(self):
        with self.assertRaises(JsonPatchOperationError):
            apply_patch({}, [{"op": "add", "path": "/x"}])


class RemoveTests(unittest.TestCase):
    def test_remove_dict_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element(self):
        self.assertEqual(apply_patch({"a": [1, 2, 3]}, [{"op": "remove", "path": "/a/1"}]), {"a": [1, 3]})

    def test_remove_missing_member_rejected(self):
        with self.assertRaises(JsonPatchPointerError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_list_index_out_of_range_rejected(self):
        with self.assertRaises(JsonPatchPointerError):
            apply_patch({"a": [1]}, [{"op": "remove", "path": "/a/1"}])

    def test_remove_dash_rejected(self):
        with self.assertRaises(JsonPatchPointerError):
            apply_patch({"a": [1]}, [{"op": "remove", "path": "/a/-"}])

    def test_remove_root_rejected(self):
        with self.assertRaises(JsonPatchOperationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_list_element(self):
        self.assertEqual(apply_patch({"a": [1, 2]}, [{"op": "replace", "path": "/a/0", "value": 0}]), {"a": [0, 2]})

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_replace_missing_member_rejected(self):
        with self.assertRaises(JsonPatchPointerError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_replace_list_index_out_of_range_rejected(self):
        with self.assertRaises(JsonPatchPointerError):
            apply_patch({"a": [1]}, [{"op": "replace", "path": "/a/3", "value": 1}])


class MoveTests(unittest.TestCase):
    def test_move_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}]), {"b": 1})

    def test_move_list_element(self):
        self.assertEqual(
            apply_patch({"a": [1, 2, 3]}, [{"op": "move", "from": "/a/0", "path": "/a/2"}]),
            {"a": [2, 3, 1]},
        )

    def test_move_missing_source_rejected(self):
        with self.assertRaises(JsonPatchPointerError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/x", "path": "/b"}])

    def test_move_prefix_into_own_descendant_rejected(self):
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPatchOperationError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_root_into_descendant_rejected(self):
        with self.assertRaises(JsonPatchOperationError):
            apply_patch({"a": 1}, [{"op": "move", "from": "", "path": "/a"}])

    def test_move_missing_from_rejected(self):
        with self.assertRaises(JsonPatchOperationError):
            apply_patch({"a": 1}, [{"op": "move", "path": "/b"}])


class CopyTests(unittest.TestCase):
    def test_copy_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/b"}]), {"a": 1, "b": 1})

    def test_copy_is_deep(self):
        out = apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        out["b"]["x"].append(2)
        self.assertEqual(out["a"], {"x": [1]})

    def test_copy_missing_source_rejected(self):
        with self.assertRaises(JsonPatchPointerError):
            apply_patch({}, [{"op": "copy", "from": "/x", "path": "/y"}])

    def test_copy_missing_parent_rejected(self):
        with self.assertRaises(JsonPatchPointerError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/no/where"}])


class TestOpTests(unittest.TestCase):
    def test_test_passes_with_equal_value(self):
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "test", "path": "/a", "value": [1]}]), {"a": [1]})

    def test_test_fails_on_different_value(self):
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_distinguishes_bool_from_int(self):
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_missing_path_rejected(self):
        with self.assertRaises(JsonPatchPointerError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])


class AtomicRollbackTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "list": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 99},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 1},  # fails: /a is now 99
        ]
        with self.assertRaises(JsonPatchTestError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_failed_test_after_successful_ops_returns_no_partial_result(self):
        doc = {"a": 1}
        with self.assertRaises(JsonPatchTestError):
            apply_patch(doc, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "test", "path": "/a", "value": 5},
            ])
        self.assertEqual(doc, {"a": 1})

    def test_failed_move_leaves_input_unchanged(self):
        doc = {"a": [1, 2]}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "move", "from": "/a/0", "path": "/b"},
                {"op": "remove", "path": "/missing"},
            ])
        self.assertEqual(doc, {"a": [1, 2]})

    def test_input_not_mutated_on_success(self):
        doc = {"a": {"b": [1]}}
        original = copy.deepcopy(doc)
        out = apply_patch(doc, [
            {"op": "add", "path": "/a/b/-", "value": {"c": 1}},
            {"op": "move", "from": "/a/b", "path": "/z"},
            {"op": "copy", "from": "/z", "path": "/y"},
            {"op": "test", "path": "/y/0", "value": 1},
        ])
        self.assertEqual(doc, original)
        self.assertEqual(out, {"a": {}, "z": [1, {"c": 1}], "y": [1, {"c": 1}]})

    def test_patch_value_not_aliased_into_result(self):
        value = {"k": [1]}
        patch = [{"op": "add", "path": "/x", "value": value}]
        out = apply_patch({}, patch)
        out["x"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class EscapingPatchTests(unittest.TestCase):
    def test_add_key_with_slash_and_tilde(self):
        out = apply_patch({"a/b": {}}, [{"op": "add", "path": "/a~1b/m~0n", "value": 1}])
        self.assertEqual(out, {"a/b": {"m~n": 1}})

    def test_remove_escaped_key(self):
        self.assertEqual(apply_patch({"a/b": 1}, [{"op": "remove", "path": "/a~1b"}]), {})


class PatchShapeErrorTests(unittest.TestCase):
    def test_patch_must_be_list(self):
        with self.assertRaises(JsonPatchOperationError):
            apply_patch({}, {"op": "add"})

    def test_operation_must_be_object(self):
        with self.assertRaises(JsonPatchOperationError):
            apply_patch({}, ["add"])

    def test_unknown_op_rejected(self):
        with self.assertRaises(JsonPatchOperationError):
            apply_patch({}, [{"op": "frobnicate", "path": ""}])

    def test_missing_path_rejected(self):
        with self.assertRaises(JsonPatchOperationError):
            apply_patch({}, [{"op": "remove"}])

    def test_non_string_path_rejected(self):
        with self.assertRaises(JsonPatchOperationError):
            apply_patch({}, [{"op": "remove", "path": 3}])

    def test_bad_pointer_in_patch_is_json_patch_error(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "a"}])


if __name__ == "__main__":
    unittest.main()
