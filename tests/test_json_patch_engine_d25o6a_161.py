import copy
import unittest

from repo_ready.json_patch_engine_d25o6a_161 import (
    JsonPatchError,
    JsonPointerError,
    PatchOperationError,
    PatchTestFailed,
    apply_patch,
    json_equal,
    parse_pointer,
    resolve_pointer,
)


class PointerTests(unittest.TestCase):
    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_one_as_slash(self):
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])

    def test_unescapes_tilde_zero_as_tilde(self):
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])

    def test_tilde_zero_one_decodes_in_rfc_order(self):
        # "~01" must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_rejects_invalid_tilde_escape(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("/a~2b")

    def test_rejects_trailing_tilde(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("/a~")

    def test_rejects_pointer_without_leading_slash(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_rejects_non_string_pointer(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer(None)

    def test_resolve_traverses_dicts_and_lists(self):
        doc = {"a": [{"b": 7}, {"c~d": [1, 2]}]}
        self.assertEqual(resolve_pointer(doc, "/a/0/b"), 7)
        self.assertEqual(resolve_pointer(doc, "/a/1/c~0d/1"), 2)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_missing_key_raises(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/b")

    def test_resolve_list_index_out_of_range_raises(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": [1]}, "/a/1")

    def test_resolve_descend_into_scalar_raises(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/a/b")


class JsonEqualTests(unittest.TestCase):
    def test_bool_is_not_equal_to_int(self):
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(0, False))

    def test_nested_structures_compare_by_value(self):
        self.assertTrue(json_equal({"a": [1, {"b": None}]}, {"a": [1, {"b": None}]}))
        self.assertFalse(json_equal({"a": [1]}, {"a": [1, 2]}))
        self.assertFalse(json_equal({"a": 1}, {"b": 1}))


class AddTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_list_inserts_at_index(self):
        out = apply_patch({"l": [1, 3]}, [{"op": "add", "path": "/l/1", "value": 2}])
        self.assertEqual(out, {"l": [1, 2, 3]})

    def test_add_list_dash_appends(self):
        out = apply_patch({"l": [1]}, [{"op": "add", "path": "/l/-", "value": 2}])
        self.assertEqual(out, {"l": [1, 2]})

    def test_add_list_at_length_index_appends(self):
        out = apply_patch({"l": [1]}, [{"op": "add", "path": "/l/1", "value": 2}])
        self.assertEqual(out, {"l": [1, 2]})

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])


class RemoveTests(unittest.TestCase):
    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element(self):
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/1"}]), {"l": [1, 3]})

    def test_remove_missing_member_fails(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_root_fails(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_list_element(self):
        self.assertEqual(apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/0", "value": 0}]), {"l": [0, 2]})

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_replace_missing_target_fails(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_replace_list_index_past_end_fails(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/1", "value": 1}])


class MoveTests(unittest.TestCase):
    def test_move_object_member(self):
        self.assertEqual(
            apply_patch({"a": {"x": 1}, "b": {}}, [{"op": "move", "from": "/a/x", "path": "/b/y"}]),
            {"a": {}, "b": {"y": 1}},
        )

    def test_move_list_element(self):
        out = apply_patch({"l": [1, 2, 3]}, [{"op": "move", "from": "/l/0", "path": "/l/-"}])
        self.assertEqual(out, {"l": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_missing_source_fails(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/z", "path": "/b"}])

    def test_move_prefix_into_own_descendant_fails(self):
        doc = {"a": {"b": {}}}
        with self.assertRaises(PatchOperationError) as ctx:
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertEqual(ctx.exception.index, 0)
        self.assertIn("descendant", str(ctx.exception))
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_move_root_into_descendant_fails(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "move", "from": "", "path": "/x"}])


class CopyTests(unittest.TestCase):
    def test_copy_object_member(self):
        self.assertEqual(
            apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a/x", "path": "/b"}]),
            {"a": {"x": [1]}, "b": [1]},
        )

    def test_copy_is_deep(self):
        out = apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        out["b"]["x"].append(2)
        self.assertEqual(out["a"], {"x": [1]})

    def test_copy_missing_source_fails(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "copy", "from": "/nope", "path": "/b"}])


class TestOpTests(unittest.TestCase):
    def test_test_passes_on_equal_value(self):
        doc = {"a": [1, {"b": True}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": True}]}]), doc)

    def test_test_fails_on_different_value(self):
        with self.assertRaises(PatchOperationError) as ctx:
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])
        self.assertIsInstance(ctx.exception.__cause__, PatchTestFailed)

    def test_test_distinguishes_bool_from_int(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_test_missing_path_fails(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/b", "value": 1}])


class AtomicityTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "l": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/l/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(PatchOperationError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, 2)
        self.assertIsInstance(ctx.exception.__cause__, PatchTestFailed)
        self.assertEqual(doc, original)

    def test_failed_later_op_returns_no_partial_result(self):
        doc = {"a": 1}
        with self.assertRaises(PatchOperationError) as ctx:
            apply_patch(doc, [{"op": "replace", "path": "/a", "value": 2}, {"op": "remove", "path": "/zz"}])
        self.assertEqual(ctx.exception.index, 1)
        self.assertEqual(doc, {"a": 1})

    def test_success_does_not_mutate_input(self):
        doc = {"a": {"b": [1, 2]}}
        patch = [{"op": "add", "path": "/a/b/-", "value": {"c": 3}}, {"op": "move", "from": "/a/b/0", "path": "/x"}]
        patch_copy = copy.deepcopy(patch)
        out = apply_patch(doc, patch)
        self.assertEqual(out, {"a": {"b": [2, {"c": 3}]}, "x": 1})
        self.assertEqual(doc, {"a": {"b": [1, 2]}})
        self.assertEqual(patch, patch_copy)

    def test_inserted_value_is_not_aliased_to_patch(self):
        value = {"k": [1]}
        patch = [{"op": "add", "path": "/a", "value": value}]
        out = apply_patch({}, patch)
        out["a"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class IndexAndParentTests(unittest.TestCase):
    def test_negative_index_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/-1", "value": 0}])

    def test_leading_zero_index_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"l": [1, 2]}, [{"op": "remove", "path": "/l/01"}])

    def test_non_numeric_index_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/x", "value": 0}])

    def test_add_index_beyond_length_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/3", "value": 0}])

    def test_dash_not_allowed_for_remove(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/-"}])

    def test_dash_not_allowed_as_intermediate_segment(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"l": [{}]}, [{"op": "add", "path": "/l/-/x", "value": 0}])

    def test_add_missing_parent_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_into_scalar_parent_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_move_missing_destination_parent_rolls_back(self):
        doc = {"a": 1}
        with self.assertRaises(PatchOperationError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/x/y"}])
        self.assertEqual(doc, {"a": 1})


class EdgeErrorTests(unittest.TestCase):
    def test_unknown_operation_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "merge", "path": "/a", "value": 1}])

    def test_missing_op_member_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"path": "/a", "value": 1}])

    def test_missing_path_member_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "add", "value": 1}])

    def test_missing_value_member_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_member_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "copy", "path": "/a"}])

    def test_operation_not_object_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, ["add"])

    def test_patch_not_list_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})

    def test_bad_escape_in_path_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/a~"}])

    def test_empty_patch_returns_copy(self):
        doc = {"a": [1]}
        out = apply_patch(doc, [])
        self.assertEqual(out, doc)
        self.assertIsNot(out, doc)


class EscapingPatchTests(unittest.TestCase):
    def test_escaped_keys_address_literal_names(self):
        doc = {"a/b": 1, "m~n": 2}
        out = apply_patch(doc, [
            {"op": "replace", "path": "/a~1b", "value": 10},
            {"op": "replace", "path": "/m~0n", "value": 20},
        ])
        self.assertEqual(out, {"a/b": 10, "m~n": 20})

    def test_add_escaped_key(self):
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/x~1y", "value": 1}]), {"x/y": 1})


if __name__ == "__main__":
    unittest.main()
