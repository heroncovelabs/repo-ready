import copy
import unittest

from repo_ready.json_patch_engine_d25o6a_088 import (
    JsonPatchError,
    PatchOperationError,
    PatchTestFailed,
    PointerError,
    apply_patch,
    json_equal,
    parse_pointer,
    unescape_token,
)


class PointerTests(unittest.TestCase):
    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), [])

    def test_unescape_tilde_one_and_tilde_zero(self):
        self.assertEqual(parse_pointer("/a~1b/c~0d"), ["a/b", "c~d"])

    def test_tilde_zero_one_is_not_double_decoded(self):
        # "~01" must decode to "~1", not to "/".
        self.assertEqual(unescape_token("~01"), "~1")

    def test_invalid_escape_rejected(self):
        with self.assertRaises(PointerError):
            parse_pointer("/a~2b")

    def test_dangling_tilde_rejected(self):
        with self.assertRaises(PointerError):
            unescape_token("abc~")

    def test_pointer_without_leading_slash_rejected(self):
        with self.assertRaises(PointerError):
            parse_pointer("foo")

    def test_non_string_pointer_rejected(self):
        with self.assertRaises(PointerError):
            parse_pointer(3)  # type: ignore[arg-type]

    def test_traversal_into_dict_and_list(self):
        doc = {"a": [{"b": 1}, {"b": 2}]}
        self.assertTrue(apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": 2}]))

    def test_input_not_mutated_by_traversal_or_patch(self):
        doc = {"a": {"b": [1, 2]}}
        patch = [{"op": "add", "path": "/a/b/-", "value": {"x": 1}}]
        snapshot_doc = copy.deepcopy(doc)
        snapshot_patch = copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        self.assertEqual(doc, snapshot_doc)
        self.assertEqual(patch, snapshot_patch)
        self.assertEqual(result, {"a": {"b": [1, 2, {"x": 1}]}})

    def test_escaped_keys_resolve_in_documents(self):
        doc = {"a/b": {"c~d": 5}}
        result = apply_patch(doc, [{"op": "replace", "path": "/a~1b/c~0d", "value": 6}])
        self.assertEqual(result, {"a/b": {"c~d": 6}})


class OperationTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
            {"a": 1, "b": 2},
        )

    def test_add_list_insert_middle(self):
        self.assertEqual(
            apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3]
        )

    def test_add_list_dash_appends(self):
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2]
        )

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element(self):
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_replace_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"}
        )

    def test_replace_list_element(self):
        self.assertEqual(
            apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 5}]), [5, 2]
        )

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": None}]), None)

    def test_move_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1, "b": {}}, [{"op": "move", "from": "/a", "path": "/b/c"}]),
            {"b": {"c": 1}},
        )

    def test_move_onto_same_location_is_noop(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_duplicates_value_independently(self):
        result = apply_patch(
            {"a": [1]},
            [
                {"op": "copy", "from": "/a", "path": "/b"},
                {"op": "add", "path": "/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": [1], "b": [1, 2]})

    def test_test_success_returns_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1}]), {"a": 1})

    def test_test_bool_is_not_equal_to_int(self):
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_json_equal_nested(self):
        self.assertTrue(json_equal({"a": [1, {"b": None}]}, {"a": [1.0, {"b": None}]}))
        self.assertFalse(json_equal({"a": [1]}, {"a": [1, 2]}))


class AtomicityTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "list": [1, 2]}
        patch = [
            {"op": "replace", "path": "/a", "value": 99},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "test", "path": "/a", "value": 1},  # fails: /a is 99 by now
        ]
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(PatchTestFailed) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, 2)
        self.assertEqual(doc, snapshot)

    def test_failed_test_op_raises_no_partial_result(self):
        with self.assertRaises(PatchTestFailed):
            apply_patch(
                {"a": [1]},
                [
                    {"op": "remove", "path": "/a/0"},
                    {"op": "test", "path": "/a", "value": [1]},
                ],
            )

    def test_later_failure_rolls_back_move(self):
        doc = {"a": 1, "b": 2}
        with self.assertRaises(PatchOperationError):
            apply_patch(
                doc,
                [
                    {"op": "move", "from": "/a", "path": "/c"},
                    {"op": "remove", "path": "/missing"},
                ],
            )
        self.assertEqual(doc, {"a": 1, "b": 2})


class ValidationTests(unittest.TestCase):
    def test_array_index_leading_zero_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_array_index_non_numeric_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch([1, 2], [{"op": "remove", "path": "/x"}])

    def test_array_index_negative_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch([1, 2], [{"op": "remove", "path": "/-1"}])

    def test_array_index_past_end_for_add_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch([1, 2], [{"op": "add", "path": "/3", "value": 0}])

    def test_array_index_at_length_for_remove_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch([1, 2], [{"op": "remove", "path": "/2"}])

    def test_dash_rejected_for_remove_and_replace(self):
        with self.assertRaises(PatchOperationError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])
        with self.assertRaises(PatchOperationError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 0}])

    def test_missing_parent_for_add_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_missing_parent_for_copy_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/x/y"}])

    def test_missing_parent_for_move_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/x/y"}])

    def test_missing_source_for_move_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/zz", "path": "/b"}])

    def test_traverse_through_scalar_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 2}])

    def test_move_prefix_into_own_descendant_rejected(self):
        doc = {"a": {"b": {}}}
        with self.assertRaises(PatchOperationError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_move_root_into_descendant_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "move", "from": "", "path": "/a"}])

    def test_move_sibling_with_shared_prefix_allowed(self):
        # "/ab" is not a descendant of "/a"; only true path-segment prefixes count.
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_remove_root_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_unsupported_op_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])

    def test_missing_value_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "copy", "path": "/a"}])

    def test_patch_must_be_list(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})  # type: ignore[arg-type]

    def test_operation_must_be_object(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, ["add"])  # type: ignore[list-item]

    def test_error_is_json_patch_error(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": "/nope"}])


if __name__ == "__main__":
    unittest.main()
