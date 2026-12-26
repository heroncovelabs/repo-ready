import copy
import unittest

from repo_ready.json_patch_engine_d26o7a_113 import (
    JsonPatchError,
    apply_patch,
    escape_token,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class TestPointer(unittest.TestCase):
    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), [])

    def test_tilde_one_unescapes_to_slash(self):
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])

    def test_tilde_zero_unescapes_to_tilde(self):
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])

    def test_tilde_zero_one_order_is_not_double_decoded(self):
        # "~01" must decode to "~1", not "/".
        self.assertEqual(unescape_token("~01"), "~1")

    def test_escape_round_trip(self):
        raw = "a/b~c"
        self.assertEqual(unescape_token(escape_token(raw)), raw)
        self.assertEqual(escape_token(raw), "a~1b~0c")

    def test_invalid_tilde_escape_rejected(self):
        with self.assertRaises(JsonPatchError):
            parse_pointer("/a~2b")
        with self.assertRaises(JsonPatchError):
            parse_pointer("/trailing~")

    def test_pointer_must_start_with_slash(self):
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_resolve_traverses_dicts_and_lists(self):
        doc = {"a/b": [10, {"c~d": "deep"}]}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/c~0d"), "deep")
        self.assertEqual(resolve_pointer(doc, "/a~1b/0"), 10)

    def test_resolve_missing_key_errors(self):
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": 1}, "/b")

    def test_resolve_list_index_out_of_range_errors(self):
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": [1]}, "/a/1")

    def test_resolve_through_scalar_errors(self):
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": 1}, "/a/b")

    def test_apply_does_not_mutate_input(self):
        doc = {"a": [1, {"b": 2}]}
        snapshot = copy.deepcopy(doc)
        result = apply_patch(doc, [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "replace", "path": "/a/1/b", "value": 9},
        ])
        self.assertEqual(doc, snapshot)
        self.assertEqual(result, {"a": [1, {"b": 9}, 3]})

    def test_applied_value_is_not_aliased_to_input(self):
        doc = {"src": {"x": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/src", "path": "/dst"}])
        result["dst"]["x"].append(2)
        self.assertEqual(doc, {"src": {"x": [1]}})


class TestOperations(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/k", "value": 1}]), {"k": 1})

    def test_add_list_insert_at_index(self):
        self.assertEqual(
            apply_patch({"a": [1, 3]}, [{"op": "add", "path": "/a/1", "value": 2}]),
            {"a": [1, 2, 3]},
        )

    def test_add_list_append_with_dash(self):
        self.assertEqual(
            apply_patch({"a": [1]}, [{"op": "add", "path": "/a/-", "value": 2}]),
            {"a": [1, 2]},
        )

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"x": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element(self):
        self.assertEqual(apply_patch({"a": [1, 2, 3]}, [{"op": "remove", "path": "/a/1"}]), {"a": [1, 3]})

    def test_remove_root_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_replace_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_requires_existing_target(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 5}])

    def test_move_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}]),
            {"b": 1},
        )

    def test_move_list_element(self):
        self.assertEqual(
            apply_patch({"a": [1, 2, 3]}, [{"op": "move", "from": "/a/0", "path": "/a/2"}]),
            {"a": [2, 3, 1]},
        )

    def test_move_to_same_path_is_noop(self):
        doc = {"a": [1]}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy_object_member(self):
        self.assertEqual(
            apply_patch({"a": {"x": 1}}, [{"op": "copy", "from": "/a", "path": "/b"}]),
            {"a": {"x": 1}, "b": {"x": 1}},
        )

    def test_copy_missing_source_errors(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": "/nope", "path": "/b"}])

    def test_test_op_passes_on_equal_value(self):
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(
            apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "x"}]}]),
            doc,
        )

    def test_test_op_fails_on_different_value(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_op_distinguishes_bool_from_number(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])

    def test_test_op_missing_path_errors(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])

    def test_test_op_null_matches_null(self):
        apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": None}])


class TestAtomicRollback(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 99},
            {"op": "add", "path": "/list/-", "value": 3},
            # Evaluated against the partially patched doc, where /a is 99.
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failed_later_op_returns_no_partial_result(self):
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "remove", "path": "/missing"},
            ])
        self.assertEqual(doc, {"a": 1})

    def test_failed_move_leaves_source_intact(self):
        doc = {"a": [1, 2]}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a/0", "path": "/a/9"}])
        self.assertEqual(doc, {"a": [1, 2]})


class TestInvalidIndicesAndParents(unittest.TestCase):
    def test_leading_zero_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1, 2]}, [{"op": "replace", "path": "/a/01", "value": 0}])

    def test_non_numeric_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "add", "path": "/a/x", "value": 0}])

    def test_negative_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "remove", "path": "/a/-1"}])

    def test_add_index_past_end_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "add", "path": "/a/3", "value": 0}])

    def test_add_index_equal_to_length_allowed(self):
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "add", "path": "/a/1", "value": 2}]), {"a": [1, 2]})

    def test_remove_index_out_of_range_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "remove", "path": "/a/1"}])

    def test_dash_not_valid_for_remove(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "remove", "path": "/a/-"}])

    def test_missing_parent_for_add_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_missing_parent_for_move_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/x/y"}])

    def test_scalar_parent_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_move_prefix_into_own_descendant_rejected(self):
        doc = {"a": {"b": {"c": 1}}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/x"}])
        self.assertEqual(doc, {"a": {"b": {"c": 1}}})

    def test_move_root_into_descendant_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "", "path": "/a"}])


class TestMalformedPatch(unittest.TestCase):
    def test_patch_must_be_list(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})

    def test_operation_must_be_object(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_unknown_op_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])

    def test_missing_value_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "path": "/a"}])

    def test_error_names_operation_index(self):
        with self.assertRaisesRegex(JsonPatchError, "operation 1"):
            apply_patch({}, [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/zzz"},
            ])


if __name__ == "__main__":
    unittest.main()
