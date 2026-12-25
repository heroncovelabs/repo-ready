import copy
import unittest

from repo_ready.json_patch_engine_d25o4_061 import (
    JsonPatchError,
    PointerError,
    apply_patch,
    escape_token,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class PointerTests(unittest.TestCase):
    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), [])

    def test_unescape_tilde_one_to_slash(self):
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_unescape_tilde_zero_to_tilde(self):
        self.assertEqual(unescape_token("m~0n"), "m~n")

    def test_unescape_order_tilde_one_is_not_double_decoded(self):
        # "~01" must decode to "~1", not "/".
        self.assertEqual(unescape_token("~01"), "~1")

    def test_escape_round_trip(self):
        for raw in ["a/b", "m~n", "~1", "x/~0/y"]:
            self.assertEqual(unescape_token(escape_token(raw)), raw)

    def test_invalid_escape_rejected(self):
        with self.assertRaises(PointerError):
            unescape_token("bad~2")

    def test_trailing_tilde_rejected(self):
        with self.assertRaises(PointerError):
            unescape_token("bad~")

    def test_pointer_without_leading_slash_rejected(self):
        with self.assertRaises(PointerError):
            parse_pointer("a/b")

    def test_non_string_pointer_rejected(self):
        with self.assertRaises(PointerError):
            parse_pointer(3)

    def test_resolve_traverses_dicts_and_lists(self):
        doc = {"a": [{"b": 7}, {"c/d": 8}], "e~f": 9}
        self.assertEqual(resolve_pointer(doc, "/a/0/b"), 7)
        self.assertEqual(resolve_pointer(doc, "/a/1/c~1d"), 8)
        self.assertEqual(resolve_pointer(doc, "/e~0f"), 9)

    def test_resolve_missing_key_rejected(self):
        with self.assertRaises(PointerError):
            resolve_pointer({"a": 1}, "/b")

    def test_resolve_leading_zero_index_rejected(self):
        with self.assertRaises(PointerError):
            resolve_pointer({"a": [1, 2]}, "/a/01")

    def test_resolve_index_out_of_range_rejected(self):
        with self.assertRaises(PointerError):
            resolve_pointer({"a": [1, 2]}, "/a/2")

    def test_resolve_does_not_mutate_input(self):
        doc = {"a": [1]}
        before = copy.deepcopy(doc)
        resolve_pointer(doc, "/a/0")
        self.assertEqual(doc, before)


class OperationTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
                         {"a": 1, "b": 2})

    def test_add_overwrites_existing_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 5}]),
                         {"a": 5})

    def test_add_array_insert_at_index(self):
        self.assertEqual(apply_patch({"a": [1, 3]}, [{"op": "add", "path": "/a/1", "value": 2}]),
                         {"a": [1, 2, 3]})

    def test_add_array_append_with_dash(self):
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "add", "path": "/a/-", "value": 2}]),
                         {"a": [1, 2]})

    def test_add_array_at_length_allowed(self):
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "add", "path": "/a/1", "value": 2}]),
                         {"a": [1, 2]})

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]),
                         {"b": 2})

    def test_remove_array_element(self):
        self.assertEqual(apply_patch({"a": [1, 2, 3]}, [{"op": "remove", "path": "/a/1"}]),
                         {"a": [1, 3]})

    def test_remove_missing_key_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/zz"}])

    def test_remove_root_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_replace_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]),
                         {"a": "x"})

    def test_replace_array_element(self):
        self.assertEqual(apply_patch({"a": [1, 2]}, [{"op": "replace", "path": "/a/0", "value": 0}]),
                         {"a": [0, 2]})

    def test_replace_missing_member_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 4}]), 4)

    def test_move_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}]), {"b": 1})

    def test_move_array_element(self):
        self.assertEqual(
            apply_patch({"a": [1, 2, 3]}, [{"op": "move", "from": "/a/0", "path": "/a/2"}]),
            {"a": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self):
        doc = {"a": [1, 2]}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a/0", "path": "/a/0"}]), doc)

    def test_move_missing_source_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/x", "path": "/b"}])

    def test_copy_object_member(self):
        self.assertEqual(
            apply_patch({"a": {"n": 1}}, [{"op": "copy", "from": "/a", "path": "/b"}]),
            {"a": {"n": 1}, "b": {"n": 1}})

    def test_copy_is_deep(self):
        result = apply_patch({"a": {"n": [1]}}, [
            {"op": "copy", "from": "/a", "path": "/b"},
            {"op": "add", "path": "/b/n/-", "value": 2},
        ])
        self.assertEqual(result, {"a": {"n": [1]}, "b": {"n": [1, 2]}})

    def test_copy_missing_source_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/x", "path": "/b"}])

    def test_test_op_success_allows_following_ops(self):
        result = apply_patch({"a": 1}, [
            {"op": "test", "path": "/a", "value": 1},
            {"op": "replace", "path": "/a", "value": 2},
        ])
        self.assertEqual(result, {"a": 2})

    def test_test_op_compares_structures(self):
        apply_patch({"a": {"x": [1, {"y": None}]}}, [
            {"op": "test", "path": "/a", "value": {"x": [1, {"y": None}]}}])

    def test_test_op_bool_is_not_number(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_op_int_is_not_bool(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_test_op_missing_path_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/b", "value": 1}])


class AtomicityTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "list": [1, 2]}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 99},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "test", "path": "/a", "value": 1},  # fails: a is 1 in input, 99 by now
        ]
        # The test op compares against the value at its point in the sequence (99),
        # so it fails and every earlier change must be discarded.
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_failure_mid_patch_returns_no_partial_result(self):
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "remove", "path": "/missing"},
            ])
        self.assertEqual(doc, {"a": 1})

    def test_input_document_not_mutated_on_success(self):
        doc = {"a": [1, {"b": 2}]}
        before = copy.deepcopy(doc)
        result = apply_patch(doc, [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "replace", "path": "/a/1/b", "value": 5},
        ])
        self.assertEqual(doc, before)
        self.assertEqual(result, {"a": [1, {"b": 5}, 3]})

    def test_patch_value_not_aliased_into_result(self):
        value = {"k": [1]}
        patch = [{"op": "add", "path": "/x", "value": value}]
        result = apply_patch({}, patch)
        result["x"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class PointerEdgeAndSafetyTests(unittest.TestCase):
    def test_array_index_out_of_range_add_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "add", "path": "/a/5", "value": 2}])

    def test_negative_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "add", "path": "/a/-1", "value": 2}])

    def test_non_numeric_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "replace", "path": "/a/x", "value": 2}])

    def test_leading_zero_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1, 2]}, [{"op": "replace", "path": "/a/00", "value": 2}])

    def test_dash_is_not_valid_for_replace(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "replace", "path": "/a/-", "value": 2}])

    def test_dash_is_not_valid_for_remove(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "remove", "path": "/a/-"}])

    def test_missing_parent_add_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/x/y", "value": 1}])

    def test_missing_parent_copy_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/x/y"}])

    def test_descend_into_scalar_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_move_prefix_into_own_descendant_rejected(self):
        doc = {"a": {"b": {"c": 1}}}
        before = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/x"}])
        self.assertEqual(doc, before)

    def test_move_into_sibling_with_shared_string_prefix_allowed(self):
        # "/ab" is not a descendant of "/a" (token-wise comparison, not string-wise).
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_copy_into_own_descendant_is_allowed(self):
        result = apply_patch({"a": {"b": 1}}, [{"op": "copy", "from": "/a", "path": "/a/c"}])
        self.assertEqual(result, {"a": {"b": 1, "c": {"b": 1}}})

    def test_unknown_op_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])

    def test_missing_value_for_add_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_patch_must_be_list(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})

    def test_operation_must_be_object(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_invalid_escape_in_op_path_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/a~2"}])

    def test_escaped_keys_in_patch_paths(self):
        result = apply_patch({"a/b": 1, "m~n": 2}, [
            {"op": "replace", "path": "/a~1b", "value": 10},
            {"op": "remove", "path": "/m~0n"},
        ])
        self.assertEqual(result, {"a/b": 10})


if __name__ == "__main__":
    unittest.main()
