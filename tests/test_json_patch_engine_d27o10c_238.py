import copy
import unittest

from repo_ready.json_patch_engine_d27o10c_238 import (
    JsonPatchError,
    apply_patch,
    escape_token,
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

    def test_unescape_order_tilde_one_before_tilde_zero(self):
        # "~01" must decode to "~1" (not "/"), per RFC 6901 section 4.
        self.assertEqual(unescape_token("~01"), "~1")

    def test_escape_round_trip(self):
        original = "a/b~c~1/"
        self.assertEqual(unescape_token(escape_token(original)), original)

    def test_invalid_tilde_escape_rejected(self):
        with self.assertRaises(JsonPatchError):
            unescape_token("a~2b")

    def test_trailing_tilde_rejected(self):
        with self.assertRaises(JsonPatchError):
            parse_pointer("/a~")

    def test_pointer_without_leading_slash_rejected(self):
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_non_string_pointer_rejected(self):
        with self.assertRaises(JsonPatchError):
            parse_pointer(None)

    def test_traversal_over_dict_and_list(self):
        doc = {"a": [{"x/y": 7}]}
        out = apply_patch(doc, [{"op": "test", "path": "/a/0/x~1y", "value": 7}])
        self.assertEqual(out, doc)

    def test_input_document_not_mutated(self):
        doc = {"a": [1, 2], "b": {"c": 3}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": {"new": [1]}},
            {"op": "remove", "path": "/b/c"},
        ]
        patch_snapshot = copy.deepcopy(patch)
        out = apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)
        self.assertEqual(patch, patch_snapshot)
        self.assertEqual(out, {"a": [1, 2, {"new": [1]}], "b": {}})

    def test_inserted_value_is_copied_not_aliased(self):
        value = {"k": [1]}
        out = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        out["v"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class OperationTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
            {"a": 1, "b": 2},
        )

    def test_add_array_insert_at_index(self):
        self.assertEqual(
            apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]),
            [1, 2, 3],
        )

    def test_add_array_append_with_dash(self):
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2]
        )

    def test_add_array_at_length_index(self):
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2]
        )

    def test_add_root_replaces_document(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9]
        )

    def test_remove_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]),
            {"b": 2},
        )

    def test_remove_array_element(self):
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3]
        )

    def test_replace_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]),
            {"a": "x"},
        )

    def test_replace_array_element(self):
        self.assertEqual(
            apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 5}]),
            [5, 2],
        )

    def test_replace_root(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3
        )

    def test_move_object_member(self):
        self.assertEqual(
            apply_patch(
                {"a": {"x": 1}, "b": {}},
                [{"op": "move", "from": "/a/x", "path": "/b/y"}],
            ),
            {"a": {}, "b": {"y": 1}},
        )

    def test_move_to_same_location_is_noop(self):
        doc = {"a": [1, 2]}
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a/0", "path": "/a/0"}]), doc
        )

    def test_copy_object_member(self):
        self.assertEqual(
            apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}]),
            {"a": {"x": [1]}, "b": {"x": [1]}},
        )

    def test_copy_is_deep(self):
        out = apply_patch(
            {"a": [1]},
            [
                {"op": "copy", "from": "/a", "path": "/b"},
                {"op": "add", "path": "/b/-", "value": 2},
            ],
        )
        self.assertEqual(out, {"a": [1], "b": [1, 2]})

    def test_test_success_returns_document(self):
        doc = {"a": [1, "x", None]}
        self.assertEqual(
            apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, "x", None]}]),
            doc,
        )

    def test_test_failure_raises(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_distinguishes_bool_from_number(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_test_distinguishes_string_from_number(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": "1"}])

    def test_test_numeric_int_float_equal(self):
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}])


class AtomicRollbackTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 999},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failed_later_op_leaves_input_unchanged(self):
        doc = {"a": [1]}
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [
                    {"op": "replace", "path": "/a/0", "value": 2},
                    {"op": "remove", "path": "/missing"},
                ],
            )
        self.assertEqual(doc, {"a": [1]})

    def test_failed_move_does_not_remove_source(self):
        doc = {"a": {"x": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a/x", "path": "/nope/y"}])
        self.assertEqual(doc, {"a": {"x": 1}})


class ValidationTests(unittest.TestCase):
    def test_leading_zero_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_negative_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "remove", "path": "/-1"}])

    def test_non_numeric_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "test", "path": "/x", "value": 1}])

    def test_index_past_end_rejected_for_add(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/3", "value": 2}])

    def test_index_at_length_rejected_for_remove(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_index_at_length_rejected_for_replace(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 2}])

    def test_dash_rejected_for_remove_and_replace(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 2}])

    def test_missing_parent_rejected_for_add(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_missing_parent_rejected_for_copy_target(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/x/y"}])

    def test_missing_member_rejected_for_remove_and_replace(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_descend_into_scalar_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 2}])

    def test_remove_root_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_move_prefix_into_own_descendant_rejected(self):
        doc = {"a": {"b": {}}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_move_prefix_into_sibling_with_shared_string_prefix_allowed(self):
        # "/ab" is not a descendant of "/a"; only true path-segment prefixes count.
        out = apply_patch(
            {"a": {"x": 1}, "ab": {}},
            [{"op": "move", "from": "/a", "path": "/ab/a"}],
        )
        self.assertEqual(out, {"ab": {"a": {"x": 1}}})

    def test_unsupported_op_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "inc", "path": "/a"}])

    def test_missing_value_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "path": "/a"}])

    def test_patch_must_be_list(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})

    def test_operation_must_be_object(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])


if __name__ == "__main__":
    unittest.main()
