import copy
import unittest

from repo_ready.json_patch_engine_d25o6b_061 import (
    JsonPatchError,
    JsonPointerError,
    PatchFormatError,
    PatchOperationError,
    PatchTestFailedError,
    apply_patch,
    escape_token,
    json_equal,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class PointerEscapingTests(unittest.TestCase):
    def test_unescape_tilde_one_becomes_slash(self):
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_unescape_tilde_zero_becomes_tilde(self):
        self.assertEqual(unescape_token("m~0n"), "m~n")

    def test_unescape_order_is_tilde_one_before_tilde_zero(self):
        # "~01" must decode to "~1", not "/".
        self.assertEqual(unescape_token("~01"), "~1")

    def test_invalid_escape_sequence_rejected(self):
        for bad in ("~2", "a~", "~"):
            with self.subTest(token=bad):
                with self.assertRaises(JsonPointerError):
                    unescape_token(bad)

    def test_escape_roundtrip(self):
        for token in ("plain", "a/b", "m~n", "~1/~0"):
            with self.subTest(token=token):
                self.assertEqual(unescape_token(escape_token(token)), token)

    def test_pointer_must_start_with_slash(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_empty_pointer_is_whole_document(self):
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(resolve_pointer({"x": 1}, ""), {"x": 1})

    def test_pointer_must_be_string(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer(None)


class TraversalTests(unittest.TestCase):
    def test_traverse_dict_and_list(self):
        doc = {"a": [{"b": 7}, {"b": 8}]}
        self.assertEqual(resolve_pointer(doc, "/a/1/b"), 8)

    def test_traverse_escaped_keys(self):
        doc = {"a/b": {"m~n": 3}}
        self.assertEqual(resolve_pointer(doc, "/a~1b/m~0n"), 3)

    def test_missing_key_raises(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/b")

    def test_traversal_into_scalar_raises(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/a/b")

    def test_apply_does_not_mutate_input_document(self):
        doc = {"a": [1, {"b": 2}], "c": {"d": 3}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/1/x", "value": 9},
            {"op": "remove", "path": "/c"},
            {"op": "replace", "path": "/a/0", "value": 5},
        ]
        result = apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)
        self.assertEqual(result, {"a": [5, {"b": 2, "x": 9}]})

    def test_apply_does_not_mutate_patch_values(self):
        doc = {}
        value = {"nested": [1]}
        patch = [{"op": "add", "path": "/k", "value": value}]
        result = apply_patch(doc, patch)
        result["k"]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})
        self.assertEqual(patch[0]["value"], {"nested": [1]})


class AddTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": 1}]), {"a": 1})

    def test_add_array_insert_at_index(self):
        result = apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}])
        self.assertEqual(result, [1, 2, 3])

    def test_add_array_dash_appends(self):
        result = apply_patch([1], [{"op": "add", "path": "/-", "value": 2}])
        self.assertEqual(result, [1, 2])

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [2]}]), [2])

    def test_add_escaped_key(self):
        result = apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1}])
        self.assertEqual(result, {"a/b": 1})


class RemoveTests(unittest.TestCase):
    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element_shifts(self):
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/0"}]), [2, 3])

    def test_remove_missing_key_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])

    def test_remove_root_fails(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 2}]), {"a": 2})

    def test_replace_array_element(self):
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 9}]), [1, 9])

    def test_replace_missing_target_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")


class MoveTests(unittest.TestCase):
    def test_move_object_member(self):
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"b": 1})

    def test_move_array_element(self):
        result = apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/2"}])
        self.assertEqual(result, [2, 3, 1])

    def test_move_to_same_path_is_noop(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_missing_source_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])

    def test_move_prefix_into_own_descendant_rejected(self):
        doc = {"a": {"b": {}}}
        with self.assertRaises(PatchOperationError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_prefix_into_descendant_rejected_even_for_arrays(self):
        doc = {"a": [[]]}
        with self.assertRaises(PatchOperationError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/0/x"}])

    def test_move_sibling_with_shared_prefix_allowed(self):
        # "/ab" is not a descendant of "/a".
        doc = {"a": 1}
        result = apply_patch(doc, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})


class CopyTests(unittest.TestCase):
    def test_copy_object_member(self):
        result = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": [1], "b": [1]})

    def test_copy_is_deep(self):
        result = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        result["b"].append(2)
        self.assertEqual(result["a"], [1])

    def test_copy_missing_source_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])


class TestOpTests(unittest.TestCase):
    def test_test_equal_value_passes(self):
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "x"}]}]), doc)

    def test_test_unequal_value_fails(self):
        with self.assertRaises(PatchTestFailedError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_bool_is_not_equal_to_int(self):
        with self.assertRaises(PatchTestFailedError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_test_missing_path_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])

    def test_json_equal_distinguishes_bool_and_number(self):
        self.assertFalse(json_equal(0, False))
        self.assertFalse(json_equal([1], [True]))
        self.assertTrue(json_equal({"a": [1.0]}, {"a": [1]}))


class AtomicRollbackTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/new", "value": True},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 999},
            {"op": "replace", "path": "/a", "value": 0},
        ]
        with self.assertRaises(PatchTestFailedError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failure_in_later_op_leaves_input_intact(self):
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "remove", "path": "/missing"},
            ])
        self.assertEqual(doc, {"a": {"b": 1}})

    def test_successful_patch_applies_all_ops_in_order(self):
        result = apply_patch({"a": 1}, [
            {"op": "copy", "from": "/a", "path": "/b"},
            {"op": "move", "from": "/a", "path": "/c"},
            {"op": "test", "path": "/b", "value": 1},
        ])
        self.assertEqual(result, {"b": 1, "c": 1})


class ArrayIndexValidationTests(unittest.TestCase):
    def test_add_index_beyond_length_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch([1], [{"op": "add", "path": "/5", "value": 2}])

    def test_negative_or_nonnumeric_index_rejected(self):
        for bad in ("-1", "a", "01", "1.0", " 1"):
            with self.subTest(index=bad):
                with self.assertRaises(JsonPointerError):
                    apply_patch([1], [{"op": "add", "path": f"/{bad}", "value": 2}])

    def test_remove_out_of_range_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_replace_out_of_range_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch([1], [{"op": "replace", "path": "/3", "value": 0}])

    def test_dash_not_valid_for_read_or_remove(self):
        with self.assertRaises(JsonPointerError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1]}, [{"op": "test", "path": "/a/-", "value": 1}])


class MissingParentTests(unittest.TestCase):
    def test_add_missing_parent_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_copy_missing_parent_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"x": 1}, [{"op": "copy", "from": "/x", "path": "/a/b"}])

    def test_move_missing_destination_parent_rejected_and_source_kept(self):
        doc = {"a": 1}
        with self.assertRaises(JsonPointerError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/nope/b"}])
        self.assertEqual(doc, {"a": 1})


class PatchFormatTests(unittest.TestCase):
    def test_patch_must_be_list(self):
        with self.assertRaises(PatchFormatError):
            apply_patch({}, {"op": "add"})

    def test_unknown_op_rejected(self):
        with self.assertRaises(PatchFormatError):
            apply_patch({}, [{"op": "upsert", "path": "/a", "value": 1}])

    def test_add_requires_value(self):
        with self.assertRaises(PatchFormatError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_move_requires_from(self):
        with self.assertRaises(PatchFormatError):
            apply_patch({}, [{"op": "move", "path": "/a"}])

    def test_all_errors_are_json_patch_errors(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": "/x"}])


if __name__ == "__main__":
    unittest.main()
