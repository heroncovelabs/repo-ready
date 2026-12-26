import copy
import unittest

from repo_ready.json_patch_engine_d26o7a_037 import (
    JsonPatchError,
    JsonPointerError,
    PatchTestError,
    apply_patch,
    escape_token,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class PointerTests(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self):
        self.assertEqual(parse_pointer(""), ())

    def test_root_slash_is_empty_key(self):
        self.assertEqual(parse_pointer("/"), ("",))

    def test_pointer_must_start_with_slash(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_tilde_one_unescapes_to_slash(self):
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_tilde_zero_unescapes_to_tilde(self):
        self.assertEqual(unescape_token("m~0n"), "m~n")

    def test_unescape_order_tilde_one_zero(self):
        # "~01" must decode to "~1", not "/".
        self.assertEqual(unescape_token("~01"), "~1")

    def test_invalid_tilde_escape_rejected(self):
        with self.assertRaises(JsonPointerError):
            unescape_token("~2")

    def test_trailing_tilde_rejected(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("/a~")

    def test_escape_token_roundtrip(self):
        raw = "a/b~c"
        self.assertEqual(unescape_token(escape_token(raw)), raw)
        self.assertEqual(escape_token(raw), "a~1b~0c")

    def test_resolve_dict_and_list_traversal(self):
        doc = {"a/b": [10, {"c~d": "x"}]}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/c~0d"), "x")
        self.assertEqual(resolve_pointer(doc, "/a~1b/0"), 10)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_rejects_dash_index(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": [1]}, "/a/-")

    def test_resolve_rejects_missing_key(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/b")

    def test_resolve_rejects_descending_into_scalar(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/a/b")


class ApplyOperationTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_replaces_existing_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_list_insert_at_index(self):
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])

    def test_add_list_dash_appends(self):
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element(self):
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_key_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_root_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_replace_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_requires_existing_key(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 5}])

    def test_replace_list_element(self):
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 7}]), [7, 2])

    def test_move_object_member(self):
        self.assertEqual(
            apply_patch({"a": {"x": 1}, "b": 2}, [{"op": "move", "from": "/a/x", "path": "/c"}]),
            {"a": {}, "b": 2, "c": 1},
        )

    def test_move_within_list(self):
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/2"}]), [2, 3, 1])

    def test_move_to_same_path_is_noop(self):
        self.assertEqual(apply_patch([1, 2], [{"op": "move", "from": "/1", "path": "/1"}]), [1, 2])

    def test_move_prefix_into_descendant_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_to_sibling_with_shared_string_prefix_allowed(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}]),
            {"ab": 1},
        )

    def test_copy_object_member(self):
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}]), {"a": [1], "b": [1]})

    def test_copy_is_deep(self):
        result = apply_patch({"a": [1]}, [
            {"op": "copy", "from": "/a", "path": "/b"},
            {"op": "add", "path": "/b/-", "value": 2},
        ])
        self.assertEqual(result, {"a": [1], "b": [1, 2]})

    def test_copy_missing_source_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/x", "path": "/b"}])

    def test_test_passes_on_equal_value(self):
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "x"}]}]), doc)

    def test_test_fails_on_different_value(self):
        with self.assertRaises(PatchTestError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_distinguishes_bool_from_int(self):
        with self.assertRaises(PatchTestError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchTestError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_test_distinguishes_null_from_false_and_empty_string(self):
        with self.assertRaises(PatchTestError):
            apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": False}])
        with self.assertRaises(PatchTestError):
            apply_patch({"a": ""}, [{"op": "test", "path": "/a", "value": None}])

    def test_test_distinguishes_different_strings_of_same_type(self):
        with self.assertRaises(PatchTestError):
            apply_patch({"a": "x"}, [{"op": "test", "path": "/a", "value": "y"}])

    def test_test_int_and_float_equal(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})


class AtomicityAndValidationTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "list": [1, 2]}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 99},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "test", "path": "/a", "value": 1},  # fails: a is 1 at start, but now 99
        ]
        with self.assertRaises(PatchTestError):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_failure_after_success_leaves_input_unchanged(self):
        doc = {"a": {"b": [1]}}
        before = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "add", "path": "/a/b/-", "value": 2},
                {"op": "remove", "path": "/missing"},
            ])
        self.assertEqual(doc, before)

    def test_input_not_mutated_on_success(self):
        doc = {"a": [1]}
        patch = [{"op": "add", "path": "/a/-", "value": {"x": 1}}]
        before = copy.deepcopy(doc)
        result = apply_patch(doc, patch)
        self.assertEqual(doc, before)
        self.assertEqual(patch, [{"op": "add", "path": "/a/-", "value": {"x": 1}}])
        self.assertEqual(result, {"a": [1, {"x": 1}]})

    def test_patch_value_is_copied_not_aliased(self):
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})

    def test_invalid_array_index_leading_zero(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_invalid_array_index_negative_or_non_numeric(self):
        for bad in ["-1", "+1", "a", "1.0", ""]:
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                apply_patch([1, 2], [{"op": "replace", "path": "/" + bad, "value": 0}])

    def test_array_index_out_of_range_for_add(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/3", "value": 0}])

    def test_array_index_at_length_for_add_allowed(self):
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 0}]), [1, 0])

    def test_array_index_out_of_range_for_remove(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_dash_rejected_for_remove_and_replace(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 0}])

    def test_missing_parent_for_add_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_missing_parent_for_move_and_copy_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/x/y"}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/x/y"}])

    def test_unknown_op_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "increment", "path": "/a"}])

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

    def test_invalid_pointer_in_op_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "a", "value": 2}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a~": 1}, [{"op": "test", "path": "/a~", "value": 1}])

    def test_add_into_scalar_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])


if __name__ == "__main__":
    unittest.main()
