import copy
import unittest

from repo_ready.json_patch_engine_d25o6a_101 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    json_equal,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class PointerTests(unittest.TestCase):
    def test_unescape_tilde1_is_slash(self):
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_unescape_tilde0_is_tilde(self):
        self.assertEqual(unescape_token("m~0n"), "m~n")

    def test_unescape_order_tilde01_is_tilde_then_one(self):
        # "~01" must decode to "~1" (not "/"): ~0 -> ~ then literal "1".
        self.assertEqual(unescape_token("~01"), "~1")

    def test_invalid_escape_rejected(self):
        with self.assertRaises(JsonPointerError):
            unescape_token("a~2b")

    def test_trailing_tilde_rejected(self):
        with self.assertRaises(JsonPointerError):
            unescape_token("a~")

    def test_pointer_must_start_with_slash(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(resolve_pointer({"a": 1}, ""), {"a": 1})

    def test_resolve_dict_and_list_traversal(self):
        doc = {"a/b": [10, {"c~d": 20}]}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/c~0d"), 20)
        self.assertEqual(resolve_pointer(doc, "/a~1b/0"), 10)

    def test_resolve_does_not_mutate_input(self):
        doc = {"a": [1, 2]}
        snapshot = copy.deepcopy(doc)
        resolve_pointer(doc, "/a/0")
        self.assertEqual(doc, snapshot)

    def test_resolve_missing_key_raises(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/b")

    def test_resolve_index_out_of_range_raises(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": [1]}, "/a/1")

    def test_resolve_traverse_scalar_raises(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/a/b")


class AddTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_list_insert_at_index(self):
        self.assertEqual(apply_patch({"a": [1, 3]}, [{"op": "add", "path": "/a/1", "value": 2}]), {"a": [1, 2, 3]})

    def test_add_list_dash_appends(self):
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "add", "path": "/a/-", "value": 2}]), {"a": [1, 2]})

    def test_add_list_index_equal_length_allowed(self):
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "add", "path": "/a/1", "value": 2}]), {"a": [1, 2]})

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_overwrites_existing_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 5}]), {"a": 5})


class RemoveTests(unittest.TestCase):
    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element_shifts(self):
        self.assertEqual(apply_patch({"a": [1, 2, 3]}, [{"op": "remove", "path": "/a/0"}]), {"a": [2, 3]})

    def test_remove_missing_key_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_root_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"})

    def test_replace_list_element(self):
        self.assertEqual(apply_patch({"a": [1, 2]}, [{"op": "replace", "path": "/a/1", "value": 7}]), {"a": [1, 7]})

    def test_replace_missing_member_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)


class MoveCopyTests(unittest.TestCase):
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

    def test_move_to_same_location_is_noop(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_into_own_descendant_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_prefix_string_sibling_is_not_descendant(self):
        # "/ab" is not beneath "/a"; this must succeed.
        self.assertEqual(
            apply_patch({"a": 1, "x": {}}, [{"op": "move", "from": "/a", "path": "/x/ab"}]),
            {"x": {"ab": 1}},
        )

    def test_move_missing_source_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/zz", "path": "/b"}])

    def test_copy_object_member_is_deep(self):
        out = apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(out, {"a": {"x": [1]}, "b": {"x": [1]}})
        out["b"]["x"].append(2)
        self.assertEqual(out["a"], {"x": [1]})

    def test_copy_missing_source_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": "/nope", "path": "/b"}])


class TestOpTests(unittest.TestCase):
    def test_test_passes_on_equal_value(self):
        self.assertEqual(apply_patch({"a": [1, {"b": "c"}]}, [{"op": "test", "path": "/a", "value": [1, {"b": "c"}]}]),
                         {"a": [1, {"b": "c"}]})

    def test_test_fails_on_different_value(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_bool_is_not_number(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_test_int_equals_float(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})

    def test_json_equal_null_and_missing_distinct(self):
        self.assertTrue(json_equal(None, None))
        self.assertFalse(json_equal(None, 0))
        self.assertFalse(json_equal([], {}))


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

    def test_failed_later_op_returns_no_partial_result(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [
                {"op": "replace", "path": "/a", "value": 2},
                {"op": "remove", "path": "/missing"},
            ])

    def test_input_document_not_mutated_on_success(self):
        doc = {"a": [1, 2], "b": {"c": 3}}
        snapshot = copy.deepcopy(doc)
        out = apply_patch(doc, [
            {"op": "add", "path": "/a/-", "value": 9},
            {"op": "move", "from": "/b", "path": "/d"},
        ])
        self.assertEqual(doc, snapshot)
        self.assertEqual(out, {"a": [1, 2, 9], "d": {"c": 3}})

    def test_patch_value_not_aliased_into_output(self):
        value = {"x": [1]}
        out = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        out["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class EdgeErrorTests(unittest.TestCase):
    def assert_patch_error(self, doc, op):
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [op])

    def test_negative_index_rejected(self):
        self.assert_patch_error({"a": [1]}, {"op": "add", "path": "/a/-1", "value": 0})

    def test_leading_zero_index_rejected(self):
        self.assert_patch_error({"a": [1, 2]}, {"op": "remove", "path": "/a/01"})

    def test_non_numeric_index_rejected(self):
        self.assert_patch_error({"a": [1]}, {"op": "replace", "path": "/a/x", "value": 0})

    def test_index_past_end_add_rejected(self):
        self.assert_patch_error({"a": [1]}, {"op": "add", "path": "/a/2", "value": 0})

    def test_index_past_end_remove_rejected(self):
        self.assert_patch_error({"a": [1]}, {"op": "remove", "path": "/a/1"})

    def test_dash_not_valid_for_remove(self):
        self.assert_patch_error({"a": [1]}, {"op": "remove", "path": "/a/-"})

    def test_dash_not_valid_for_replace(self):
        self.assert_patch_error({"a": [1]}, {"op": "replace", "path": "/a/-", "value": 0})

    def test_dash_not_valid_as_intermediate(self):
        self.assert_patch_error({"a": [[1]]}, {"op": "add", "path": "/a/-/0", "value": 0})

    def test_missing_parent_add_rejected(self):
        self.assert_patch_error({}, {"op": "add", "path": "/a/b", "value": 1})

    def test_missing_parent_for_copy_rejected(self):
        self.assert_patch_error({}, {"op": "copy", "from": "/a", "path": "/b/c"})

    def test_add_into_scalar_rejected(self):
        self.assert_patch_error({"a": 1}, {"op": "add", "path": "/a/b", "value": 1})

    def test_invalid_escape_in_path_rejected(self):
        self.assert_patch_error({"a": 1}, {"op": "add", "path": "/a~2", "value": 1})

    def test_unknown_op_rejected(self):
        self.assert_patch_error({}, {"op": "frobnicate", "path": "/a"})

    def test_missing_value_rejected(self):
        self.assert_patch_error({}, {"op": "add", "path": "/a"})

    def test_missing_from_rejected(self):
        self.assert_patch_error({"a": 1}, {"op": "move", "path": "/b"})

    def test_non_string_path_rejected(self):
        self.assert_patch_error({}, {"op": "add", "path": 5, "value": 1})

    def test_operation_not_object_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_patch_not_list_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})

    def test_escaped_key_add_and_remove(self):
        out = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}])
        self.assertEqual(out, {"a/b~c": 1})
        self.assertEqual(apply_patch(out, [{"op": "remove", "path": "/a~1b~0c"}]), {})


if __name__ == "__main__":
    unittest.main()
