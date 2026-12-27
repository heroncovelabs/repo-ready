import copy
import unittest

from repo_ready.json_patch_engine_d27o9a_088 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    json_equal,
    parse_pointer,
    resolve_pointer,
)


class PointerTests(unittest.TestCase):
    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), [])

    def test_tilde1_unescapes_to_slash(self):
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])

    def test_tilde0_unescapes_to_tilde(self):
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])

    def test_tilde_order_is_rfc_order(self):
        # "~01" must decode to "~1" (not "/"), since ~0 is decoded after ~1.
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_escape_rejected(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("/a~2b")

    def test_trailing_tilde_rejected(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("/a~")

    def test_pointer_without_leading_slash_rejected(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_resolve_dict_and_list(self):
        doc = {"a/b": [10, {"c~d": "x"}]}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/c~0d"), "x")
        self.assertEqual(resolve_pointer(doc, "/a~1b/0"), 10)

    def test_resolve_missing_key_errors(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/b")

    def test_resolve_index_out_of_range_errors(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer([1, 2], "/2")

    def test_resolve_traverse_scalar_errors(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/a/b")


class JsonEqualTests(unittest.TestCase):
    def test_bool_not_equal_to_int(self):
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(0, False))

    def test_nested_equality(self):
        self.assertTrue(json_equal({"a": [1, {"b": None}]}, {"a": [1, {"b": None}]}))
        self.assertFalse(json_equal({"a": [1]}, {"a": [1, 2]}))


class AddTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_replaces_existing_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_list_insert_at_index(self):
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])

    def test_add_list_end_marker_appends(self):
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])

    def test_add_list_index_at_length_allowed(self):
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_nested_into_existing_parent(self):
        self.assertEqual(apply_patch({"a": {}}, [{"op": "add", "path": "/a/b", "value": 1}]), {"a": {"b": 1}})


class RemoveTests(unittest.TestCase):
    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element(self):
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_key_errors(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_root_errors(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_list_element(self):
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 0}]), [0, 2])

    def test_replace_missing_key_errors(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 5}])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")


class MoveTests(unittest.TestCase):
    def test_move_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}]), {"b": 1}
        )

    def test_move_list_element(self):
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/-"}]), [2, 3, 1]
        )

    def test_move_to_same_location_is_noop(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_prefix_into_own_descendant_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_prefix_into_descendant_with_escaped_slash_is_not_descendant(self):
        # "/a~1b" is key "a/b", which is a sibling of "/a", not a descendant.
        doc = {"a": 1}
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a~1b"}]), {"a/b": 1}
        )

    def test_move_missing_source_errors(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "from": "/x", "path": "/y"}])


class CopyTests(unittest.TestCase):
    def test_copy_object_member(self):
        self.assertEqual(
            apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}]), {"a": [1], "b": [1]}
        )

    def test_copy_is_deep(self):
        out = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}, {"op": "add", "path": "/b/-", "value": 2}])
        self.assertEqual(out, {"a": [1], "b": [1, 2]})

    def test_copy_missing_source_errors(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": "/x", "path": "/y"}])


class TestOpTests(unittest.TestCase):
    def test_test_passes(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1}]), {"a": 1})

    def test_test_fails_on_different_value(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_bool_vs_int_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_test_missing_path_errors(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/b", "value": 1}])


class AtomicityTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "list": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/a"},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_failure_in_middle_returns_no_partial_result(self):
        doc = {"a": [1]}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "add", "path": "/a/-", "value": 2},
                {"op": "replace", "path": "/missing", "value": 3},
            ])
        self.assertEqual(doc, {"a": [1]})

    def test_input_not_mutated_on_success(self):
        doc = {"a": {"b": [1, 2]}}
        original = copy.deepcopy(doc)
        out = apply_patch(doc, [
            {"op": "add", "path": "/a/b/-", "value": 3},
            {"op": "move", "from": "/a/b/0", "path": "/c"},
        ])
        self.assertEqual(doc, original)
        self.assertEqual(out, {"a": {"b": [2, 3]}, "c": 1})

    def test_added_values_are_copied_not_aliased(self):
        value = {"x": [1]}
        out = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        out["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class ArrayIndexErrorTests(unittest.TestCase):
    def test_index_beyond_length_add_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 0}])

    def test_negative_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/-1", "value": 0}])

    def test_leading_zero_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_non_numeric_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/x"}])

    def test_end_marker_not_valid_for_remove(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_end_marker_not_valid_for_replace(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 0}])

    def test_index_out_of_range_remove(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])


class MissingParentTests(unittest.TestCase):
    def test_add_missing_parent_errors(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_remove_missing_parent_errors(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": "/a/b"}])

    def test_replace_missing_parent_errors(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a/b", "value": 1}])

    def test_add_into_scalar_parent_errors(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])


class PatchStructureErrorTests(unittest.TestCase):
    def test_patch_must_be_list(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})

    def test_unknown_op_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "frob", "path": ""}])

    def test_missing_value_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "copy", "path": "/b"}])

    def test_invalid_pointer_in_op_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "a"}])


if __name__ == "__main__":
    unittest.main()
