import copy
import unittest

from repo_ready.json_patch_engine_d27o10c_175 import (
    JsonPatchError,
    JsonPointerError,
    PatchTestFailed,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTests(unittest.TestCase):
    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), [])

    def test_unescape_tilde_one_to_slash(self):
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])

    def test_unescape_tilde_zero_to_tilde(self):
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])

    def test_unescape_order_tilde_zero_then_one(self):
        # "~01" must decode to "~1", not "/".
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

    def test_non_string_pointer_rejected(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer(3)  # type: ignore[arg-type]

    def test_resolve_traverses_dicts_and_lists(self):
        doc = {"a": [{"b/c": 7}]}
        self.assertEqual(resolve_pointer(doc, "/a/0/b~1c"), 7)

    def test_resolve_missing_key_raises(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/b")

    def test_resolve_scalar_traversal_raises(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/a/b")

    def test_resolve_list_index_out_of_range_raises(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": [1]}, "/a/1")


class AddTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_replaces_existing_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_inserts_into_array(self):
        self.assertEqual(apply_patch({"a": [1, 3]}, [{"op": "add", "path": "/a/1", "value": 2}]), {"a": [1, 2, 3]})

    def test_add_dash_appends(self):
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "add", "path": "/a/-", "value": 2}]), {"a": [1, 2]})

    def test_add_at_array_length_allowed(self):
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_missing_parent_raises(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_array_index_past_end_raises(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1]}, [{"op": "add", "path": "/a/2", "value": 1}])


class RemoveTests(unittest.TestCase):
    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self):
        self.assertEqual(apply_patch({"a": [1, 2, 3]}, [{"op": "remove", "path": "/a/1"}]), {"a": [1, 3]})

    def test_remove_missing_key_raises(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_array_index_out_of_range_raises(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1]}, [{"op": "remove", "path": "/a/1"}])

    def test_remove_root_raises(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_array_element(self):
        self.assertEqual(apply_patch({"a": [1, 2]}, [{"op": "replace", "path": "/a/0", "value": 0}]), {"a": [0, 2]})

    def test_replace_missing_key_raises(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 5}])

    def test_replace_array_dash_raises(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1]}, [{"op": "replace", "path": "/a/-", "value": 5}])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")


class MoveTests(unittest.TestCase):
    def test_move_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}]),
            {"b": 1},
        )

    def test_move_between_arrays(self):
        doc = {"x": [1, 2], "y": []}
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/x/0", "path": "/y/0"}]),
            {"x": [2], "y": [1]},
        )

    def test_move_into_own_descendant_raises(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_onto_itself_is_noop(self):
        # RFC 6902 only forbids a proper prefix; from == path is allowed.
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_prefix_string_sibling_is_allowed(self):
        # "/ab" is not a descendant of "/a".
        self.assertEqual(
            apply_patch({"a": 1, "x": {}}, [{"op": "move", "from": "/a", "path": "/x/a"}]),
            {"x": {"a": 1}},
        )

    def test_move_from_missing_raises(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])

    def test_move_from_root_raises(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "", "path": "/b"}])


class CopyTests(unittest.TestCase):
    def test_copy_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/b"}]),
            {"a": 1, "b": 1},
        )

    def test_copy_is_deep(self):
        result = apply_patch({"a": {"n": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        result["b"]["n"].append(2)
        self.assertEqual(result["a"], {"n": [1]})

    def test_copy_missing_source_raises(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])


class TestOpTests(unittest.TestCase):
    def test_test_equal_passes(self):
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "x"}]}]), doc)

    def test_test_unequal_raises(self):
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_bool_is_not_number(self):
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_test_zero_is_not_false(self):
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_test_int_equals_float(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})

    def test_test_missing_path_raises(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])


class AtomicityAndInputTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 999},
        ]
        with self.assertRaises(PatchTestFailed):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failed_later_op_leaves_input_unchanged(self):
        doc = {"a": [1]}
        patch = [
            {"op": "replace", "path": "/a/0", "value": 5},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(JsonPointerError):
            apply_patch(doc, patch)
        self.assertEqual(doc, {"a": [1]})

    def test_input_document_and_patch_not_mutated_on_success(self):
        doc = {"a": {"b": [1]}}
        patch = [{"op": "add", "path": "/c", "value": {"d": [2]}}, {"op": "copy", "from": "/a", "path": "/e"}]
        snapshot_doc = copy.deepcopy(doc)
        snapshot_patch = copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        self.assertEqual(doc, snapshot_doc)
        self.assertEqual(patch, snapshot_patch)
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"d": [2]}, "e": {"b": [1]}})

    def test_added_value_is_copied_not_aliased(self):
        value = {"x": 1}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["x"] = 2
        self.assertEqual(value, {"x": 1})


class ErrorTests(unittest.TestCase):
    def test_unknown_operation_raises(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])

    def test_operation_must_be_object(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_patch_must_be_list(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})

    def test_missing_value_member_raises(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_member_raises(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "copy", "path": "/b"}])

    def test_non_string_path_raises(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": 3, "value": 1}])

    def test_leading_zero_index_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1, 2]}, [{"op": "replace", "path": "/a/01", "value": 0}])

    def test_negative_index_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1, 2]}, [{"op": "replace", "path": "/a/-1", "value": 0}])

    def test_non_numeric_index_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1, 2]}, [{"op": "remove", "path": "/a/x"}])

    def test_add_under_scalar_parent_raises(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_escaped_key_add_and_remove(self):
        doc = {"a/b": 1, "m~n": 2}
        result = apply_patch(doc, [
            {"op": "add", "path": "/c~1d", "value": 3},
            {"op": "remove", "path": "/m~0n"},
        ])
        self.assertEqual(result, {"a/b": 1, "c/d": 3})


if __name__ == "__main__":
    unittest.main()
