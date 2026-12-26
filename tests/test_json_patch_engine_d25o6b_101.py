import copy
import unittest

from repo_ready.json_patch_engine_d25o6b_101 import (
    JsonPatchError,
    PatchTestFailed,
    apply_patch,
    escape_token,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class PointerTests(unittest.TestCase):
    def test_unescape_tilde_one_to_slash(self):
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_unescape_tilde_zero_to_tilde(self):
        self.assertEqual(unescape_token("m~0n"), "m~n")

    def test_unescape_order_is_tilde_one_before_tilde_zero(self):
        # "~01" must decode to "~1", not "/".
        self.assertEqual(unescape_token("~01"), "~1")

    def test_invalid_escape_rejected(self):
        with self.assertRaises(JsonPatchError):
            unescape_token("a~2b")

    def test_trailing_tilde_rejected(self):
        with self.assertRaises(JsonPatchError):
            unescape_token("a~")

    def test_escape_roundtrip(self):
        for raw in ["a/b", "m~n", "~1/~0", "plain"]:
            self.assertEqual(unescape_token(escape_token(raw)), raw)

    def test_parse_pointer_root_and_tokens(self):
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a~1b/c~0d/"), ["a/b", "c~d", ""])

    def test_pointer_must_start_with_slash(self):
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_resolve_dict_and_list(self):
        doc = {"a/b": [10, {"c": 3}]}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/c"), 3)

    def test_resolve_missing_member_rejected(self):
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": 1}, "/b")

    def test_resolve_descend_into_scalar_rejected(self):
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": 1}, "/a/b")

    def test_resolve_does_not_mutate(self):
        doc = {"a": [1, 2]}
        before = copy.deepcopy(doc)
        resolve_pointer(doc, "/a/0")
        self.assertEqual(doc, before)


class AddTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_list_insert_middle(self):
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])

    def test_add_list_dash_appends(self):
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])

    def test_add_list_at_length_allowed(self):
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_missing_parent_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/x/y", "value": 1}])

    def test_add_out_of_range_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/5", "value": 2}])

    def test_add_requires_value(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])


class RemoveTests(unittest.TestCase):
    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element(self):
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_member_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_out_of_range_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_remove_root_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_list_element(self):
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 9}]), [9, 2])

    def test_replace_missing_member_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_list_append_position_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 2}])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")


class MoveTests(unittest.TestCase):
    def test_move_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}]),
            {"b": 1},
        )

    def test_move_list_element_to_object(self):
        self.assertEqual(
            apply_patch({"l": [1, 2]}, [{"op": "move", "from": "/l/0", "path": "/x"}]),
            {"l": [2], "x": 1},
        )

    def test_move_into_own_descendant_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_root_into_descendant_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "", "path": "/a"}])

    def test_move_missing_source_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])

    def test_move_sibling_prefix_is_allowed(self):
        # "/a" is not an ancestor of "/ab"; this must not be treated as a descendant.
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}]),
            {"ab": 1},
        )


class CopyTests(unittest.TestCase):
    def test_copy_object_member(self):
        self.assertEqual(
            apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}]),
            {"a": [1], "b": [1]},
        )

    def test_copy_is_deep(self):
        src = {"a": {"n": [1]}}
        result = apply_patch(src, [{"op": "copy", "from": "/a", "path": "/b"}])
        result["b"]["n"].append(2)
        self.assertEqual(result["a"], {"n": [1]})

    def test_copy_missing_source_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])


class TestOpTests(unittest.TestCase):
    def test_test_match_passes(self):
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": "x"}]), doc)

    def test_test_mismatch_raises_patch_test_failed(self):
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_bool_is_not_number(self):
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_missing_path_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])

    def test_atomic_rollback_after_failed_test_op(self):
        doc = {"a": 1, "list": [1, 2]}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 999},
            {"op": "add", "path": "/c", "value": 3},
        ]
        with self.assertRaises(PatchTestFailed):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_atomic_rollback_returns_no_partial_result(self):
        doc = {"a": 1}
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, {"a": 1})


class EdgeErrorTests(unittest.TestCase):
    def test_input_not_mutated_on_success(self):
        doc = {"a": [1, 2], "b": {"c": 1}}
        before = copy.deepcopy(doc)
        apply_patch(doc, [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
        ])
        self.assertEqual(doc, before)

    def test_added_value_is_copied(self):
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})

    def test_leading_zero_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_non_numeric_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/x", "value": 0}])

    def test_dash_not_valid_for_replace(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 0}])

    def test_dash_not_valid_for_remove(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_negative_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/-1"}])

    def test_unknown_operation_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "increment", "path": "/a"}])

    def test_patch_must_be_list(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})

    def test_operation_must_be_object(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_missing_from_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "path": "/a"}])

    def test_error_message_names_failing_index(self):
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1}, {"op": "remove", "path": "/zz"}])
        self.assertIn("operation 1", str(ctx.exception))

    def test_escaped_keys_in_patch_paths(self):
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1}, {"op": "add", "path": "/m~0n", "value": 2}]),
            {"a/b": 1, "m~n": 2},
        )


if __name__ == "__main__":
    unittest.main()
