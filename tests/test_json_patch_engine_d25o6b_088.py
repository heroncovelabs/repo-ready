import copy
import unittest

from repo_ready.json_patch_engine_d25o6b_088 import (
    JsonPatchError,
    apply_patch,
    escape_token,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class PointerTests(unittest.TestCase):
    def test_unescape_tilde_one_is_slash(self) -> None:
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_unescape_tilde_zero_is_tilde(self) -> None:
        self.assertEqual(unescape_token("m~0n"), "m~n")

    def test_unescape_order_tilde_one_then_zero(self) -> None:
        # "~01" must decode to "~1", not "/".
        self.assertEqual(unescape_token("~01"), "~1")

    def test_invalid_escape_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            unescape_token("a~2b")

    def test_trailing_tilde_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            unescape_token("abc~")

    def test_escape_round_trip(self) -> None:
        raw = "a/b~c"
        self.assertEqual(unescape_token(escape_token(raw)), raw)
        self.assertEqual(escape_token(raw), "a~1b~0c")

    def test_pointer_must_start_with_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_pointer_must_be_string(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer(None)

    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_resolve_traverses_dicts_and_lists(self) -> None:
        doc = {"a": [{"b/c": 7}]}
        self.assertEqual(resolve_pointer(doc, "/a/0/b~1c"), 7)

    def test_resolve_missing_member_raises(self) -> None:
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": 1}, "/b")

    def test_resolve_scalar_descent_raises(self) -> None:
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": 1}, "/a/b")

    def test_apply_does_not_mutate_input(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        patch = [
            {"op": "add", "path": "/a/1/c", "value": {"x": [1]}},
            {"op": "replace", "path": "/a/0", "value": 9},
        ]
        before = copy.deepcopy(doc)
        before_patch = copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        self.assertEqual(doc, before)
        self.assertEqual(patch, before_patch)
        self.assertEqual(result, {"a": [9, {"b": 2, "c": {"x": [1]}}]})

    def test_value_is_copied_not_aliased(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class AddTests(unittest.TestCase):
    def test_add_dict_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_list_insert_at_index(self) -> None:
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])

    def test_add_list_dash_appends(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])

    def test_add_list_at_length_allowed(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_overwrites_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 5}]), {"a": 5})


class RemoveTests(unittest.TestCase):
    def test_remove_dict_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_member_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_root_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_dict_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 2}]), {"a": 2})

    def test_replace_list_element(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 9}]), [9, 2])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_replace_missing_member_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 2}])

    def test_replace_list_past_end_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 2}])


class MoveTests(unittest.TestCase):
    def test_move_dict_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": {"x": 1}}, [{"op": "move", "from": "/a/x", "path": "/b"}]),
            {"a": {}, "b": 1},
        )

    def test_move_list_element(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/-"}]), [2, 3, 1])

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_missing_source_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/b", "path": "/c"}])

    def test_move_prefix_into_own_descendant_fails(self) -> None:
        doc = {"a": {"b": {"c": 1}}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/x"}])

    def test_move_root_into_child_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "", "path": "/a"}])

    def test_move_sibling_with_shared_string_prefix_allowed(self) -> None:
        # "/a" is not an ancestor of "/ab"; this must succeed.
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}]),
            {"ab": 1},
        )


class CopyTests(unittest.TestCase):
    def test_copy_dict_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}]),
            {"a": [1], "b": [1]},
        )

    def test_copy_is_deep(self) -> None:
        result = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        result["b"].append(2)
        self.assertEqual(result["a"], [1])

    def test_copy_missing_source_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": "/x", "path": "/y"}])


class TestOpTests(unittest.TestCase):
    def test_test_equal_passes(self) -> None:
        doc = {"a": [1, {"b": None}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": None}]}]), doc)

    def test_test_unequal_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_bool_is_not_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_test_missing_path_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])

    def test_failed_test_rolls_back_earlier_ops(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 99},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 2},  # fails: a is 1
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 3", str(ctx.exception))
        self.assertEqual(doc, before)

    def test_failed_op_mid_patch_returns_no_partial_result(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "remove", "path": "/missing"},
            ])
        self.assertEqual(doc, {"a": 1})


class EscapingTests(unittest.TestCase):
    def test_add_with_escaped_slash_key(self) -> None:
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1}]),
            {"a/b": 1},
        )

    def test_add_with_escaped_tilde_key(self) -> None:
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/m~0n", "value": 1}]),
            {"m~n": 1},
        )

    def test_remove_with_escaped_key(self) -> None:
        self.assertEqual(
            apply_patch({"a/b": 1, "c": 2}, [{"op": "remove", "path": "/a~1b"}]),
            {"c": 2},
        )

    def test_invalid_escape_in_patch_path_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/a~2"}])


class ArrayIndexTests(unittest.TestCase):
    def test_negative_index_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/-1"}])

    def test_non_numeric_index_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/x", "value": 2}])

    def test_leading_zero_index_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "remove", "path": "/01"}])

    def test_index_past_end_for_add_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])

    def test_index_past_end_for_remove_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_dash_rejected_for_remove(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_dash_rejected_for_replace(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 2}])

    def test_dash_rejected_for_read(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "test", "path": "/a/-", "value": 1}])

    def test_unicode_digits_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/\u0660"}])


class MissingParentTests(unittest.TestCase):
    def test_add_missing_parent_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_missing_deep_parent_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {}}, [{"op": "add", "path": "/a/b/c", "value": 1}])

    def test_add_parent_is_scalar_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_copy_into_missing_parent_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/x/y"}])

    def test_move_into_missing_parent_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/x/y"}])


class PatchStructureTests(unittest.TestCase):
    def test_unknown_op_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])

    def test_missing_value_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "path": "/a"}])

    def test_missing_path_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove"}])

    def test_operation_not_object_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_patch_not_list_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})


if __name__ == "__main__":
    unittest.main()
