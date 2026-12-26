import copy
import unittest

from repo_ready.json_patch_engine_d26o7a_188 import (
    JsonPatchError,
    PointerError,
    apply_patch,
    escape_token,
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

    def test_unescape_order_tilde01_is_tilde1(self):
        # RFC 6901: "~01" must unescape to "~1", not "/".
        self.assertEqual(unescape_token("~01"), "~1")

    def test_invalid_escape_rejected(self):
        with self.assertRaises(PointerError):
            unescape_token("a~2b")

    def test_trailing_tilde_rejected(self):
        with self.assertRaises(PointerError):
            unescape_token("a~")

    def test_escape_roundtrip(self):
        raw = "a/b~c~1"
        self.assertEqual(unescape_token(escape_token(raw)), raw)

    def test_parse_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), [])

    def test_parse_requires_leading_slash(self):
        with self.assertRaises(PointerError):
            parse_pointer("a/b")

    def test_parse_pointer_non_string(self):
        with self.assertRaises(TypeError):
            parse_pointer(None)

    def test_resolve_dict_and_list(self):
        doc = {"a/b": [10, {"c~d": "x"}]}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/c~0d"), "x")
        self.assertEqual(resolve_pointer(doc, "/a~1b/0"), 10)

    def test_resolve_missing_key_error(self):
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": 1}, "/b")

    def test_resolve_list_index_with_leading_zero_rejected(self):
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": [1, 2]}, "/a/01")

    def test_resolve_list_dash_rejected(self):
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": [1]}, "/a/-")

    def test_resolve_out_of_range_rejected(self):
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": [1]}, "/a/1")

    def test_resolve_through_scalar_rejected(self):
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": 1}, "/a/b")


class JsonEqualTests(unittest.TestCase):
    def test_bool_not_equal_to_int(self):
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(0, False))

    def test_int_equal_to_float(self):
        self.assertTrue(json_equal(1, 1.0))

    def test_nested_structures(self):
        self.assertTrue(json_equal({"a": [1, {"b": None}]}, {"a": [1.0, {"b": None}]}))
        self.assertFalse(json_equal({"a": [1]}, {"a": [1, 2]}))


class AddTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_overwrites_existing_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_list_insert_middle(self):
        self.assertEqual(apply_patch({"l": [1, 3]}, [{"op": "add", "path": "/l/1", "value": 2}]), {"l": [1, 2, 3]})

    def test_add_list_dash_appends(self):
        self.assertEqual(apply_patch({"l": [1]}, [{"op": "add", "path": "/l/-", "value": 2}]), {"l": [1, 2]})

    def test_add_list_index_len_allowed(self):
        self.assertEqual(apply_patch({"l": [1]}, [{"op": "add", "path": "/l/1", "value": 2}]), {"l": [1, 2]})

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_list_index_past_end_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/2", "value": 2}])

    def test_add_missing_parent_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/x/y", "value": 1}])

    def test_add_missing_value_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/x"}])

    def test_add_value_is_copied_not_aliased(self):
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/x", "value": value}])
        result["x"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class RemoveTests(unittest.TestCase):
    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element(self):
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/1"}]), {"l": [1, 3]})

    def test_remove_missing_member_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_list_dash_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/-"}])

    def test_remove_root_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_list_element(self):
        self.assertEqual(apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/0", "value": 0}]), {"l": [0, 2]})

    def test_replace_missing_member_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 5}])

    def test_replace_list_index_out_of_range_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/1", "value": 5}])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")


class MoveTests(unittest.TestCase):
    def test_move_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}]), {"b": 1})

    def test_move_list_element(self):
        self.assertEqual(
            apply_patch({"l": [1, 2, 3]}, [{"op": "move", "from": "/l/0", "path": "/l/2"}]),
            {"l": [2, 3, 1]},
        )

    def test_move_missing_source_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/x", "path": "/b"}])

    def test_move_into_own_descendant_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_into_own_child_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/x"}])

    def test_move_prefix_string_sibling_is_allowed(self):
        # "/ab" is not a descendant of "/a" even though the string starts with "/a".
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_move_from_root_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "", "path": "/b"}])


class CopyTests(unittest.TestCase):
    def test_copy_member(self):
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}]), {"a": [1], "b": [1]})

    def test_copy_is_deep(self):
        result = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        result["b"].append(2)
        self.assertEqual(result["a"], [1])

    def test_copy_missing_source_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": "/x", "path": "/y"}])

    def test_copy_into_list(self):
        self.assertEqual(
            apply_patch({"l": [1], "a": 9}, [{"op": "copy", "from": "/a", "path": "/l/-"}]),
            {"l": [1, 9], "a": 9},
        )


class TestOpTests(unittest.TestCase):
    def test_test_success_is_noop(self):
        doc = {"a": [1, 2]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, 2]}]), doc)

    def test_test_bool_vs_int_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_missing_path_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/b", "value": 1}])

    def test_test_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "", "value": {"a": 1}}]), {"a": 1})


class AtomicityTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        original = {"a": 1, "l": [1, 2]}
        snapshot = copy.deepcopy(original)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/l/0"},
            {"op": "test", "path": "/a", "value": 999},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(original, patch)
        self.assertEqual(original, snapshot)

    def test_failed_later_op_leaves_input_unchanged(self):
        original = {"a": {"b": [1]}}
        snapshot = copy.deepcopy(original)
        with self.assertRaises(JsonPatchError):
            apply_patch(original, [
                {"op": "replace", "path": "/a/b/0", "value": 5},
                {"op": "move", "from": "/a", "path": "/a/c"},
            ])
        self.assertEqual(original, snapshot)

    def test_successful_patch_does_not_mutate_input(self):
        original = {"a": [1, {"x": 1}]}
        snapshot = copy.deepcopy(original)
        result = apply_patch(original, [
            {"op": "add", "path": "/a/1/y", "value": 2},
            {"op": "move", "from": "/a/0", "path": "/c"},
        ])
        self.assertEqual(original, snapshot)
        self.assertEqual(result, {"a": [{"x": 1, "y": 2}], "c": 1})


class PatchValidationTests(unittest.TestCase):
    def test_unknown_op_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])

    def test_operation_not_object_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_missing_path_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove"}])

    def test_missing_from_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "path": "/a"}])

    def test_patch_must_be_list(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})

    def test_invalid_index_token_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/x", "value": 1}])

    def test_negative_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/-1", "value": 1}])

    def test_dash_outside_add_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/-", "value": 1}])

    def test_escaped_keys_in_operations(self):
        result = apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1},
                                  {"op": "add", "path": "/m~0n", "value": 2}])
        self.assertEqual(result, {"a/b": 1, "m~n": 2})


if __name__ == "__main__":
    unittest.main()
