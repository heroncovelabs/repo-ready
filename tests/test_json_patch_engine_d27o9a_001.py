import copy
import unittest

from repo_ready.json_patch_engine_d27o9a_001 import (
    JsonPatchError,
    JsonPatchTestFailed,
    JsonPointerError,
    apply_patch,
    escape_token,
    json_equal,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class PointerTests(unittest.TestCase):
    def test_unescape_tilde_one_to_slash(self):
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_unescape_tilde_zero_to_tilde(self):
        self.assertEqual(unescape_token("m~0n"), "m~n")

    def test_unescape_order_tilde_one_then_tilde_zero(self):
        # "~01" must decode to "~1", not "/"
        self.assertEqual(unescape_token("~01"), "~1")

    def test_invalid_tilde_escape_rejected(self):
        with self.assertRaises(JsonPointerError):
            unescape_token("a~2b")
        with self.assertRaises(JsonPointerError):
            unescape_token("trailing~")

    def test_escape_roundtrip(self):
        for key in ["a/b", "m~n", "~1", "plain"]:
            self.assertEqual(unescape_token(escape_token(key)), key)

    def test_pointer_must_start_with_slash(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("foo")

    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), [])

    def test_resolve_dict_and_list_traversal(self):
        doc = {"a/b": [10, {"c~d": "x"}]}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/c~0d"), "x")
        self.assertEqual(resolve_pointer(doc, "/a~1b/0"), 10)

    def test_resolve_rejects_leading_zero_index(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": [1, 2]}, "/a/01")

    def test_resolve_rejects_out_of_range_index(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": [1, 2]}, "/a/2")

    def test_resolve_rejects_non_numeric_index(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": [1, 2]}, "/a/x")

    def test_resolve_missing_key(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/b")

    def test_resolve_through_scalar(self):
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/a/b")


class JsonEqualTests(unittest.TestCase):
    def test_bool_is_not_int(self):
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(0, False))

    def test_nested_equality(self):
        self.assertTrue(json_equal({"a": [1, {"b": None}]}, {"a": [1, {"b": None}]}))
        self.assertFalse(json_equal({"a": [1]}, {"a": [1, 2]}))


class AddTests(unittest.TestCase):
    def test_add_dict_key(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
                         {"a": 1, "b": 2})

    def test_add_list_insert_at_index(self):
        self.assertEqual(apply_patch({"l": [1, 3]}, [{"op": "add", "path": "/l/1", "value": 2}]),
                         {"l": [1, 2, 3]})

    def test_add_list_dash_appends(self):
        self.assertEqual(apply_patch({"l": [1]}, [{"op": "add", "path": "/l/-", "value": 2}]),
                         {"l": [1, 2]})

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_list_index_past_end_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/5", "value": 2}])

    def test_add_missing_parent_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_invalid_index_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/-1", "value": 2}])


class RemoveTests(unittest.TestCase):
    def test_remove_dict_key(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]),
                         {"b": 2})

    def test_remove_list_element(self):
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/1"}]),
                         {"l": [1, 3]})

    def test_remove_missing_key_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/zz"}])

    def test_remove_dash_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/-"}])

    def test_remove_root_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_dict_value(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]),
                         {"a": 5})

    def test_replace_list_element(self):
        self.assertEqual(apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/0", "value": 7}]),
                         {"l": [7, 2]})

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_replace_missing_key_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_replace_list_out_of_range_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/1", "value": 1}])


class MoveTests(unittest.TestCase):
    def test_move_key(self):
        self.assertEqual(apply_patch({"a": {"x": 1}, "b": {}},
                                     [{"op": "move", "from": "/a/x", "path": "/b/y"}]),
                         {"a": {}, "b": {"y": 1}})

    def test_move_list_element(self):
        self.assertEqual(apply_patch({"l": [1, 2, 3]},
                                     [{"op": "move", "from": "/l/0", "path": "/l/-"}]),
                         {"l": [2, 3, 1]})

    def test_move_missing_source_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/zz", "path": "/b"}])

    def test_move_prefix_into_own_descendant_rejected(self):
        doc = {"a": {"b": {"c": 1}}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/x"}])

    def test_move_to_same_path_is_noop(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]),
                         {"a": 1})


class CopyTests(unittest.TestCase):
    def test_copy_creates_independent_value(self):
        result = apply_patch({"a": {"x": [1]}},
                             [{"op": "copy", "from": "/a", "path": "/b"},
                              {"op": "add", "path": "/b/x/-", "value": 2}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1, 2]}})

    def test_copy_missing_source_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "copy", "from": "/nope", "path": "/b"}])

    def test_copy_missing_parent_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/x/y"}])


class TestOpTests(unittest.TestCase):
    def test_test_passes_on_equal_value(self):
        self.assertEqual(apply_patch({"a": [1, 2]}, [{"op": "test", "path": "/a", "value": [1, 2]}]),
                         {"a": [1, 2]})

    def test_test_fails_on_different_value(self):
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_distinguishes_bool_from_int(self):
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_test_missing_path_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/b", "value": 1}])


class AtomicRollbackTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "l": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 99},
            {"op": "add", "path": "/l/-", "value": 3},
            {"op": "test", "path": "/a", "value": 2},  # fails: a is 1
        ]
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_failed_later_op_leaves_input_unchanged(self):
        doc = {"a": {"b": 1}}
        original = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "remove", "path": "/a/b"},
                              {"op": "remove", "path": "/missing"}])
        self.assertEqual(doc, original)

    def test_successful_patch_does_not_mutate_input(self):
        doc = {"l": [1], "m": {"k": "v"}}
        original = copy.deepcopy(doc)
        result = apply_patch(doc, [{"op": "add", "path": "/l/-", "value": 2},
                                   {"op": "move", "from": "/m/k", "path": "/n"}])
        self.assertEqual(doc, original)
        self.assertEqual(result, {"l": [1, 2], "m": {}, "n": "v"})

    def test_patch_value_not_aliased_into_result(self):
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class EdgeErrorTests(unittest.TestCase):
    def test_unknown_operation_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])

    def test_missing_op_field_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"path": "/a", "value": 1}])

    def test_missing_path_field_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "value": 1}])

    def test_missing_value_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "copy", "path": "/b"}])

    def test_invalid_escape_in_patch_path_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/a~2"}])

    def test_patch_must_be_list(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})

    def test_operation_must_be_object(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_escaped_keys_in_add_and_remove(self):
        result = apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1},
                                  {"op": "add", "path": "/m~0n", "value": 2}])
        self.assertEqual(result, {"a/b": 1, "m~n": 2})
        self.assertEqual(apply_patch(result, [{"op": "remove", "path": "/a~1b"}]), {"m~n": 2})


if __name__ == "__main__":
    unittest.main()
