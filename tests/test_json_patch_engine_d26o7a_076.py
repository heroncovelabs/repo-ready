import copy
import unittest

from repo_ready.json_patch_engine_d26o7a_076 import (
    JsonPatchError,
    apply_patch,
    escape_token,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class PointerTests(unittest.TestCase):
    def test_unescape_tilde_one_is_slash(self):
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_unescape_tilde_zero_is_tilde(self):
        self.assertEqual(unescape_token("m~0n"), "m~n")

    def test_unescape_order_tilde_one_then_tilde_zero(self):
        # "~01" must decode to "~1", not "/".
        self.assertEqual(unescape_token("~01"), "~1")

    def test_escape_round_trip(self):
        raw = "a/b~c~1"
        self.assertEqual(unescape_token(escape_token(raw)), raw)

    def test_invalid_escape_rejected(self):
        for bad in ("~", "~2", "a~"):
            with self.subTest(token=bad):
                with self.assertRaises(JsonPatchError):
                    unescape_token(bad)

    def test_pointer_must_start_with_slash(self):
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_empty_pointer_is_whole_document(self):
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(resolve_pointer({"a": 1}, ""), {"a": 1})

    def test_resolve_dict_and_list(self):
        doc = {"a/b": [10, {"c~d": "x"}]}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/c~0d"), "x")
        self.assertEqual(resolve_pointer(doc, "/a~1b/0"), 10)

    def test_resolve_rejects_bad_indices(self):
        doc = {"l": [1, 2]}
        for ptr in ("/l/2", "/l/-", "/l/01", "/l/x", "/l/-1"):
            with self.subTest(pointer=ptr):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(doc, ptr)

    def test_resolve_missing_key_and_scalar_traversal(self):
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": 1}, "/b")
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": 1}, "/a/b")

    def test_resolve_does_not_mutate(self):
        doc = {"a": [1]}
        before = copy.deepcopy(doc)
        resolve_pointer(doc, "/a/0")
        self.assertEqual(doc, before)


class AddTests(unittest.TestCase):
    def test_add_dict_key(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
                         {"a": 1, "b": 2})

    def test_add_list_insert_middle(self):
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]),
                         [1, 2, 3])

    def test_add_list_end_with_dash_and_index_len(self):
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_missing_parent_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_invalid_index_rejected(self):
        for ptr in ("/3", "/-1", "/01", "/x"):
            with self.subTest(pointer=ptr):
                with self.assertRaises(JsonPatchError):
                    apply_patch([1, 2], [{"op": "add", "path": ptr, "value": 0}])

    def test_add_missing_value_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])


class RemoveTests(unittest.TestCase):
    def test_remove_dict_key(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element(self):
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_remove_root_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_dict_value(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]),
                         {"a": 5})

    def test_replace_list_element(self):
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 7}]),
                         [7, 2])

    def test_replace_missing_target_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 5}])
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 5}])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 2}]), 2)


class MoveTests(unittest.TestCase):
    def test_move_dict_key(self):
        self.assertEqual(
            apply_patch({"a": {"x": 1}, "b": {}},
                        [{"op": "move", "from": "/a/x", "path": "/b/y"}]),
            {"a": {}, "b": {"y": 1}})

    def test_move_within_list(self):
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/2"}]),
                         [2, 3, 1])

    def test_move_missing_source_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])

    def test_move_prefix_into_own_descendant_rejected(self):
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/c"}])
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "", "path": "/x"}])

    def test_move_into_descendant_rejected_even_when_removal_keeps_parent(self):
        # Without the descendant guard this would succeed: after removing
        # /l/0 the path /l/0 names a different element that can take /z.
        doc = {"l": [{"a": 1}, {"b": 2}]}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/l/0", "path": "/l/0/z"}])
        self.assertEqual(doc, {"l": [{"a": 1}, {"b": 2}]})

    def test_move_to_sibling_with_shared_prefix_allowed(self):
        # "/ab" is not a descendant of "/a"; only real path-segment prefixes count.
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}]),
                         {"ab": 1})


class CopyTests(unittest.TestCase):
    def test_copy_dict_value_is_independent(self):
        result = apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})

    def test_copy_missing_source_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])


class TestOpTests(unittest.TestCase):
    def test_test_passes_on_equal(self):
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "x"}]}]),
                         doc)

    def test_test_fails_on_different_value(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_bool_is_not_number(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_test_missing_path_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])


class AtomicityTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "list": [1, 2]}
        patch = [
            {"op": "replace", "path": "/a", "value": 99},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "test", "path": "/a", "value": 1},  # fails: a is 1 in the input, 99 now
        ]
        before = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, before)

    def test_failed_later_op_leaves_input_unchanged(self):
        doc = {"a": [1]}
        before = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "remove", "path": "/a/0"},
                              {"op": "remove", "path": "/missing"}])
        self.assertEqual(doc, before)

    def test_success_does_not_mutate_input_or_patch(self):
        doc = {"a": {"b": [1]}}
        patch = [{"op": "add", "path": "/a/b/-", "value": {"c": 2}},
                 {"op": "replace", "path": "/a/b/0", "value": 5}]
        doc_before, patch_before = copy.deepcopy(doc), copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        self.assertEqual(result, {"a": {"b": [5, {"c": 2}]}})
        self.assertEqual(doc, doc_before)
        self.assertEqual(patch, patch_before)

    def test_inserted_values_are_copied_from_patch(self):
        value = {"x": [1]}
        patch = [{"op": "add", "path": "/a", "value": value}]
        result = apply_patch({}, patch)
        result["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class EdgeErrorTests(unittest.TestCase):
    def test_patch_must_be_list(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})

    def test_operation_must_be_object(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_unknown_operation_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "merge", "path": "/a", "value": 1}])

    def test_missing_op_or_path_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"path": "/a", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "value": 1}])

    def test_move_and_copy_require_from(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "path": "/a"}])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "path": "/a"}])

    def test_invalid_pointer_in_op_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "a"}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a~": 1}, [{"op": "remove", "path": "/a~"}])


if __name__ == "__main__":
    unittest.main()
