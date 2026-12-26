import copy
import unittest

from repo_ready.json_patch_engine_d26o7b_025 import (
    JsonPatchError,
    PatchTestError,
    PointerError,
    apply_patch,
    escape_token,
    json_equal,
    parse_pointer,
    resolve,
    unescape_token,
    validate_pointer,
)


class PointerTests(unittest.TestCase):
    def test_unescape_tilde1_is_slash(self):
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_unescape_tilde0_is_tilde(self):
        self.assertEqual(unescape_token("m~0n"), "m~n")

    def test_unescape_order_is_tilde1_before_tilde0(self):
        # "~01" must decode to "~1", not "/".
        self.assertEqual(unescape_token("~01"), "~1")

    def test_escape_roundtrip(self):
        raw = "a/b~c"
        self.assertEqual(escape_token(raw), "a~1b~0c")
        self.assertEqual(unescape_token(escape_token(raw)), raw)

    def test_invalid_tilde_escape_rejected(self):
        with self.assertRaises(PointerError):
            unescape_token("a~2b")
        with self.assertRaises(PointerError):
            validate_pointer("/a~")

    def test_pointer_must_start_with_slash(self):
        with self.assertRaises(PointerError):
            parse_pointer("a/b")

    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), [])

    def test_resolve_dict_and_list(self):
        doc = {"a/b": [10, {"c~d": "x"}]}
        self.assertEqual(resolve(doc, "/a~1b/1/c~0d"), "x")
        self.assertEqual(resolve(doc, "/a~1b/0"), 10)

    def test_resolve_does_not_mutate(self):
        doc = {"a": [1, 2]}
        before = copy.deepcopy(doc)
        resolve(doc, "/a/0")
        self.assertEqual(doc, before)

    def test_resolve_rejects_bad_index_forms(self):
        doc = {"a": [1, 2]}
        for bad in ("/a/-", "/a/01", "/a/+1", "/a/x", "/a/5"):
            with self.subTest(pointer=bad), self.assertRaises(PointerError):
                resolve(doc, bad)

    def test_resolve_missing_key_and_scalar_traversal(self):
        with self.assertRaises(PointerError):
            resolve({"a": 1}, "/b")
        with self.assertRaises(PointerError):
            resolve({"a": 1}, "/a/b")


class AddTests(unittest.TestCase):
    def test_add_dict_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_replaces_existing_dict_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_list_insert_at_index(self):
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])

    def test_add_list_append_with_dash(self):
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])

    def test_add_list_at_length_is_allowed(self):
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_rejects_index_past_end(self):
        with self.assertRaises(PointerError):
            apply_patch([1], [{"op": "add", "path": "/5", "value": 2}])

    def test_add_rejects_missing_parent(self):
        with self.assertRaises(PointerError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 2}])

    def test_add_rejects_leading_zero_index(self):
        with self.assertRaises(PointerError):
            apply_patch([1, 2], [{"op": "add", "path": "/01", "value": 2}])

    def test_add_requires_value(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])


class RemoveTests(unittest.TestCase):
    def test_remove_dict_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element(self):
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_key_fails(self):
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_list_out_of_range_fails(self):
        with self.assertRaises(PointerError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_remove_root_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_dict_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_list_element(self):
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 7}]), [7, 2])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_replace_missing_key_fails(self):
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_replace_dash_fails(self):
        with self.assertRaises(PointerError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 1}])


class MoveCopyTests(unittest.TestCase):
    def test_move_dict_member(self):
        self.assertEqual(
            apply_patch({"a": {"x": 1}, "b": 2}, [{"op": "move", "from": "/a/x", "path": "/c"}]),
            {"a": {}, "b": 2, "c": 1},
        )

    def test_move_list_element(self):
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/-"}]), [2, 3, 1]
        )

    def test_move_to_same_location_is_noop(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_prefix_into_own_descendant_fails(self):
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/c"}])

    def test_move_from_missing_fails(self):
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/b", "path": "/c"}])

    def test_move_requires_from(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "path": "/c"}])

    def test_copy_dict_member_is_deep(self):
        result = apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})

    def test_copy_list_element(self):
        self.assertEqual(apply_patch([1, 2], [{"op": "copy", "from": "/1", "path": "/0"}]), [2, 1, 2])

    def test_copy_missing_source_fails(self):
        with self.assertRaises(PointerError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])


class TestOpTests(unittest.TestCase):
    def test_test_op_passes_on_equal_value(self):
        self.assertEqual(apply_patch({"a": [1, {"b": None}]}, [{"op": "test", "path": "/a", "value": [1, {"b": None}]}]), {"a": [1, {"b": None}]})

    def test_test_op_fails_on_different_value(self):
        with self.assertRaises(PatchTestError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_op_missing_path_fails(self):
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/b", "value": 1}])

    def test_test_op_bool_is_not_int(self):
        with self.assertRaises(PatchTestError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        self.assertFalse(json_equal(0, False))
        self.assertFalse(json_equal([1], [True]))

    def test_test_op_int_equals_float(self):
        self.assertTrue(json_equal(1, 1.0))


class AtomicityTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "list": [1, 2]}
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/a"},
            {"op": "test", "path": "/b", "value": 999},
        ]
        before = copy.deepcopy(doc)
        with self.assertRaises(PatchTestError):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_failed_later_op_leaves_input_untouched(self):
        doc = {"a": [1]}
        before = copy.deepcopy(doc)
        with self.assertRaises(PointerError):
            apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}, {"op": "remove", "path": "/zzz"}])
        self.assertEqual(doc, before)

    def test_success_does_not_mutate_input(self):
        doc = {"a": {"b": [1]}}
        before = copy.deepcopy(doc)
        result = apply_patch(doc, [{"op": "add", "path": "/a/b/-", "value": 2}])
        self.assertEqual(result, {"a": {"b": [1, 2]}})
        self.assertEqual(doc, before)


class EdgeErrorTests(unittest.TestCase):
    def test_patch_must_be_list(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})

    def test_operation_must_be_object(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_unknown_op_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])

    def test_missing_op_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"path": "/a"}])

    def test_path_must_be_string(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": 1, "value": 1}])

    def test_malformed_pointer_in_patch_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({}, [{"op": "add", "path": "a", "value": 1}])

    def test_all_errors_are_value_errors(self):
        with self.assertRaises(ValueError):
            apply_patch({}, [{"op": "remove", "path": "/x"}])


if __name__ == "__main__":
    unittest.main()
