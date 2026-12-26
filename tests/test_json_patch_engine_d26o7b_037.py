import copy
import unittest

from repo_ready.json_patch_engine_d26o7b_037 import (
    JSONPatchError,
    JSONPatchTestFailed,
    JSONPointerError,
    apply_patch,
    escape_token,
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
        # RFC 6901 example: "~01" must decode to "~1", not "/".
        self.assertEqual(unescape_token("~01"), "~1")

    def test_invalid_escape_rejected(self):
        with self.assertRaises(JSONPointerError):
            unescape_token("bad~2")

    def test_dangling_tilde_rejected(self):
        with self.assertRaises(JSONPointerError):
            unescape_token("end~")

    def test_escape_roundtrip(self):
        raw = "a/b~c"
        self.assertEqual(escape_token(raw), "a~1b~0c")
        self.assertEqual(unescape_token(escape_token(raw)), raw)

    def test_parse_pointer_root_and_tokens(self):
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/b"), ["a", "b"])
        self.assertEqual(parse_pointer("/"), [""])

    def test_pointer_must_start_with_slash(self):
        with self.assertRaises(JSONPointerError):
            parse_pointer("a/b")

    def test_resolve_traverses_dicts_and_lists(self):
        doc = {"a": [{"b/c": 7}]}
        self.assertEqual(resolve_pointer(doc, "/a/0/b~1c"), 7)

    def test_resolve_does_not_mutate_input(self):
        doc = {"a": [1, 2]}
        before = copy.deepcopy(doc)
        resolve_pointer(doc, "/a/1")
        self.assertEqual(doc, before)

    def test_resolve_rejects_leading_zero_index(self):
        with self.assertRaises(JSONPointerError):
            resolve_pointer({"a": [1, 2]}, "/a/01")

    def test_resolve_rejects_dash_for_reads(self):
        with self.assertRaises(JSONPointerError):
            resolve_pointer({"a": [1]}, "/a/-")

    def test_resolve_rejects_traversal_into_scalar(self):
        with self.assertRaises(JSONPointerError):
            resolve_pointer({"a": 1}, "/a/b")


class OperationTests(unittest.TestCase):
    def test_add_dict_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_list_insert_and_append(self):
        doc = {"l": [1, 3]}
        out = apply_patch(doc, [
            {"op": "add", "path": "/l/1", "value": 2},
            {"op": "add", "path": "/l/-", "value": 4},
        ])
        self.assertEqual(out, {"l": [1, 2, 3, 4]})

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_remove_dict_member_and_list_item(self):
        out = apply_patch({"a": 1, "l": [1, 2, 3]}, [
            {"op": "remove", "path": "/a"},
            {"op": "remove", "path": "/l/0"},
        ])
        self.assertEqual(out, {"l": [2, 3]})

    def test_replace_value(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"})

    def test_replace_missing_key_fails(self):
        with self.assertRaises(JSONPointerError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_move_dict_member(self):
        self.assertEqual(apply_patch({"a": {"x": 1}}, [{"op": "move", "from": "/a/x", "path": "/b"}]),
                         {"a": {}, "b": 1})

    def test_move_list_item(self):
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "move", "from": "/l/0", "path": "/l/-"}]),
                         {"l": [2, 3, 1]})

    def test_move_onto_itself_is_noop(self):
        doc = {"a": 1}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_deep_copies_value(self):
        out = apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(out, {"a": {"x": [1]}, "b": {"x": [1]}})
        out["b"]["x"].append(2)
        self.assertEqual(out["a"], {"x": [1]})

    def test_test_op_passes_on_equal_value(self):
        doc = {"a": [1, {"b": None}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": None}]}]), doc)

    def test_test_op_bool_is_not_number(self):
        with self.assertRaises(JSONPatchTestFailed):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_op_fails_on_unequal_value(self):
        with self.assertRaises(JSONPatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])


class AtomicityTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "l": [1, 2]}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 99},
            {"op": "add", "path": "/l/-", "value": 3},
            {"op": "test", "path": "/a", "value": 2},  # fails: a is 1
        ]
        with self.assertRaises(JSONPatchTestFailed):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_failed_later_op_leaves_input_unchanged(self):
        doc = {"a": {"b": 1}}
        before = copy.deepcopy(doc)
        with self.assertRaises(JSONPointerError):
            apply_patch(doc, [
                {"op": "remove", "path": "/a/b"},
                {"op": "remove", "path": "/missing"},
            ])
        self.assertEqual(doc, before)

    def test_patch_values_are_not_aliased(self):
        value = {"k": [1]}
        patch = [{"op": "add", "path": "/x", "value": value}]
        out = apply_patch({}, patch)
        out["x"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class ValidationTests(unittest.TestCase):
    # C3: invalid array indices
    def test_add_index_past_end_rejected(self):
        with self.assertRaises(JSONPointerError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/2", "value": 0}])

    def test_remove_out_of_range_index_rejected(self):
        with self.assertRaises(JSONPointerError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/1"}])

    def test_non_numeric_index_rejected(self):
        with self.assertRaises(JSONPointerError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/x", "value": 0}])

    def test_negative_index_rejected(self):
        with self.assertRaises(JSONPointerError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/-1", "value": 0}])

    # C3: missing parents
    def test_add_missing_parent_rejected(self):
        with self.assertRaises(JSONPointerError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_copy_missing_parent_rejected(self):
        with self.assertRaises(JSONPointerError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/x/y"}])

    # C3: moving prefix into own descendant
    def test_move_into_own_descendant_rejected(self):
        doc = {"a": {"b": {}}}
        with self.assertRaises(JSONPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_move_prefix_string_is_not_descendant(self):
        # "/ab" is not a descendant of "/a": must be allowed.
        out = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(out, {"ab": 1})

    # C4: edge errors
    def test_unknown_op_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])

    def test_missing_value_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": 1}, [{"op": "move", "path": "/b"}])

    def test_remove_root_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_patch_must_be_list(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})

    def test_operation_must_be_object(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, ["add"])


if __name__ == "__main__":
    unittest.main()
