import copy
import unittest

from repo_ready.json_patch_engine_d27o10c_099 import (
    PatchError,
    PointerError,
    apply_patch,
    escape_token,
    parse_pointer,
    resolve_pointer,
    unescape_token,
    validate_pointer,
)


class PointerTests(unittest.TestCase):
    def test_unescape_tilde1_to_slash(self):
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_unescape_tilde0_to_tilde(self):
        self.assertEqual(unescape_token("m~0n"), "m~n")

    def test_unescape_order_tilde01_is_tilde1(self):
        # RFC 6901: ~01 must decode to "~1", not "/".
        self.assertEqual(unescape_token("~01"), "~1")

    def test_unescape_invalid_escape_rejected(self):
        with self.assertRaises(PointerError):
            unescape_token("a~2b")

    def test_unescape_trailing_tilde_rejected(self):
        with self.assertRaises(PointerError):
            unescape_token("a~")

    def test_escape_roundtrip(self):
        for token in ["a/b", "m~n", "~1", "plain", "x/~y"]:
            self.assertEqual(unescape_token(escape_token(token)), token)

    def test_parse_pointer_root_and_tokens(self):
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a~1b/m~0n/0"), ["a/b", "m~n", "0"])

    def test_pointer_must_start_with_slash(self):
        with self.assertRaises(PointerError):
            validate_pointer("a/b")

    def test_pointer_must_be_string(self):
        with self.assertRaises(PointerError):
            validate_pointer(None)  # type: ignore[arg-type]

    def test_traverse_dict_and_list(self):
        doc = {"a/b": [{"c~d": 7}]}
        self.assertEqual(resolve_pointer(doc, "/a~1b/0/c~0d"), 7)
        self.assertEqual(resolve_pointer(doc, ""), doc)

    def test_traverse_missing_member_and_scalar_errors(self):
        with self.assertRaises(PointerError):
            resolve_pointer({"a": 1}, "/b")
        with self.assertRaises(PointerError):
            resolve_pointer({"a": 1}, "/a/b")

    def test_traverse_does_not_mutate_input(self):
        doc = {"a": [1, {"b": 2}]}
        snapshot = copy.deepcopy(doc)
        resolve_pointer(doc, "/a/1/b")
        self.assertEqual(doc, snapshot)


class OperationTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_list_insert_and_append(self):
        doc = {"l": [1, 3]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/1", "value": 2}]), {"l": [1, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/-", "value": 4}]), {"l": [1, 3, 4]})

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove_member_and_element(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/0"}]), {"l": [2, 3]})

    def test_remove_missing_target_errors(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_root_errors(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_replace_existing_value(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 9}]), {"a": 9})

    def test_replace_missing_target_errors(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 9}])

    def test_move_member(self):
        self.assertEqual(
            apply_patch({"a": {"x": 1}, "b": {}}, [{"op": "move", "from": "/a/x", "path": "/b/y"}]),
            {"a": {}, "b": {"y": 1}},
        )

    def test_move_to_same_path_is_noop(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_prefix_into_own_descendant_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_copy_deep_copies_value(self):
        doc = {"a": {"x": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        result["b"]["x"].append(2)
        self.assertEqual(result["a"]["x"], [1])

    def test_copy_missing_source_errors(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/zz", "path": "/b"}])

    def test_test_op_success_passes(self):
        self.assertEqual(apply_patch({"a": [1, {"b": "x"}]}, [{"op": "test", "path": "/a", "value": [1, {"b": "x"}]}]), {"a": [1, {"b": "x"}]})

    def test_test_op_failure_raises(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_op_distinguishes_bool_from_int(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])

    def test_patch_does_not_mutate_inputs(self):
        doc = {"a": [1, 2], "b": {"c": 3}}
        patch = [
            {"op": "add", "path": "/a/-", "value": {"new": True}},
            {"op": "move", "from": "/b/c", "path": "/d"},
            {"op": "copy", "from": "/a", "path": "/e"},
        ]
        doc_before, patch_before = copy.deepcopy(doc), copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        self.assertEqual(doc, doc_before)
        self.assertEqual(patch, patch_before)
        self.assertEqual(result["d"], 3)


class AtomicRollbackTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "l": [1]}
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/l/-", "value": 2},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(PatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, {"a": 1, "l": [1]})

    def test_failed_later_op_rolls_back_all(self):
        doc = {"a": {"b": 1}}
        patch = [
            {"op": "move", "from": "/a/b", "path": "/c"},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(PatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, {"a": {"b": 1}})


class EdgeErrorTests(unittest.TestCase):
    def test_array_index_leading_zero_rejected(self):
        with self.assertRaises(PointerError):
            resolve_pointer({"l": [1, 2]}, "/l/01")

    def test_array_index_non_numeric_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/x", "value": 0}])

    def test_array_index_out_of_range_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/2", "value": 0}])
        with self.assertRaises(PatchError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/1"}])

    def test_dash_index_invalid_for_remove_and_read(self):
        with self.assertRaises(PatchError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/-"}])
        with self.assertRaises(PointerError):
            resolve_pointer({"l": [1]}, "/l/-")

    def test_missing_parent_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": {}}, [{"op": "add", "path": "/x/y", "value": 1}])

    def test_unknown_op_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a", "value": 1}])

    def test_missing_value_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a"}])

    def test_missing_from_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "copy", "path": "/b"}])

    def test_patch_must_be_list(self):
        with self.assertRaises(PatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})  # type: ignore[arg-type]

    def test_invalid_pointer_in_operation_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "a", "value": 2}])

    def test_error_message_names_operation_index(self):
        with self.assertRaises(PatchError) as ctx:
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 2}, {"op": "remove", "path": "/nope"}])
        self.assertIn("operation 1", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
