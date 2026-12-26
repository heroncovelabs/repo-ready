import copy
import unittest

from repo_ready.json_patch_engine_d25o6b_049 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    escape_token,
    json_equal,
    parse_pointer,
    unescape_token,
)


class PointerTests(unittest.TestCase):
    def test_unescape_tilde1_is_slash(self) -> None:
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_unescape_tilde0_is_tilde(self) -> None:
        self.assertEqual(unescape_token("a~0b"), "a~b")

    def test_unescape_order_tilde01_is_tilde1(self) -> None:
        # "~01" must decode to "~1", not "/".
        self.assertEqual(unescape_token("~01"), "~1")

    def test_invalid_escape_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            unescape_token("a~2b")

    def test_dangling_tilde_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            unescape_token("a~")

    def test_escape_roundtrip(self) -> None:
        raw = "a/b~c"
        self.assertEqual(escape_token(raw), "a~1b~0c")
        self.assertEqual(unescape_token(escape_token(raw)), raw)

    def test_parse_pointer_root_and_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0/c~1d"), ["a", "0", "c/d"])

    def test_pointer_must_start_with_slash(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_traverse_dict_and_list(self) -> None:
        doc = {"a/b": [{"x~y": 1}]}
        out = apply_patch(doc, [{"op": "replace", "path": "/a~1b/0/x~0y", "value": 2}])
        self.assertEqual(out, {"a/b": [{"x~y": 2}]})

    def test_input_document_not_mutated(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": {"new": [1]}},
            {"op": "replace", "path": "/a/1/b", "value": 9},
        ]
        patch_snapshot = copy.deepcopy(patch)
        apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)
        self.assertEqual(patch, patch_snapshot)

    def test_inserted_value_is_not_aliased(self) -> None:
        value = {"k": [1]}
        out = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        out["v"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class OperationTests(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": 1}]), {"a": 1})

    def test_add_overwrites_existing_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2}
        )

    def test_add_array_insert_middle(self) -> None:
        out = apply_patch({"l": [1, 3]}, [{"op": "add", "path": "/l/1", "value": 2}])
        self.assertEqual(out, {"l": [1, 2, 3]})

    def test_add_array_append_with_dash(self) -> None:
        out = apply_patch({"l": [1]}, [{"op": "add", "path": "/l/-", "value": 2}])
        self.assertEqual(out, {"l": [1, 2]})

    def test_add_array_at_length_index(self) -> None:
        out = apply_patch({"l": [1]}, [{"op": "add", "path": "/l/1", "value": 2}])
        self.assertEqual(out, {"l": [1, 2]})

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self) -> None:
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/1"}]), {"l": [1, 3]})

    def test_remove_root_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_remove_missing_member_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])

    def test_replace_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"}
        )

    def test_replace_requires_existing_member(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_array_element(self) -> None:
        out = apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/0", "value": 5}])
        self.assertEqual(out, {"l": [5, 2]})

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)

    def test_move_object_member(self) -> None:
        out = apply_patch({"a": {"x": 1}}, [{"op": "move", "from": "/a/x", "path": "/b"}])
        self.assertEqual(out, {"a": {}, "b": 1})

    def test_move_array_element(self) -> None:
        out = apply_patch({"l": [1, 2, 3]}, [{"op": "move", "from": "/l/0", "path": "/l/-"}])
        self.assertEqual(out, {"l": [2, 3, 1]})

    def test_move_onto_itself_is_noop(self) -> None:
        doc = {"a": [1]}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_move_missing_source_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])

    def test_copy_object_member_is_deep(self) -> None:
        out = apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(out, {"a": {"x": [1]}, "b": {"x": [1]}})
        out["b"]["x"].append(2)
        self.assertEqual(out["a"], {"x": [1]})

    def test_copy_array_element(self) -> None:
        out = apply_patch({"l": [1, 2]}, [{"op": "copy", "from": "/l/1", "path": "/l/0"}])
        self.assertEqual(out, {"l": [2, 1, 2]})

    def test_copy_missing_source_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])

    def test_test_success_leaves_document(self) -> None:
        doc = {"a": [1, {"b": None}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": None}]}]), doc)

    def test_test_failure_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_distinguishes_bool_from_int(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])

    def test_json_equal_nested(self) -> None:
        self.assertTrue(json_equal({"a": [1, 2.0]}, {"a": [1.0, 2]}))
        self.assertFalse(json_equal({"a": [1]}, {"a": [1, 2]}))
        self.assertFalse(json_equal({"a": 1}, {"b": 1}))


class AtomicityTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self) -> None:
        doc = {"a": 1, "l": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 99},
            {"op": "add", "path": "/l/-", "value": 3},
            {"op": "remove", "path": "/l/0"},
            {"op": "test", "path": "/a", "value": 1},  # fails: a is 99 by now
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failed_later_op_returns_no_partial_result(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "remove", "path": "/missing"},
            ])
        self.assertEqual(doc, {"a": 1})


class ValidationTests(unittest.TestCase):
    def test_array_index_leading_zero_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/01", "value": 0}])

    def test_array_index_negative_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/-1", "value": 0}])

    def test_array_index_non_numeric_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/x", "value": 0}])

    def test_array_index_out_of_bounds_add_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/2", "value": 0}])

    def test_array_index_out_of_bounds_remove_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/1"}])

    def test_dash_rejected_for_remove_and_replace(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/-"}])
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/-", "value": 0}])

    def test_missing_parent_rejected_for_add(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_missing_parent_rejected_for_copy_target(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/x/y"}])

    def test_traverse_scalar_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_move_into_own_descendant_rejected(self) -> None:
        doc = {"a": {"b": {}}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_move_prefix_lookalike_is_allowed(self) -> None:
        # "/ab" is not a descendant of "/a".
        out = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(out, {"ab": 1})

    def test_unsupported_op_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "increment", "path": "/a"}])

    def test_missing_value_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "path": "/a"}])

    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})

    def test_operation_must_be_object(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_invalid_pointer_in_op_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "a", "value": 2}])


if __name__ == "__main__":
    unittest.main()
