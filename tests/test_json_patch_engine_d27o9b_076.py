import copy
import unittest

from repo_ready.json_patch_engine_d27o9b_076 import (
    JsonPatchError,
    JsonPointerError,
    PatchTestFailed,
    apply_patch,
    escape_token,
    json_equal,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class TestPointerEscaping(unittest.TestCase):
    def test_unescape_tilde_one_to_slash(self) -> None:
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_unescape_tilde_zero_to_tilde(self) -> None:
        self.assertEqual(unescape_token("a~0b"), "a~b")

    def test_unescape_order_is_single_pass(self) -> None:
        # "~01" must decode to "~1", not to "/".
        self.assertEqual(unescape_token("~01"), "~1")

    def test_lone_tilde_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            unescape_token("a~2")

    def test_trailing_tilde_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            unescape_token("a~")

    def test_escape_round_trip(self) -> None:
        raw = "x/y~z"
        self.assertEqual(unescape_token(escape_token(raw)), raw)

    def test_parse_pointer_root_is_empty(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_parse_pointer_requires_leading_slash(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_parse_pointer_requires_string(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer(None)  # type: ignore[arg-type]


class TestTraversal(unittest.TestCase):
    def test_resolve_dict_and_list(self) -> None:
        doc = {"a": [{"b": 1}, {"c~d": 2, "e/f": 3}]}
        self.assertEqual(resolve_pointer(doc, "/a/0/b"), 1)
        self.assertEqual(resolve_pointer(doc, "/a/1/c~0d"), 2)
        self.assertEqual(resolve_pointer(doc, "/a/1/e~1f"), 3)

    def test_resolve_root(self) -> None:
        doc = {"x": 1}
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_missing_key_errors(self) -> None:
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/b")

    def test_resolve_traverse_scalar_errors(self) -> None:
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/a/b")

    def test_resolve_leading_zero_index_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": [1, 2]}, "/a/01")

    def test_resolve_dash_index_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": [1, 2]}, "/a/-")

    def test_resolve_index_out_of_range_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": [1, 2]}, "/a/2")


class TestImmutability(unittest.TestCase):
    def test_input_document_and_patch_not_mutated(self) -> None:
        doc = {"a": {"b": [1, 2]}, "c": 3}
        patch = [
            {"op": "add", "path": "/a/b/-", "value": {"new": True}},
            {"op": "remove", "path": "/c"},
            {"op": "copy", "from": "/a", "path": "/d"},
        ]
        doc_before = copy.deepcopy(doc)
        patch_before = copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        self.assertEqual(doc, doc_before)
        self.assertEqual(patch, patch_before)
        self.assertEqual(result["d"], {"b": [1, 2, {"new": True}]})

    def test_added_value_is_not_aliased_to_patch(self) -> None:
        value = {"k": [1]}
        patch = [{"op": "add", "path": "/x", "value": value}]
        result = apply_patch({}, patch)
        result["x"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class TestAddOperation(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": 1}]), {"a": 1})

    def test_add_array_insert_middle(self) -> None:
        result = apply_patch({"a": [1, 3]}, [{"op": "add", "path": "/a/1", "value": 2}])
        self.assertEqual(result, {"a": [1, 2, 3]})

    def test_add_array_append_with_dash(self) -> None:
        result = apply_patch({"a": [1]}, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(result, {"a": [1, 2]})

    def test_add_array_at_length_index(self) -> None:
        result = apply_patch({"a": [1]}, [{"op": "add", "path": "/a/1", "value": 2}])
        self.assertEqual(result, {"a": [1, 2]})

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"x": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_rejects_index_past_end(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1]}, [{"op": "add", "path": "/a/2", "value": 2}])

    def test_add_rejects_negative_index(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1]}, [{"op": "add", "path": "/a/-1", "value": 2}])

    def test_add_rejects_non_numeric_index(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1]}, [{"op": "add", "path": "/a/x", "value": 2}])

    def test_add_rejects_missing_parent(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_requires_value(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])


class TestRemoveOperation(unittest.TestCase):
    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self) -> None:
        self.assertEqual(apply_patch({"a": [1, 2, 3]}, [{"op": "remove", "path": "/a/1"}]), {"a": [1, 3]})

    def test_remove_missing_key_errors(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])

    def test_remove_index_out_of_range_errors(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1]}, [{"op": "remove", "path": "/a/1"}])

    def test_remove_root_errors(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class TestReplaceOperation(unittest.TestCase):
    def test_replace_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_array_element(self) -> None:
        self.assertEqual(apply_patch({"a": [1, 2]}, [{"op": "replace", "path": "/a/0", "value": 9}]), {"a": [9, 2]})

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_replace_missing_key_errors(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_out_of_range_index_errors(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1]}, [{"op": "replace", "path": "/a/1", "value": 1}])

    def test_replace_dash_errors(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1]}, [{"op": "replace", "path": "/a/-", "value": 1}])


class TestMoveOperation(unittest.TestCase):
    def test_move_object_member(self) -> None:
        result = apply_patch({"a": {"x": 1}, "b": {}}, [{"op": "move", "from": "/a/x", "path": "/b/y"}])
        self.assertEqual(result, {"a": {}, "b": {"y": 1}})

    def test_move_within_array(self) -> None:
        result = apply_patch({"a": [1, 2, 3]}, [{"op": "move", "from": "/a/0", "path": "/a/2"}])
        self.assertEqual(result, {"a": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        doc = {"a": [1, 2]}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a/0", "path": "/a/0"}]), doc)

    def test_move_prefix_into_own_descendant_rejected(self) -> None:
        doc = {"a": {"b": {"c": 1}}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/x"}])

    def test_move_root_into_descendant_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "", "path": "/a"}])

    def test_move_missing_source_errors(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "move", "from": "/nope", "path": "/x"}])

    def test_move_requires_from(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "path": "/x"}])


class TestCopyOperation(unittest.TestCase):
    def test_copy_member(self) -> None:
        result = apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a/x", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": [1]})

    def test_copy_is_deep(self) -> None:
        result = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        result["b"].append(2)
        self.assertEqual(result["a"], [1])

    def test_copy_missing_source_errors(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])

    def test_copy_missing_parent_errors(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/x/y"}])

    def test_copy_requires_from(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "copy", "path": "/b"}])


class TestTestOperation(unittest.TestCase):
    def test_test_passes_on_equal_value(self) -> None:
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "x"}]}]), doc)

    def test_test_fails_on_different_value(self) -> None:
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_bool_is_not_number(self) -> None:
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])

    def test_json_equal_int_float(self) -> None:
        self.assertTrue(json_equal(1, 1.0))

    def test_test_missing_path_errors(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_requires_value(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a"}])


class TestAtomicRollback(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 100},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 999},
        ]
        with self.assertRaises(PatchTestFailed):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_failed_later_op_raises_and_returns_nothing(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "remove", "path": "/missing"},
            ])
        self.assertEqual(doc, {"a": 1})

    def test_successful_patch_applies_all_ops(self) -> None:
        result = apply_patch({"a": 1}, [
            {"op": "test", "path": "/a", "value": 1},
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/b", "value": 3},
        ])
        self.assertEqual(result, {"a": 2, "b": 3})


class TestEdgeErrors(unittest.TestCase):
    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})  # type: ignore[arg-type]

    def test_operation_must_be_object(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])  # type: ignore[list-item]

    def test_unknown_op_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])

    def test_missing_op_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"path": "/a"}])

    def test_missing_path_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "value": 1}])

    def test_non_string_path_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": 5, "value": 1}])

    def test_pointer_without_leading_slash_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "a", "value": 2}])

    def test_bad_escape_in_path_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a~": 1}, [{"op": "remove", "path": "/a~"}])

    def test_escaped_key_addressing(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}])
        self.assertEqual(result, {"a/b~c": 1})


if __name__ == "__main__":
    unittest.main()
