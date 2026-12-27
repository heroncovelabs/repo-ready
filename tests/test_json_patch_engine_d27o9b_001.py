import copy
import unittest

from repo_ready.json_patch_engine_d27o9b_001 import (
    JsonPatchError,
    PatchTestFailed,
    PointerError,
    apply_patch,
    escape_token,
    json_equal,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class TestPointer(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(resolve_pointer({"a": 1}, ""), {"a": 1})

    def test_unescape_tilde_one_is_slash(self) -> None:
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_unescape_tilde_zero_is_tilde(self) -> None:
        self.assertEqual(unescape_token("a~0b"), "a~b")

    def test_unescape_order_avoids_double_decoding(self) -> None:
        # "~01" must decode to "~1", not "/".
        self.assertEqual(unescape_token("~01"), "~1")

    def test_escape_round_trip(self) -> None:
        raw = "a/b~c~1/"
        self.assertEqual(unescape_token(escape_token(raw)), raw)

    def test_invalid_escape_rejected(self) -> None:
        with self.assertRaises(PointerError):
            unescape_token("a~2")
        with self.assertRaises(PointerError):
            unescape_token("trailing~")

    def test_pointer_must_start_with_slash(self) -> None:
        with self.assertRaises(PointerError):
            parse_pointer("a/b")

    def test_resolve_dict_and_list(self) -> None:
        doc = {"a/b": [10, {"c~d": "x"}]}
        self.assertEqual(resolve_pointer(doc, "/a~1b/0"), 10)
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/c~0d"), "x")

    def test_resolve_missing_key_raises(self) -> None:
        with self.assertRaises(PointerError):
            resolve_pointer({"a": 1}, "/b")

    def test_resolve_traverse_scalar_raises(self) -> None:
        with self.assertRaises(PointerError):
            resolve_pointer({"a": 1}, "/a/b")

    def test_resolve_does_not_mutate_input(self) -> None:
        doc = {"a": [1, 2]}
        before = copy.deepcopy(doc)
        resolve_pointer(doc, "/a/0")
        self.assertEqual(doc, before)


class TestOperations(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_list_insert_at_index(self) -> None:
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])

    def test_add_list_append_with_dash(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_key_raises(self) -> None:
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_root_raises(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_replace_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_list_element(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 7}]), [7, 2])

    def test_replace_missing_key_raises(self) -> None:
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_move_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1, "b": {}}, [{"op": "move", "from": "/a", "path": "/b/c"}]),
            {"b": {"c": 1}},
        )

    def test_move_list_element(self) -> None:
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/-"}]),
            [2, 3, 1],
        )

    def test_move_same_location_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}]),
            {"a": [1], "b": [1]},
        )

    def test_copy_is_deep(self) -> None:
        result = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}, {"op": "add", "path": "/b/-", "value": 2}])
        self.assertEqual(result, {"a": [1], "b": [1, 2]})

    def test_copy_missing_source_raises(self) -> None:
        with self.assertRaises(PointerError):
            apply_patch({}, [{"op": "copy", "from": "/x", "path": "/y"}])

    def test_test_success_passes(self) -> None:
        doc = {"a": [1, {"b": True}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": True}]), doc)

    def test_test_failure_raises(self) -> None:
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_bool_is_not_number(self) -> None:
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])

    def test_test_object_key_order_ignored(self) -> None:
        self.assertTrue(json_equal({"a": 1, "b": 2}, {"b": 2, "a": 1}))
        self.assertFalse(json_equal([1, 2], [2, 1]))


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/a"},
            {"op": "test", "path": "/b", "value": 999},
        ]
        with self.assertRaises(PatchTestFailed):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_failed_later_op_leaves_input_unchanged(self) -> None:
        doc = {"a": [1, 2]}
        before = copy.deepcopy(doc)
        with self.assertRaises(PointerError):
            apply_patch(doc, [{"op": "replace", "path": "/a/0", "value": 5}, {"op": "remove", "path": "/nope"}])
        self.assertEqual(doc, before)

    def test_success_does_not_mutate_input(self) -> None:
        doc = {"a": [1]}
        before = copy.deepcopy(doc)
        result = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}, {"op": "add", "path": "/c", "value": {"x": 1}}])
        self.assertEqual(result, {"a": [1, 2], "c": {"x": 1}})
        self.assertEqual(doc, before)

    def test_added_value_is_not_aliased(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class TestIndexValidation(unittest.TestCase):
    def test_leading_zero_index_rejected(self) -> None:
        with self.assertRaises(PointerError):
            resolve_pointer([1, 2], "/01")

    def test_negative_or_non_numeric_index_rejected(self) -> None:
        for path in ("/-1", "/a", "/+1", "/ 1"):
            with self.subTest(path=path), self.assertRaises(PointerError):
                apply_patch([1], [{"op": "replace", "path": path, "value": 0}])

    def test_index_out_of_range_rejected(self) -> None:
        with self.assertRaises(PointerError):
            apply_patch([1, 2], [{"op": "add", "path": "/3", "value": 0}])
        with self.assertRaises(PointerError):
            apply_patch([1, 2], [{"op": "remove", "path": "/2"}])

    def test_dash_not_valid_for_traversal_or_replace(self) -> None:
        with self.assertRaises(PointerError):
            resolve_pointer([1], "/-")
        with self.assertRaises(PointerError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 0}])
        with self.assertRaises(PointerError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])


class TestStructureValidation(unittest.TestCase):
    def test_missing_parent_add_rejected(self) -> None:
        with self.assertRaises(PointerError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_missing_parent_move_rejected(self) -> None:
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/x/y"}])

    def test_missing_parent_copy_rejected(self) -> None:
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/x/y"}])

    def test_move_prefix_into_own_descendant_rejected(self) -> None:
        doc = {"a": {"b": 1}}
        before = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertEqual(doc, before)

    def test_move_list_into_own_descendant_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [[1]]}, [{"op": "move", "from": "/a", "path": "/a/0/x"}])

    def test_move_sibling_with_shared_prefix_is_allowed(self) -> None:
        self.assertEqual(
            apply_patch({"ab": 1, "x": {}}, [{"op": "move", "from": "/ab", "path": "/x/ab"}]),
            {"x": {"ab": 1}},
        )


class TestEdgeErrors(unittest.TestCase):
    def test_unknown_op_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "merge", "path": "/a", "value": 1}])

    def test_missing_op_field_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"path": "/a", "value": 1}])

    def test_missing_path_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "value": 1}])

    def test_missing_value_rejected(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op), self.assertRaises(JsonPatchError):
                apply_patch({"a": 1}, [{"op": op, "path": "/a"}])

    def test_missing_from_rejected(self) -> None:
        for op in ("move", "copy"):
            with self.subTest(op=op), self.assertRaises(JsonPatchError):
                apply_patch({"a": 1}, [{"op": op, "path": "/b"}])

    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})

    def test_operation_must_be_object(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_pointer_must_be_string(self) -> None:
        with self.assertRaises(PointerError):
            apply_patch({}, [{"op": "add", "path": 3, "value": 1}])

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)


if __name__ == "__main__":
    unittest.main()
