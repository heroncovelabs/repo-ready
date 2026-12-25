import copy
import unittest

from repo_ready.json_patch_engine_d25o3_013 import PatchError, apply_patch, json_equal, parse_pointer


class TestPointer(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_escapes_are_unescaped_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/~0/~01"), ["a/b", "~", "~1"])

    def test_missing_leading_slash_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            parse_pointer("a/b")

    def test_invalid_escape_is_rejected(self) -> None:
        for pointer in ("/a~2", "/a~", "/~"):
            with self.assertRaises(PatchError):
                parse_pointer(pointer)

    def test_non_string_pointer_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_pointer(None)


class TestAdd(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_list_element_at_index_and_end(self) -> None:
        doc = {"l": [1, 2, 3]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/1", "value": 9}]), {"l": [1, 9, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/3", "value": 9}]), {"l": [1, 2, 3, 9]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/-", "value": 9}]), {"l": [1, 2, 3, 9]})

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_missing_parent_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_index_out_of_range_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/2", "value": 1}])

    def test_add_into_scalar_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])


class TestRemove(unittest.TestCase):
    def test_remove_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element(self) -> None:
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/0"}]), {"l": [2, 3]})

    def test_remove_missing_member_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_root_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class TestReplace(unittest.TestCase):
    def test_replace_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"})

    def test_replace_list_element(self) -> None:
        self.assertEqual(apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/1", "value": 5}]), {"l": [1, 5]})

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 7}]), 7)

    def test_replace_missing_member_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_replace_list_end_token_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/-", "value": 1}])


class TestMoveCopy(unittest.TestCase):
    def test_move_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": {"x": 1}, "b": 2}, [{"op": "move", "from": "/a/x", "path": "/b"}]),
            {"a": {}, "b": 1},
        )

    def test_move_list_element(self) -> None:
        self.assertEqual(
            apply_patch({"l": [1, 2, 3]}, [{"op": "move", "from": "/l/0", "path": "/l/-"}]),
            {"l": [2, 3, 1]},
        )

    def test_move_into_own_descendant_fails(self) -> None:
        doc = {"a": {"b": {}}}
        with self.assertRaises(PatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_onto_itself_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_missing_source_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/z", "path": "/b"}])

    def test_copy_member_is_independent(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": [1], "b": [1]})
        result["b"].append(2)
        self.assertEqual(result["a"], [1])

    def test_copy_missing_source_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "copy", "from": "/z", "path": "/b"}])


class TestTest(unittest.TestCase):
    def test_test_passes_on_equal_value(self) -> None:
        self.assertEqual(apply_patch({"a": [1, {"b": None}]}, [{"op": "test", "path": "/a", "value": [1, {"b": None}]}]), {"a": [1, {"b": None}]})

    def test_test_fails_on_different_value(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": "1"}])

    def test_test_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_missing_path_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])


class TestAtomicRollback(unittest.TestCase):
    def test_failed_test_op_leaves_input_unchanged(self) -> None:
        doc = {"a": 1, "l": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/l/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(PatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, snapshot)

    def test_input_patch_values_are_not_aliased(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})

    def test_successful_patch_does_not_mutate_input(self) -> None:
        doc = {"a": {"b": [1, 2]}}
        snapshot = copy.deepcopy(doc)
        apply_patch(doc, [{"op": "replace", "path": "/a/b/0", "value": 5}])
        self.assertEqual(doc, snapshot)


class TestEscapingAndErrors(unittest.TestCase):
    def test_escaped_member_names(self) -> None:
        doc = {"a/b": 1, "c~d": 2}
        result = apply_patch(doc, [{"op": "replace", "path": "/a~1b", "value": 10}, {"op": "replace", "path": "/c~0d", "value": 20}])
        self.assertEqual(result, {"a/b": 10, "c~d": 20})

    def test_nested_traversal_through_lists_and_dicts(self) -> None:
        doc = {"a": [{"b/c": {"~d": 1}}]}
        result = apply_patch(doc, [{"op": "replace", "path": "/a/0/b~1c/~0d", "value": 2}])
        self.assertEqual(result, {"a": [{"b/c": {"~d": 2}}]})
        self.assertEqual(doc, {"a": [{"b/c": {"~d": 1}}]})

    def test_leading_zero_index_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"l": [1, 2]}, [{"op": "remove", "path": "/l/01"}])

    def test_non_numeric_index_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"l": [1, 2]}, [{"op": "remove", "path": "/l/x"}])

    def test_unknown_operation_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "explode", "path": "/a"}])

    def test_missing_value_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "copy", "path": "/a"}])

    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})

    def test_operation_must_be_object(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, ["add"])

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)


class TestJsonEqual(unittest.TestCase):
    def test_numbers_compare_by_value(self) -> None:
        self.assertTrue(json_equal(1, 1.0))
        self.assertFalse(json_equal(1, 2))

    def test_array_order_matters(self) -> None:
        self.assertFalse(json_equal([1, 2], [2, 1]))

    def test_object_key_sets_must_match(self) -> None:
        self.assertFalse(json_equal({"a": 1}, {"a": 1, "b": 2}))


if __name__ == "__main__":
    unittest.main()
