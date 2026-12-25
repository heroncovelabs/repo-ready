import copy
import unittest

from repo_ready.json_patch_engine_d25o5_061 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_escapes_are_decoded_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/c~0d/~01"), ["a/b", "c~d", "~1"])

    def test_empty_token_is_allowed(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("//x"), ["", "x"])

    def test_missing_leading_slash_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_invalid_tilde_escape_rejected(self) -> None:
        for pointer in ("/a~", "/a~2", "/~"):
            with self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_non_string_pointer_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_pointer(None)

    def test_resolve_through_dicts_and_lists(self) -> None:
        doc = {"a/b": [10, {"c~d": "deep"}]}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/c~0d"), "deep")
        self.assertEqual(resolve_pointer(doc, ""), doc)

    def test_resolve_missing_member_or_index(self) -> None:
        doc = {"a": [1, 2]}
        for pointer in ("/b", "/a/2", "/a/01", "/a/-", "/a/x", "/a/0/z"):
            with self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class TestAdd(unittest.TestCase):
    def test_add_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_insert_into_list_at_index(self) -> None:
        result = apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}])
        self.assertEqual(result, [1, 2, 3])

    def test_append_with_dash(self) -> None:
        result = apply_patch([1], [{"op": "add", "path": "/-", "value": 2}])
        self.assertEqual(result, [1, 2])

    def test_index_equal_to_length_is_allowed(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [5]}]), [5])

    def test_add_nested_value_is_copied(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/k", "value": value}])
        result["k"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})

    def test_missing_parent_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_index_past_end_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 1}])

    def test_leading_zero_index_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "add", "path": "/01", "value": 1}])

    def test_negative_index_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/-1", "value": 1}])


class TestRemove(unittest.TestCase):
    def test_remove_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_member_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_dash_index_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_remove_whole_document_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class TestReplace(unittest.TestCase):
    def test_replace_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"})

    def test_replace_list_element(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 9}]), [9, 2])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": None}]), None)

    def test_replace_missing_member_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_replace_out_of_range_index_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 1}])


class TestMoveAndCopy(unittest.TestCase):
    def test_move_member(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"b": 1})

    def test_move_list_element(self) -> None:
        result = apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/2"}])
        self.assertEqual(result, [2, 3, 1])

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_into_own_descendant_rejected(self) -> None:
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/c"}])
        self.assertEqual(doc, {"a": {"b": 1}})

    def test_move_missing_source_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])

    def test_move_root_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "", "path": "/b"}])

    def test_copy_member_creates_independent_value(self) -> None:
        result = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        result["b"].append(2)
        self.assertEqual(result, {"a": [1], "b": [1, 2]})

    def test_copy_missing_source_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])


class TestTest(unittest.TestCase):
    def test_passing_test_leaves_document_unchanged(self) -> None:
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "x"}]}]), doc)

    def test_failing_test_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_booleans_are_not_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_integer_and_float_compare_equal(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})

    def test_null_test(self) -> None:
        self.assertEqual(apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": None}]), {"a": None})


class TestAtomicRollback(unittest.TestCase):
    def test_failed_test_op_discards_earlier_ops(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, original)

    def test_failed_move_does_not_partially_apply(self) -> None:
        doc = {"a": {"x": 1}}
        patch = [
            {"op": "replace", "path": "/a/x", "value": 5},
            {"op": "move", "from": "/a", "path": "/a/y"},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, {"a": {"x": 1}})

    def test_successful_patch_does_not_touch_input(self) -> None:
        doc = {"a": [1]}
        patch = [{"op": "add", "path": "/a/-", "value": 2}]
        result = apply_patch(doc, patch)
        self.assertEqual(result, {"a": [1, 2]})
        self.assertEqual(doc, {"a": [1]})
        self.assertEqual(patch, [{"op": "add", "path": "/a/-", "value": 2}])


class TestPatchValidation(unittest.TestCase):
    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(TypeError):
            apply_patch({}, {"op": "add"})

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)

    def test_unknown_operation_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "upsert", "path": "/a", "value": 1}])

    def test_missing_op_or_path_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"path": "/a", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "value": 1}])

    def test_missing_value_rejected(self) -> None:
        for op in ("add", "replace", "test"):
            with self.assertRaises(JsonPatchError):
                apply_patch({"a": 1}, [{"op": op, "path": "/a"}])

    def test_missing_parent_rejected_for_every_target_operation(self) -> None:
        doc = {"a": 1}
        cases = [
            {"op": "remove", "path": "/x/y"},
            {"op": "replace", "path": "/x/y", "value": 1},
            {"op": "copy", "from": "/a", "path": "/x/y"},
            {"op": "move", "from": "/a", "path": "/x/y"},
        ]
        for operation in cases:
            with self.subTest(operation=operation):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [operation])
        self.assertEqual(doc, {"a": 1})

    def test_missing_from_rejected(self) -> None:
        for op in ("move", "copy"):
            with self.assertRaises(JsonPatchError):
                apply_patch({"a": 1}, [{"op": op, "path": "/b"}])

    def test_operation_must_be_object(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])


if __name__ == "__main__":
    unittest.main()
