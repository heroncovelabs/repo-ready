import copy
import unittest

from repo_ready.json_patch_engine_d26o8b_125 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_tokens_are_unescaped_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/"), ["a/b", "m~n", ""])

    def test_tilde_one_before_tilde_zero(self) -> None:
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_pointer_must_start_with_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_invalid_escape_rejected(self) -> None:
        for bad in ("/a~2", "/a~", "/~"):
            with self.assertRaises(JsonPatchError):
                parse_pointer(bad)

    def test_non_string_pointer_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer(None)  # type: ignore[arg-type]

    def test_resolve_dict_and_list(self) -> None:
        doc = {"a/b": [10, {"c": "x"}], "m~n": 1}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/c"), "x")
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 1)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_missing_and_bad_index(self) -> None:
        doc = {"l": [1, 2]}
        for bad in ("/missing", "/l/2", "/l/-", "/l/01", "/l/x", "/l/1/deeper"):
            with self.assertRaises(JsonPatchError):
                resolve_pointer(doc, bad)


class TestAddRemoveReplace(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_overwrites_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 5}]), {"a": 5})

    def test_add_array_insert_and_append(self) -> None:
        doc = {"l": [1, 3]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/1", "value": 2}]), {"l": [1, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/-", "value": 4}]), {"l": [1, 3, 4]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/2", "value": 9}]), {"l": [1, 3, 9]})

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_missing_parent_rejected(self) -> None:
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.assertEqual(ctx.exception.op_index, 0)

    def test_add_array_index_out_of_range_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/2", "value": 1}])

    def test_remove_object_member_and_array_element(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/0"}]), {"l": [2, 3]})

    def test_remove_missing_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": []}, [{"op": "remove", "path": "/l/0"}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/-"}])

    def test_remove_whole_document_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_replace_member_element_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/1", "value": 7}]), {"l": [1, 7]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_replace_missing_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/1", "value": 1}])


class TestMoveCopyTest(unittest.TestCase):
    def test_move_member(self) -> None:
        doc = {"a": {"x": 1}, "b": {}}
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a/x", "path": "/b/y"}]),
            {"a": {}, "b": {"y": 1}},
        )

    def test_move_array_element(self) -> None:
        self.assertEqual(
            apply_patch({"l": [1, 2, 3]}, [{"op": "move", "from": "/l/0", "path": "/l/2"}]),
            {"l": [2, 3, 1]},
        )

    def test_move_into_own_descendant_rejected(self) -> None:
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertEqual(ctx.exception.op_index, 0)
        self.assertEqual(doc, {"a": {"b": 1}})

    def test_move_prefix_similar_name_is_allowed(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}]),
            {"ab": 1},
        )

    def test_move_missing_source_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])

    def test_copy_member_is_deep(self) -> None:
        doc = {"a": {"x": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})

    def test_copy_missing_source_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])

    def test_test_op_passes_and_returns_document(self) -> None:
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(
            apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "x"}]}]),
            doc,
        )

    def test_test_op_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_test_op_numeric_equality(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})

    def test_test_op_missing_path_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self) -> None:
        doc = {"a": 1, "l": [1]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "replace", "path": "/l/0", "value": 9},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.op_index, 2)
        self.assertEqual(doc, original)

    def test_failure_in_middle_reports_index(self) -> None:
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1}, {"op": "remove", "path": "/zz"}])
        self.assertEqual(ctx.exception.op_index, 1)

    def test_input_patch_and_document_not_mutated_on_success(self) -> None:
        doc = {"a": {"b": [1]}}
        patch = [
            {"op": "add", "path": "/a/b/-", "value": {"c": 2}},
            {"op": "copy", "from": "/a", "path": "/d"},
        ]
        patch_copy = copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        self.assertEqual(doc, {"a": {"b": [1]}})
        self.assertEqual(patch, patch_copy)
        self.assertEqual(result, {"a": {"b": [1, {"c": 2}]}, "d": {"b": [1, {"c": 2}]}})

    def test_added_value_is_copied_from_patch(self) -> None:
        value = {"k": [1]}
        patch = [{"op": "add", "path": "/v", "value": value}]
        result = apply_patch({}, patch)
        result["v"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class TestErrors(unittest.TestCase):
    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})  # type: ignore[arg-type]

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)

    def test_operation_must_be_object(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_unknown_or_missing_op(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "merge", "path": "", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"path": "", "value": 1}])

    def test_missing_path_member(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove"}])

    def test_missing_value_member(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_member(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "path": "/b"}])

    def test_from_must_be_string(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "copy", "from": 1, "path": "/b"}])

    def test_leading_zero_and_negative_indices_rejected(self) -> None:
        for bad in ("/l/01", "/l/-1", "/l/+1", "/l/ 0"):
            with self.assertRaises(JsonPatchError):
                apply_patch({"l": [1, 2]}, [{"op": "replace", "path": bad, "value": 0}])

    def test_scalar_parent_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])


if __name__ == "__main__":
    unittest.main()
