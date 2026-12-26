import copy
import unittest

from repo_ready.json_patch_engine_d25o6b_113 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class ParsePointerTest(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_one_and_tilde_zero(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/c~0d"), ["a/b", "c~d"])

    def test_tilde_one_decoded_before_tilde_zero(self) -> None:
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_empty_token_is_valid_key(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("//a"), ["", "a"])

    def test_missing_leading_slash_is_error(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_lone_tilde_is_error(self) -> None:
        for pointer in ("/a~", "/a~2", "/~"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    parse_pointer(pointer)

    def test_non_string_pointer_is_error(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer(None)  # type: ignore[arg-type]


class ResolvePointerTest(unittest.TestCase):
    def test_traverses_dicts_and_lists(self) -> None:
        doc = {"a": [{"b": 1}, {"c~d": [5, 6]}]}
        self.assertEqual(resolve_pointer(doc, "/a/0/b"), 1)
        self.assertEqual(resolve_pointer(doc, "/a/1/c~0d/1"), 6)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_index_validation(self) -> None:
        doc = {"a": [1, 2]}
        for pointer in ("/a/2", "/a/-", "/a/01", "/a/+1", "/a/x", "/a/ 0"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    resolve_pointer(doc, pointer)

    def test_missing_key_and_scalar_traversal_are_errors(self) -> None:
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/b")
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/a/b")


class AddTest(unittest.TestCase):
    def test_add_dict_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_replaces_existing_dict_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_list_element_at_index_and_end(self) -> None:
        doc = {"l": [1, 3]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/1", "value": 2}]), {"l": [1, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/2", "value": 4}]), {"l": [1, 3, 4]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/-", "value": 4}]), {"l": [1, 3, 4]})

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_invalid_array_index_is_error(self) -> None:
        for path in ("/l/3", "/l/-1", "/l/01", "/l/x"):
            with self.subTest(path=path):
                with self.assertRaises(JsonPointerError):
                    apply_patch({"l": [1, 2]}, [{"op": "add", "path": path, "value": 0}])

    def test_add_missing_parent_is_error(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_under_scalar_parent_is_error(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])


class RemoveTest(unittest.TestCase):
    def test_remove_dict_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element(self) -> None:
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/1"}]), {"l": [1, 3]})

    def test_remove_missing_is_error(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/1"}])

    def test_remove_root_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTest(unittest.TestCase):
    def test_replace_dict_and_list_members(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/0", "value": 7}]), {"l": [7, 2]})

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_replace_missing_is_error(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 2}])
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/1", "value": 2}])


class MoveTest(unittest.TestCase):
    def test_move_dict_member(self) -> None:
        doc = {"a": {"x": 1}, "b": {}}
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a/x", "path": "/b/y"}]),
            {"a": {}, "b": {"y": 1}},
        )

    def test_move_list_element(self) -> None:
        self.assertEqual(
            apply_patch({"l": [1, 2, 3]}, [{"op": "move", "from": "/l/0", "path": "/l/-"}]),
            {"l": [2, 3, 1]},
        )

    def test_move_into_own_descendant_is_error(self) -> None:
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/c"}])

    def test_move_onto_same_path_is_noop(self) -> None:
        doc = {"a": {"b": 1}}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_move_missing_source_is_error(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/b", "path": "/c"}])

    def test_move_root_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "", "path": "/c"}])


class CopyTest(unittest.TestCase):
    def test_copy_is_deep(self) -> None:
        doc = {"a": {"x": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})

    def test_copy_missing_source_is_error(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/b", "path": "/c"}])


class TestOpTest(unittest.TestCase):
    def test_test_passes_on_equal_value(self) -> None:
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "x"}]}]), doc)

    def test_test_fails_on_different_value(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_test_missing_path_is_error(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/b", "value": 1}])


class AtomicRollbackTest(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self) -> None:
        doc = {"a": 1, "l": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/l/0"},
            {"op": "test", "path": "/a", "value": 999},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("patch operation 2", str(ctx.exception))
        self.assertEqual(doc, snapshot)

    def test_failure_in_middle_leaves_input_unchanged(self) -> None:
        doc = {"a": {"b": [1]}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/c"}, {"op": "remove", "path": "/zz"}])
        self.assertEqual(doc, snapshot)

    def test_input_document_and_patch_are_not_mutated_on_success(self) -> None:
        doc = {"a": [1]}
        patch = [{"op": "add", "path": "/a/-", "value": {"k": [2]}}, {"op": "add", "path": "/b", "value": 0}]
        patch_snapshot = copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        self.assertEqual(result, {"a": [1, {"k": [2]}], "b": 0})
        self.assertEqual(doc, {"a": [1]})
        self.assertEqual(patch, patch_snapshot)
        result["a"][1]["k"].append(3)
        self.assertEqual(patch, patch_snapshot)


class PatchValidationTest(unittest.TestCase):
    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})  # type: ignore[arg-type]

    def test_operation_must_be_object(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])  # type: ignore[list-item]

    def test_unknown_operation_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "upsert", "path": "", "value": 1}])

    def test_missing_path_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove"}])

    def test_missing_value_is_error(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op):
                with self.assertRaises(JsonPatchError):
                    apply_patch({"a": 1}, [{"op": op, "path": "/a"}])

    def test_missing_from_is_error(self) -> None:
        for op in ("move", "copy"):
            with self.subTest(op=op):
                with self.assertRaises(JsonPatchError):
                    apply_patch({"a": 1}, [{"op": op, "path": "/b"}])

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)


if __name__ == "__main__":
    unittest.main()
