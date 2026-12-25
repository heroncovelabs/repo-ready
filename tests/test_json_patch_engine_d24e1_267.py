import copy
import unittest

from repo_ready.json_patch_engine_d24e1_267 import (
    JsonPatchError,
    JsonPatchTestError,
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

    def test_tilde_zero_one_order(self) -> None:
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_empty_token_is_valid(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_rejects_invalid_escape(self) -> None:
        for bad in ("/a~", "/a~2", "/~"):
            with self.subTest(pointer=bad):
                with self.assertRaises(JsonPointerError):
                    parse_pointer(bad)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer(None)  # type: ignore[arg-type]


class ResolvePointerTest(unittest.TestCase):
    def test_traverses_dicts_and_lists(self) -> None:
        doc = {"a": [{"b": 1}, {"b": 2}]}
        self.assertEqual(resolve_pointer(doc, "/a/1/b"), 2)

    def test_root_returns_document(self) -> None:
        doc = {"a": 1}
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_missing_member_raises(self) -> None:
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/b")

    def test_traversal_into_scalar_raises(self) -> None:
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/a/b")

    def test_dash_does_not_resolve(self) -> None:
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": [1]}, "/a/-")


class AddTest(unittest.TestCase):
    def test_add_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
                         {"a": 1, "b": 2})

    def test_add_list_insert_middle(self) -> None:
        result = apply_patch({"a": [1, 3]}, [{"op": "add", "path": "/a/1", "value": 2}])
        self.assertEqual(result, {"a": [1, 2, 3]})

    def test_add_list_append_with_dash(self) -> None:
        result = apply_patch({"a": [1]}, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(result, {"a": [1, 2]})

    def test_add_list_at_length(self) -> None:
        result = apply_patch({"a": [1]}, [{"op": "add", "path": "/a/1", "value": 2}])
        self.assertEqual(result, {"a": [1, 2]})

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_escaped_key(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1}])
        self.assertEqual(result, {"a/b": 1})

    def test_add_missing_parent_raises(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_list_index_past_end_raises(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1]}, [{"op": "add", "path": "/a/2", "value": 1}])

    def test_add_invalid_index_raises(self) -> None:
        for bad in ("-1", "01", "x", "", " 0"):
            with self.subTest(index=bad):
                with self.assertRaises(JsonPointerError):
                    apply_patch({"a": [1]}, [{"op": "add", "path": "/a/" + bad, "value": 1}])

    def test_add_requires_value(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_add_into_scalar_raises(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])


class RemoveTest(unittest.TestCase):
    def test_remove_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_item(self) -> None:
        self.assertEqual(apply_patch({"a": [1, 2, 3]}, [{"op": "remove", "path": "/a/1"}]),
                         {"a": [1, 3]})

    def test_remove_missing_member_raises(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_list_index_out_of_range_raises(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1]}, [{"op": "remove", "path": "/a/1"}])

    def test_remove_dash_raises(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1]}, [{"op": "remove", "path": "/a/-"}])

    def test_remove_root_raises(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTest(unittest.TestCase):
    def test_replace_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]),
                         {"a": 5})

    def test_replace_list_item(self) -> None:
        self.assertEqual(apply_patch({"a": [1, 2]}, [{"op": "replace", "path": "/a/0", "value": 9}]),
                         {"a": [9, 2]})

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_replace_missing_member_raises(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_replace_list_index_out_of_range_raises(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": [1]}, [{"op": "replace", "path": "/a/1", "value": 1}])

    def test_replace_requires_value(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a"}])


class MoveTest(unittest.TestCase):
    def test_move_member(self) -> None:
        result = apply_patch({"a": {"x": 1}, "b": {}}, [{"op": "move", "from": "/a/x", "path": "/b/y"}])
        self.assertEqual(result, {"a": {}, "b": {"y": 1}})

    def test_move_list_item(self) -> None:
        result = apply_patch({"a": [1, 2, 3]}, [{"op": "move", "from": "/a/0", "path": "/a/-"}])
        self.assertEqual(result, {"a": [2, 3, 1]})

    def test_move_onto_same_path_is_noop(self) -> None:
        doc = {"a": [1, 2]}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a/0", "path": "/a/0"}]), doc)

    def test_move_into_own_descendant_raises(self) -> None:
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPointerError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_prefix_string_is_not_descendant(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_move_missing_from_raises(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])

    def test_move_requires_from(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "path": "/b"}])

    def test_move_missing_parent_raises(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/x/y"}])


class CopyTest(unittest.TestCase):
    def test_copy_member(self) -> None:
        result = apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a/x", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": [1]})

    def test_copy_is_deep(self) -> None:
        result = apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})

    def test_copy_missing_from_raises(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])

    def test_copy_requires_from(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "path": "/b"}])


class TestOperationTest(unittest.TestCase):
    def test_test_passes(self) -> None:
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": "x"}]), doc)

    def test_test_fails(self) -> None:
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_distinguishes_bool_from_int(self) -> None:
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": [0]}, [{"op": "test", "path": "/a", "value": [False]}])

    def test_test_compares_objects_and_lists_strictly(self) -> None:
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": {"x": 1}}, [{"op": "test", "path": "/a", "value": {"x": 1, "y": 2}}])
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": [1]}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_missing_path_raises(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_requires_value(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a"}])


class AtomicityTest(unittest.TestCase):
    def test_failed_test_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(JsonPatchTestError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_later_failure_rolls_back_all(self) -> None:
        doc = {"a": {"x": 1}}
        with self.assertRaises(JsonPointerError):
            apply_patch(doc, [
                {"op": "move", "from": "/a/x", "path": "/y"},
                {"op": "remove", "path": "/missing"},
            ])
        self.assertEqual(doc, {"a": {"x": 1}})

    def test_input_document_and_patch_are_not_mutated(self) -> None:
        doc = {"a": [1]}
        patch = [
            {"op": "add", "path": "/b", "value": {"k": [1]}},
            {"op": "add", "path": "/b/k/-", "value": 2},
        ]
        patch_copy = copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        self.assertEqual(result, {"a": [1], "b": {"k": [1, 2]}})
        self.assertEqual(doc, {"a": [1]})
        self.assertEqual(patch, patch_copy)


class PatchShapeTest(unittest.TestCase):
    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)

    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})  # type: ignore[arg-type]

    def test_operation_must_be_object(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_unknown_operation_raises(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "merge", "path": "", "value": 1}])

    def test_missing_op_raises(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"path": "", "value": 1}])

    def test_missing_path_raises(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "value": 1}])


if __name__ == "__main__":
    unittest.main()
