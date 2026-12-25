import copy
import unittest

from repo_ready.json_patch_engine_d25o3_188 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_tokens_and_escapes(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/"), ["a/b", "m~n", ""])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_invalid_tilde_escape(self) -> None:
        for pointer in ("/a~", "/a~2", "/~"):
            with self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_non_string_pointer(self) -> None:
        with self.assertRaises(TypeError):
            parse_pointer(None)  # type: ignore[arg-type]


class TestResolvePointer(unittest.TestCase):
    def setUp(self) -> None:
        self.doc = {"a/b": {"m~n": [10, {"x": True}]}, "": 0}

    def test_resolves_escaped_keys(self) -> None:
        self.assertEqual(resolve_pointer(self.doc, "/a~1b/m~0n/0"), 10)
        self.assertEqual(resolve_pointer(self.doc, "/a~1b/m~0n/1/x"), True)
        self.assertEqual(resolve_pointer(self.doc, "/"), 0)
        self.assertIs(resolve_pointer(self.doc, ""), self.doc)

    def test_missing_member(self) -> None:
        with self.assertRaises(JsonPointerError):
            resolve_pointer(self.doc, "/nope")

    def test_array_index_errors(self) -> None:
        doc = {"l": [1, 2]}
        for pointer in ("/l/2", "/l/-", "/l/01", "/l/x", "/l/-1"):
            with self.assertRaises(JsonPointerError, msg=pointer):
                resolve_pointer(doc, pointer)

    def test_traverse_scalar(self) -> None:
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/a/b")

    def test_traversal_does_not_mutate_input(self) -> None:
        doc = {"a": {"b": [1, {"c": 2}]}}
        original = copy.deepcopy(doc)
        self.assertEqual(resolve_pointer(doc, "/a/b/1/c"), 2)
        self.assertEqual(doc, original)


class TestAdd(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_overwrites_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 5}]), {"a": 5})

    def test_add_inserts_into_array(self) -> None:
        doc = {"l": [1, 2, 3]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/1", "value": 9}]), {"l": [1, 9, 2, 3]})

    def test_add_appends_with_dash(self) -> None:
        self.assertEqual(apply_patch({"l": [1]}, [{"op": "add", "path": "/l/-", "value": 2}]), {"l": [1, 2]})

    def test_add_at_array_length_is_allowed(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_whole_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [7]}]), [7])

    def test_add_past_array_end_fails(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/2", "value": 0}])

    def test_add_missing_parent_fails(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 0}])

    def test_add_into_scalar_fails(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 0}])

    def test_add_non_numeric_index_fails(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": []}, [{"op": "add", "path": "/l/a", "value": 0}])

    def test_add_requires_value(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])


class TestRemove(unittest.TestCase):
    def test_remove_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self) -> None:
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/0"}]), {"l": [2, 3]})

    def test_remove_missing_fails(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_out_of_range_fails(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/1"}])

    def test_remove_whole_document_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class TestReplace(unittest.TestCase):
    def test_replace_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"})

    def test_replace_array_element_overwrites(self) -> None:
        self.assertEqual(apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/0", "value": 9}]), {"l": [9, 2]})

    def test_replace_whole_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)

    def test_replace_missing_fails(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_replace_array_end_fails(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/1", "value": 1}])


class TestMoveAndCopy(unittest.TestCase):
    def test_move_member(self) -> None:
        doc = {"a": {"x": 1}, "b": 2}
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a/x", "path": "/b"}]),
            {"a": {}, "b": 1},
        )

    def test_move_within_array(self) -> None:
        self.assertEqual(
            apply_patch({"l": [1, 2, 3]}, [{"op": "move", "from": "/l/0", "path": "/l/2"}]),
            {"l": [2, 3, 1]},
        )

    def test_move_into_own_descendant_fails(self) -> None:
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_missing_source_fails(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])

    def test_move_requires_from(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "path": "/b"}])

    def test_copy_member_is_independent(self) -> None:
        doc = {"a": {"x": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})

    def test_copy_missing_source_fails(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])


class TestTest(unittest.TestCase):
    def test_passing_test_keeps_document(self) -> None:
        self.assertEqual(
            apply_patch({"a": [1, {"b": 2}]}, [{"op": "test", "path": "/a", "value": [1, {"b": 2}]}]),
            {"a": [1, {"b": 2}]},
        )

    def test_object_order_is_irrelevant(self) -> None:
        apply_patch({"a": {"x": 1, "y": 2}}, [{"op": "test", "path": "/a", "value": {"y": 2, "x": 1}}])

    def test_boolean_is_not_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_integer_and_float_are_equal(self) -> None:
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}])

    def test_failed_test_raises(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])


class TestAtomicRollback(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self) -> None:
        doc = {"a": 1, "l": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/l/0"},
            {"op": "test", "path": "/a", "value": 999},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, original)

    def test_failed_later_op_leaves_input_untouched(self) -> None:
        doc = {"l": [{"x": 1}]}
        original = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "replace", "path": "/l/0/x", "value": 2}, {"op": "remove", "path": "/zz"}])
        self.assertEqual(doc, original)

    def test_input_never_mutated_on_success(self) -> None:
        doc = {"a": {"b": [1]}}
        patch = [{"op": "add", "path": "/a/b/-", "value": 2}]
        patch_copy = copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        self.assertEqual(result, {"a": {"b": [1, 2]}})
        self.assertEqual(doc, {"a": {"b": [1]}})
        self.assertEqual(patch, patch_copy)


class TestPatchValidation(unittest.TestCase):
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
            apply_patch({}, ["add"])  # type: ignore[list-item]

    def test_unknown_operation(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "merge", "path": "/a"}])

    def test_path_must_be_string(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": 1}])

    def test_from_must_be_string(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": None, "path": "/a"}])


if __name__ == "__main__":
    unittest.main()
