import copy
import unittest

from repo_ready.json_patch_engine_m23_c07 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class TestPointer(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescape_order(self) -> None:
        self.assertEqual(unescape_token("~01"), "~1")
        self.assertEqual(unescape_token("a~1b"), "a/b")
        self.assertEqual(unescape_token("a~0b"), "a~b")

    def test_invalid_escape_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            unescape_token("a~2")
        with self.assertRaises(JsonPointerError):
            unescape_token("trailing~")

    def test_missing_leading_slash_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_non_string_pointer_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer(None)  # type: ignore[arg-type]

    def test_resolve_dict_and_list(self) -> None:
        doc = {"a/b": {"~k": [10, {"x": 1}]}}
        self.assertEqual(resolve_pointer(doc, "/a~1b/~0k/1/x"), 1)
        self.assertEqual(resolve_pointer(doc, "/a~1b/~0k/0"), 10)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_errors(self) -> None:
        doc = {"l": [1, 2]}
        for pointer in ("/missing", "/l/2", "/l/-", "/l/01", "/l/-1", "/l/x/y"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add_member_and_element(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
                         {"a": 1, "b": 2})
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]),
                         [1, 2, 3])
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]),
                         [1, 2])
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]),
                         [1, 2])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]),
                         [1])

    def test_remove(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]),
                         {"b": 2})
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]),
                         [1, 3])

    def test_remove_root_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_replace(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]),
                         {"a": 5})
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 9}]),
                         [9, 2])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 0}]),
                         0)

    def test_replace_missing_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 5}])

    def test_move(self) -> None:
        self.assertEqual(
            apply_patch({"a": {"x": 1}, "b": []},
                        [{"op": "move", "from": "/a/x", "path": "/b/0"}]),
            {"a": {}, "b": [1]})

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "move", "from": "/0", "path": "/0"}]),
                         [1, 2])

    def test_move_into_own_descendant_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {"b": 1}},
                        [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "", "path": "/x"}])

    def test_copy_is_deep(self) -> None:
        doc = {"a": {"x": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"},
                                   {"op": "add", "path": "/b/x/-", "value": 2}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1, 2]}})

    def test_test_op_success(self) -> None:
        doc = {"a": [1, {"b": None}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": None}]}]),
                         doc)

    def test_test_op_distinguishes_bool_and_int(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_op_numbers_equal_across_int_float(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]),
                         {"a": 1})


class TestAtomicityAndInput(unittest.TestCase):
    def test_failed_test_rolls_back_earlier_ops(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 999},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, before)

    def test_input_never_mutated_on_success(self) -> None:
        doc = {"a": {"b": [1, 2]}}
        before = copy.deepcopy(doc)
        result = apply_patch(doc, [
            {"op": "add", "path": "/a/b/-", "value": {"c": 3}},
            {"op": "move", "from": "/a/b/0", "path": "/z"},
        ])
        self.assertEqual(result, {"a": {"b": [2, {"c": 3}]}, "z": 1})
        self.assertEqual(doc, before)

    def test_patch_value_not_aliased_into_result(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class TestEdgeErrors(unittest.TestCase):
    def assert_fails(self, doc, op) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [op])

    def test_missing_parent(self) -> None:
        self.assert_fails({}, {"op": "add", "path": "/a/b", "value": 1})

    def test_array_index_errors(self) -> None:
        doc = [1, 2]
        self.assert_fails(doc, {"op": "add", "path": "/5", "value": 1})
        self.assert_fails(doc, {"op": "add", "path": "/-1", "value": 1})
        self.assert_fails(doc, {"op": "add", "path": "/01", "value": 1})
        self.assert_fails(doc, {"op": "add", "path": "/-/x", "value": 1})
        self.assert_fails(doc, {"op": "remove", "path": "/-"})
        self.assert_fails(doc, {"op": "replace", "path": "/2", "value": 1})
        self.assert_fails(doc, {"op": "remove", "path": "/x"})

    def test_traverse_scalar_rejected(self) -> None:
        self.assert_fails({"a": 1}, {"op": "add", "path": "/a/b", "value": 1})

    def test_add_missing_value(self) -> None:
        self.assert_fails({}, {"op": "add", "path": "/a"})

    def test_move_and_copy_missing_from(self) -> None:
        self.assert_fails({"a": 1}, {"op": "move", "path": "/b"})
        self.assert_fails({"a": 1}, {"op": "copy", "from": 3, "path": "/b"})
        self.assert_fails({"a": 1}, {"op": "copy", "from": "/nope", "path": "/b"})

    def test_unknown_operation(self) -> None:
        self.assert_fails({}, {"op": "increment", "path": "/a"})

    def test_malformed_operation_shapes(self) -> None:
        self.assert_fails({}, "add")
        self.assert_fails({}, {"path": "/a", "value": 1})
        self.assert_fails({}, {"op": "add", "path": 5, "value": 1})
        self.assert_fails({}, {"op": "add", "path": "a", "value": 1})

    def test_patch_must_be_list(self) -> None:
        for patch in ({"op": "add"}, None, "x"):
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError):
                    apply_patch({}, patch)  # type: ignore[arg-type]

    def test_pointer_error_is_patch_error(self) -> None:
        self.assertTrue(issubclass(JsonPointerError, JsonPatchError))
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a~9", "value": 1}])

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)


if __name__ == "__main__":
    unittest.main()
