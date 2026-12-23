import copy
import unittest

from repo_ready.json_patch_engine_m23_c07 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_root_pointer_is_empty(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_rejects_invalid_escape_and_missing_slash(self) -> None:
        for pointer in ("/a~2", "/a~", "a/b"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    parse_pointer(pointer)

    def test_resolves_escaped_keys_and_array_items(self) -> None:
        doc = {"a/b": [10, {"m~n": 7}], "": 1}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/m~0n"), 7)
        self.assertEqual(resolve_pointer(doc, "/"), 1)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_rejects_non_canonical_indices(self) -> None:
        for pointer in ("/a/01", "/a/-1", "/a/x", "/a/2", "/a/-"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    resolve_pointer({"a": [1, 2]}, pointer)


class TestOperations(unittest.TestCase):
    def test_add_to_object_array_and_end(self) -> None:
        doc = {"list": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/name", "value": "x"},
                {"op": "add", "path": "/list/1", "value": 2},
                {"op": "add", "path": "/list/-", "value": 4},
                {"op": "add", "path": "/list/4", "value": 5},
            ],
        )
        self.assertEqual(result, {"list": [1, 2, 3, 4, 5], "name": "x"})
        self.assertEqual(doc, {"list": [1, 3]})

    def test_add_replaces_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2, 3]},
            [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/0"}],
        )
        self.assertEqual(result, {"b": [2, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2]},
            [{"op": "replace", "path": "/a", "value": 9}, {"op": "replace", "path": "/b/1", "value": 8}],
        )
        self.assertEqual(result, {"a": 9, "b": [1, 8]})

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"x": 1}, "b": [1, 2, 3]},
            [{"op": "move", "from": "/a/x", "path": "/y"}, {"op": "move", "from": "/b/0", "path": "/b/-"}],
        )
        self.assertEqual(result, {"a": {}, "y": 1, "b": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})

    def test_test_passes_and_distinguishes_bool_from_number(self) -> None:
        doc = {"a": [1, {"b": 2.0}], "t": True}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": 2}]}]), doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/t", "value": 1}])

    def test_add_value_is_not_shared_with_patch(self) -> None:
        value = {"k": []}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["k"].append(1)
        self.assertEqual(value, {"k": []})


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [
                    {"op": "replace", "path": "/a", "value": 2},
                    {"op": "add", "path": "/list/-", "value": 3},
                    {"op": "remove", "path": "/list/0"},
                    {"op": "test", "path": "/a", "value": 1},
                ],
            )
        self.assertEqual(doc, snapshot)

    def test_failure_error_names_operation_index(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "operation 1"):
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1}, {"op": "remove", "path": "/b"}])


class TestErrors(unittest.TestCase):
    def assertPatchFails(self, doc: object, patch: list) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/3", "value": 0}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/01", "value": 0}])
        self.assertPatchFails(doc, [{"op": "remove", "path": "/a/2"}])
        self.assertPatchFails(doc, [{"op": "remove", "path": "/a/-"}])
        self.assertPatchFails(doc, [{"op": "replace", "path": "/a/-1", "value": 0}])

    def test_missing_parent_or_target(self) -> None:
        doc = {"a": {"b": 1}}
        self.assertPatchFails(doc, [{"op": "add", "path": "/x/y", "value": 0}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/b/c", "value": 0}])
        self.assertPatchFails(doc, [{"op": "replace", "path": "/a/c", "value": 0}])
        self.assertPatchFails(doc, [{"op": "copy", "from": "/nope", "path": "/c"}])
        self.assertPatchFails(doc, [{"op": "test", "path": "/nope", "value": None}])

    def test_move_into_own_descendant(self) -> None:
        self.assertPatchFails({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_to_sibling_with_shared_name_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_malformed_operations(self) -> None:
        self.assertPatchFails({}, [{"op": "frobnicate", "path": "/a"}])
        self.assertPatchFails({}, [{"op": "add", "path": "/a"}])
        self.assertPatchFails({}, [{"op": "move", "path": "/a"}])
        self.assertPatchFails({}, [{"path": "/a"}])
        self.assertPatchFails({}, ["add"])
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": ""}])
        self.assertPatchFails({}, [{"op": "add", "path": "a", "value": 1}])


if __name__ == "__main__":
    unittest.main()
