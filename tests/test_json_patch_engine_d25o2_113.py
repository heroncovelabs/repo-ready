import copy
import unittest

from repo_ready.json_patch_engine_d25o2_113 import (
    JsonPatchError,
    JsonPatchTestFailed,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestJsonPointer(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0/"), ["a", "0", ""])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a", "/a~2", "/a~", 5):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)  # type: ignore[arg-type]

    def test_resolves_through_dicts_and_lists(self) -> None:
        doc = {"a/b": [{"m~n": 7}], "": 1}
        self.assertEqual(resolve_pointer(doc, "/a~1b/0/m~0n"), 7)
        self.assertEqual(resolve_pointer(doc, "/"), 1)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_errors(self) -> None:
        doc = {"list": [1, 2], "n": 3}
        for pointer in ("/missing", "/list/2", "/list/-", "/list/01", "/list/x", "/n/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        patch = [
            {"op": "add", "path": "/a/1", "value": 2},
            {"op": "add", "path": "/a/-", "value": 4},
            {"op": "add", "path": "/a/4", "value": 5},
            {"op": "add", "path": "/b", "value": {"c": 1}},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": [1, 2, 3, 4, 5], "b": {"c": 1}})

    def test_add_replaces_root_and_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})

    def test_remove(self) -> None:
        doc = {"a": [1, 2, 3], "b": 1}
        patch = [{"op": "remove", "path": "/a/1"}, {"op": "remove", "path": "/b"}]
        self.assertEqual(apply_patch(doc, patch), {"a": [1, 3]})

    def test_replace(self) -> None:
        doc = {"a": [1, 2], "b": 1}
        patch = [
            {"op": "replace", "path": "/a/0", "value": 9},
            {"op": "replace", "path": "/b", "value": None},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": [9, 2], "b": None})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": 0}]), 0)

    def test_move(self) -> None:
        doc = {"a": {"x": 1}, "b": [1, 2, 3]}
        patch = [
            {"op": "move", "from": "/a/x", "path": "/y"},
            {"op": "move", "from": "/b/0", "path": "/b/2"},
            {"op": "move", "from": "/a", "path": "/a"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {}, "b": [2, 3, 1], "y": 1})

    def test_copy_is_independent(self) -> None:
        doc = {"a": {"x": [1]}}
        patch = [
            {"op": "copy", "from": "/a", "path": "/b"},
            {"op": "add", "path": "/b/x/-", "value": 2},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {"x": [1]}, "b": {"x": [1, 2]}})

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": 2.0}], "t": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": 2}]},
            {"op": "test", "path": "/t", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])


class TestAtomicity(unittest.TestCase):
    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_successful_patch_does_not_mutate_input(self) -> None:
        doc = {"a": [1], "v": {"k": 1}}
        original = copy.deepcopy(doc)
        value = {"nested": []}
        result = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": value}])
        self.assertEqual(doc, original)
        result["a"][1]["nested"].append(1)
        self.assertEqual(value, {"nested": []})


class TestEdgeErrors(unittest.TestCase):
    def assert_fails(self, doc: object, operation: dict, error: type = JsonPatchError) -> None:
        with self.assertRaises(error):
            apply_patch(doc, [operation])

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        self.assert_fails(doc, {"op": "add", "path": "/a/3", "value": 0}, JsonPointerError)
        self.assert_fails(doc, {"op": "add", "path": "/a/01", "value": 0}, JsonPointerError)
        self.assert_fails(doc, {"op": "add", "path": "/a/-1", "value": 0}, JsonPointerError)
        self.assert_fails(doc, {"op": "remove", "path": "/a/2"}, JsonPointerError)
        self.assert_fails(doc, {"op": "remove", "path": "/a/-"}, JsonPointerError)
        self.assert_fails(doc, {"op": "replace", "path": "/a/2", "value": 0}, JsonPointerError)

    def test_missing_parents_and_members(self) -> None:
        doc = {"a": {"b": 1}}
        self.assert_fails(doc, {"op": "add", "path": "/x/y", "value": 0}, JsonPointerError)
        self.assert_fails(doc, {"op": "add", "path": "/a/b/c", "value": 0}, JsonPointerError)
        self.assert_fails(doc, {"op": "remove", "path": "/a/missing"}, JsonPointerError)
        self.assert_fails(doc, {"op": "replace", "path": "/nope", "value": 0}, JsonPointerError)
        self.assert_fails(doc, {"op": "copy", "from": "/nope", "path": "/c"}, JsonPointerError)
        self.assert_fails(doc, {"op": "move", "from": "/nope", "path": "/c"}, JsonPointerError)
        self.assert_fails(doc, {"op": "remove", "path": ""}, JsonPointerError)

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_fails(doc, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assert_fails(doc, {"op": "move", "from": "", "path": "/a/x"})
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a/b", "path": "/ab"}]),
            {"a": {}, "ab": {}},
        )

    def test_malformed_operations(self) -> None:
        self.assert_fails({}, {"op": "frobnicate", "path": "/a"})
        self.assert_fails({}, {"path": "/a", "value": 1})
        self.assert_fails({}, {"op": "add", "value": 1})
        self.assert_fails({}, {"op": "add", "path": "/a"})
        self.assert_fails({}, {"op": "move", "path": "/a"})
        self.assert_fails({}, {"op": "add", "path": "a", "value": 1}, JsonPointerError)
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["not an operation"])  # type: ignore[list-item]
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})  # type: ignore[arg-type]

    def test_error_reports_operation_position(self) -> None:
        patch = [{"op": "test", "path": "", "value": {}}, {"op": "remove", "path": "/x"}]
        with self.assertRaisesRegex(JsonPointerError, r"^operation 1: "):
            apply_patch({}, patch)


if __name__ == "__main__":
    unittest.main()
