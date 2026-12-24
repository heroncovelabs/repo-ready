import copy
import unittest

from repo_ready.json_patch_engine_m23_d07 import (
    JsonPatchError,
    JsonPatchTestFailed,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class PatchTestCase(unittest.TestCase):
    def apply(self, document: object, *operations: dict) -> object:
        """Apply ``operations`` and check that neither argument was mutated."""
        patch = list(operations)
        before = copy.deepcopy((document, patch))
        result = apply_patch(document, patch)
        self.assertEqual((document, patch), before)
        return result

    def assert_fails(
        self, document: object, *operations: object, error: type = JsonPatchError
    ) -> str:
        patch = list(operations)
        before = copy.deepcopy((document, patch))
        with self.assertRaises(error) as caught:
            apply_patch(document, patch)
        self.assertEqual((document, patch), before)
        return str(caught.exception)


class TestPointer(PatchTestCase):
    def test_unescaping(self) -> None:
        self.assertEqual(unescape_token("a~1b~0c"), "a/b~c")
        self.assertEqual(unescape_token("~01"), "~1")
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b//m~0n"), ["a/b", "", "m~n"])

    def test_traversal(self) -> None:
        document = {"a/b": [{"m~n": 1}], "": 2, "-": 3}
        self.assertEqual(resolve_pointer(document, "/a~1b/0/m~0n"), 1)
        self.assertEqual(resolve_pointer(document, "/"), 2)
        self.assertEqual(resolve_pointer(document, "/-"), 3)
        self.assertEqual(resolve_pointer(document, ""), document)

    def test_resolved_value_is_a_copy(self) -> None:
        document = {"a": [1]}
        resolve_pointer(document, "/a").append(2)
        self.assertEqual(document, {"a": [1]})

    def test_malformed_pointers(self) -> None:
        for pointer in ("a", "/~", "/~2", "/a~", None, 1):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_unresolvable_pointers(self) -> None:
        document = {"list": [1, 2], "text": "abc"}
        pointers = ["/nope", "/text/0", "/nope/child"]
        for token in ("-", "2", "-1", "01", "+1", "1.0", " 1", "", "\u0661", "9" * 5000):
            pointers.append(f"/list/{token}")
        for pointer in pointers:
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(document, pointer)


class TestOperations(PatchTestCase):
    def test_add(self) -> None:
        result = self.apply(
            {"a": [1, 3]},
            {"op": "add", "path": "/a/1", "value": 2},
            {"op": "add", "path": "/a/3", "value": 4},
            {"op": "add", "path": "/a/-", "value": 5},
            {"op": "add", "path": "/b~1c", "value": None},
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4, 5], "b/c": None})

    def test_add_replaces_member_and_root(self) -> None:
        self.assertEqual(self.apply({"a": 1}, {"op": "add", "path": "/a", "value": 2}), {"a": 2})
        self.assertEqual(self.apply({"a": 1}, {"op": "add", "path": "", "value": [1]}), [1])

    def test_remove(self) -> None:
        result = self.apply(
            {"a": [1, 2], "b": 3},
            {"op": "remove", "path": "/a/0"},
            {"op": "remove", "path": "/b"},
        )
        self.assertEqual(result, {"a": [2]})

    def test_replace(self) -> None:
        result = self.apply(
            {"a": [1, 2]},
            {"op": "replace", "path": "/a/1", "value": 9},
            {"op": "replace", "path": "/a/0", "value": 8},
        )
        self.assertEqual(result, {"a": [8, 9]})
        self.assertEqual(self.apply({}, {"op": "replace", "path": "", "value": 7}), 7)

    def test_move(self) -> None:
        result = self.apply(
            {"a": {"x": 1}, "l": [1, 2, 3]},
            {"op": "move", "from": "/a/x", "path": "/y"},
            {"op": "move", "from": "/l/0", "path": "/l/-"},
        )
        self.assertEqual(result, {"a": {}, "l": [2, 3, 1], "y": 1})

    def test_move_to_same_location_or_ancestor(self) -> None:
        document = {"a": {"b": 1}}
        for pointer in ("", "/a"):
            operation = {"op": "move", "from": pointer, "path": pointer}
            self.assertEqual(self.apply(document, operation), document)
        operation = {"op": "move", "from": "/a/b", "path": "/a"}
        self.assertEqual(self.apply(document, operation), {"a": 1})

    def test_move_to_sibling_with_common_string_prefix(self) -> None:
        operation = {"op": "move", "from": "/a", "path": "/ab"}
        self.assertEqual(self.apply({"a": 1}, operation), {"ab": 1})

    def test_copy_is_independent(self) -> None:
        result = self.apply(
            {"a": {"b": []}},
            {"op": "copy", "from": "/a", "path": "/c"},
            {"op": "add", "path": "/c/b/-", "value": 1},
        )
        self.assertEqual(result, {"a": {"b": []}, "c": {"b": [1]}})

    def test_copy_into_own_descendant(self) -> None:
        operation = {"op": "copy", "from": "/a", "path": "/a/self"}
        self.assertEqual(self.apply({"a": {}}, operation), {"a": {"self": {}}})

    def test_shared_input_containers_are_separated(self) -> None:
        shared: list = []
        result = self.apply({"a": shared, "b": shared}, {"op": "add", "path": "/a/-", "value": 1})
        self.assertEqual(result, {"a": [1], "b": []})

    def test_patch_values_are_not_shared(self) -> None:
        result = self.apply(
            {},
            {"op": "add", "path": "/a", "value": []},
            {"op": "add", "path": "/a/-", "value": 1},
        )
        self.assertEqual(result, {"a": [1]})

    def test_test_success(self) -> None:
        document = {"a": [1, {"b": None, "c": True}]}
        operation = {"op": "test", "path": "/a", "value": [1.0, {"c": True, "b": None}]}
        self.assertEqual(self.apply(document, operation), document)

    def test_test_failure(self) -> None:
        cases = [(1, True), (False, 0), ([1], [True]), ("1", 1), ([1, 2], [2, 1]), ({}, [])]
        for actual, expected in cases:
            with self.subTest(actual=actual, expected=expected):
                self.assert_fails(
                    {"a": actual},
                    {"op": "test", "path": "/a", "value": expected},
                    error=JsonPatchTestFailed,
                )


class TestErrors(PatchTestCase):
    def test_rollback_after_failed_test(self) -> None:
        message = self.assert_fails(
            {"a": [1], "b": {"c": 2}},
            {"op": "add", "path": "/a/-", "value": 2},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
            error=JsonPatchTestFailed,
        )
        self.assertTrue(message.startswith("operation 2: "), message)

    def test_move_into_descendant(self) -> None:
        for source, path in (("/a", "/a/b/c"), ("", "/a"), ("/l/0", "/l/0/x")):
            with self.subTest(source=source, path=path):
                message = self.assert_fails(
                    {"a": {"b": {}}, "l": [{}, {}]},
                    {"op": "move", "from": source, "path": path},
                )
                self.assertIn("descendant", message)

    def test_invalid_locations(self) -> None:
        document = {"l": [1], "s": "x"}
        operations = [
            {"op": "add", "path": "/l/2", "value": 0},
            {"op": "add", "path": "/l/01", "value": 0},
            {"op": "add", "path": "/missing/child", "value": 0},
            {"op": "add", "path": "/s/0", "value": 0},
            {"op": "remove", "path": "/l/-"},
            {"op": "remove", "path": "/l/1"},
            {"op": "remove", "path": "/missing"},
            {"op": "replace", "path": "/missing", "value": 0},
            {"op": "replace", "path": "/l/-", "value": 0},
            {"op": "test", "path": "/missing", "value": None},
            {"op": "move", "from": "/missing", "path": "/missing"},
            {"op": "copy", "from": "/l/-", "path": "/x"},
        ]
        for operation in operations:
            with self.subTest(operation=operation):
                self.assert_fails(document, operation, error=JsonPointerError)

    def test_malformed_operations(self) -> None:
        operations = [
            "add",
            {},
            {"op": "merge", "path": ""},
            {"op": [], "path": ""},
            {"op": "remove"},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": ""},
            {"op": "test", "path": ""},
            {"op": "move", "path": "/a"},
            {"op": "copy", "path": "/a"},
            {"op": "remove", "path": ""},
        ]
        for operation in operations:
            with self.subTest(operation=operation):
                self.assert_fails({}, operation)

    def test_patch_must_be_a_list(self) -> None:
        for patch in ({}, "[]", None):
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                apply_patch({}, patch)


if __name__ == "__main__":
    unittest.main()
