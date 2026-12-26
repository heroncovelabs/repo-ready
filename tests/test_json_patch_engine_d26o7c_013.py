import copy
import unittest

from repo_ready.json_patch_engine_d26o7c_013 import (
    JsonPatchError,
    JsonPatchTestFailed,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class PatchTestCase(unittest.TestCase):
    def assert_patch(self, document: object, patch: list, expected: object) -> None:
        original = copy.deepcopy((document, patch))
        self.assertEqual(apply_patch(document, patch), expected)
        self.assertEqual((document, patch), original)

    def assert_fails(
        self, document: object, operation: object, error: type = JsonPatchError
    ) -> None:
        original = copy.deepcopy(document)
        with self.assertRaises(error):
            apply_patch(document, [operation])
        self.assertEqual(document, original)


class TestPointer(PatchTestCase):
    def test_unescaping(self) -> None:
        self.assertEqual(unescape_token("a~1b~0c"), "a/b~c")
        self.assertEqual(unescape_token("~01"), "~1")
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b//m~0n"), ["a/b", "", "m~n"])

    def test_traversal(self) -> None:
        document = {"a/b": [{"~": 5}], "": 0}
        self.assertEqual(resolve_pointer(document, "/a~1b/0/~0"), 5)
        self.assertEqual(resolve_pointer(document, "/"), 0)
        self.assertIs(resolve_pointer(document, ""), document)
        self.assertEqual(document, {"a/b": [{"~": 5}], "": 0})

    def test_malformed_pointers(self) -> None:
        for pointer in ("a", "/~", "/~2", "/a~", None, 1):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_unresolvable_pointers(self) -> None:
        document = {"list": [1, 2], "text": "abc"}
        pointers = (
            "/missing",
            "/list/2",
            "/list/-",
            "/list/01",
            "/list/-1",
            "/list/+1",
            "/list/1.0",
            "/list/ 1",
            "/list/\u0661",
            "/list/",
            "/list/" + "9" * 5000,
            "/text/0",
        )
        for pointer in pointers:
            with self.subTest(pointer=pointer[:20]), self.assertRaises(JsonPointerError):
                resolve_pointer(document, pointer)


class TestOperations(PatchTestCase):
    def test_add(self) -> None:
        self.assert_patch(
            {"a": [1, 3]},
            [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 5},
                {"op": "add", "path": "/a/3", "value": 4},
                {"op": "add", "path": "/b~1c", "value": None},
            ],
            {"a": [1, 2, 3, 4, 5], "b/c": None},
        )

    def test_add_and_replace_root(self) -> None:
        for op in ("add", "replace"):
            self.assert_patch({"a": 1}, [{"op": op, "path": "", "value": [1]}], [1])

    def test_remove(self) -> None:
        self.assert_patch(
            {"a": [1, 2], "b": 3},
            [{"op": "remove", "path": "/a/0"}, {"op": "remove", "path": "/b"}],
            {"a": [2]},
        )

    def test_replace(self) -> None:
        self.assert_patch(
            {"a": [1, 2], "b": 3},
            [
                {"op": "replace", "path": "/a/1", "value": 9},
                {"op": "replace", "path": "/b", "value": {}},
            ],
            {"a": [1, 9], "b": {}},
        )

    def test_move(self) -> None:
        self.assert_patch(
            {"a": {"x": 1}, "l": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/x", "path": "/y"},
                {"op": "move", "from": "/l/0", "path": "/l/2"},
            ],
            {"a": {}, "l": [2, 3, 1], "y": 1},
        )

    def test_move_to_same_location_and_to_ancestor(self) -> None:
        self.assert_patch({"a": 1}, [{"op": "move", "from": "", "path": ""}], {"a": 1})
        self.assert_patch({"a": {"b": 2}}, [{"op": "move", "from": "/a/b", "path": "/a"}], {"a": 2})

    def test_move_sibling_with_shared_text_prefix(self) -> None:
        self.assert_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}], {"ab": 1})

    def test_copy_is_independent(self) -> None:
        self.assert_patch(
            {"a": {"x": []}},
            [
                {"op": "copy", "from": "/a", "path": "/b"},
                {"op": "add", "path": "/b/x/-", "value": 1},
            ],
            {"a": {"x": []}, "b": {"x": [1]}},
        )

    def test_copy_into_own_descendant(self) -> None:
        self.assert_patch(
            {"a": 1}, [{"op": "copy", "from": "", "path": "/b"}], {"a": 1, "b": {"a": 1}}
        )

    def test_aliased_input_containers_are_separated(self) -> None:
        shared: list = []
        result = apply_patch(
            {"a": shared, "b": shared}, [{"op": "add", "path": "/a/-", "value": 1}]
        )
        self.assertEqual(result, {"a": [1], "b": []})
        self.assertEqual(shared, [])

    def test_patch_values_are_not_mutated(self) -> None:
        self.assert_patch(
            {},
            [
                {"op": "add", "path": "/a", "value": []},
                {"op": "add", "path": "/a/-", "value": 1},
            ],
            {"a": [1]},
        )

    def test_empty_patch_returns_copy(self) -> None:
        document = {"a": [1]}
        result = apply_patch(document, [])
        self.assertEqual(result, document)
        self.assertIsNot(result["a"], document["a"])

    def test_test_succeeds(self) -> None:
        document = {"a": [1, {"b": True, "c": None}]}
        self.assert_patch(
            document,
            [{"op": "test", "path": "/a", "value": [1.0, {"c": None, "b": True}]}],
            document,
        )

    def test_test_mismatches(self) -> None:
        cases = ((1, True), (0, False), (True, 1), ("1", 1), ([1], [1, 2]), ({"a": 1}, {}))
        for actual, expected in cases:
            with self.subTest(actual=actual, expected=expected):
                self.assert_fails(
                    {"v": actual},
                    {"op": "test", "path": "/v", "value": expected},
                    JsonPatchTestFailed,
                )


class TestFailures(PatchTestCase):
    def test_rollback_after_failed_test(self) -> None:
        document = {"a": [1], "b": 2}
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b"},
            {"op": "test", "path": "/a/0", "value": 100},
        ]
        with self.assertRaisesRegex(JsonPatchTestFailed, "operation 2"):
            apply_patch(document, patch)
        self.assertEqual(document, {"a": [1], "b": 2})

    def test_invalid_locations(self) -> None:
        document = {"a": [1], "n": 1}
        operations = (
            {"op": "add", "path": "/a/2", "value": 0},
            {"op": "add", "path": "/a/01", "value": 0},
            {"op": "add", "path": "/x/y", "value": 0},
            {"op": "add", "path": "/n/y", "value": 0},
            {"op": "remove", "path": "/a/-"},
            {"op": "remove", "path": "/missing"},
            {"op": "replace", "path": "/missing", "value": 0},
            {"op": "replace", "path": "/a/1", "value": 0},
            {"op": "move", "from": "/missing", "path": "/b"},
            {"op": "move", "from": "/missing", "path": "/missing"},
            {"op": "move", "from": "/n", "path": "/x/y"},
            {"op": "copy", "from": "/a/1", "path": "/b"},
            {"op": "test", "path": "/missing", "value": None},
        )
        for operation in operations:
            with self.subTest(operation=operation):
                self.assert_fails(document, operation, JsonPointerError)

    def test_move_into_descendant(self) -> None:
        document = {"a": {"b": {}}, "l": [{}, {}]}
        for source, path in (("/a", "/a/b/c"), ("", "/a"), ("/l/0", "/l/0/x")):
            with self.subTest(source=source):
                self.assert_fails(document, {"op": "move", "from": source, "path": path})

    def test_remove_root(self) -> None:
        self.assert_fails({"a": 1}, {"op": "remove", "path": ""})

    def test_malformed_operations(self) -> None:
        operations = (
            None,
            {},
            {"op": "merge", "path": ""},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": ""},
            {"op": "test", "path": ""},
            {"op": "move", "path": "/a"},
            {"op": "copy", "path": "/a"},
        )
        for operation in operations:
            with self.subTest(operation=operation):
                self.assert_fails({}, operation)

    def test_patch_must_be_a_list(self) -> None:
        for patch in (None, {}, "[]"):
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                apply_patch({}, patch)


if __name__ == "__main__":
    unittest.main()
