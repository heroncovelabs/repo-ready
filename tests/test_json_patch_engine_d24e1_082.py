import copy
import unittest

from repo_ready.json_patch_engine_d24e1_082 import (
    JsonPatchError,
    JsonPatchTestError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PatchTestCase(unittest.TestCase):
    def check(self, document: object, patch: list, expected: object) -> None:
        """Apply ``patch`` and verify the result and that inputs are unchanged."""
        original_document = copy.deepcopy(document)
        original_patch = copy.deepcopy(patch)
        self.assertEqual(apply_patch(document, patch), expected)
        self.assertEqual(document, original_document)
        self.assertEqual(patch, original_patch)

    def check_fails(
        self, document: object, patch: list, error: type = JsonPatchError
    ) -> None:
        original = copy.deepcopy(document)
        with self.assertRaises(error):
            apply_patch(document, patch)
        self.assertEqual(document, original)


class TestPointer(unittest.TestCase):
    def test_parse(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b/m~0n/0"), ["a/b", "m~n", "0"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_malformed(self) -> None:
        for pointer in ("a", "#/a", "/~", "/~2", "/a~", None, 1):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_resolve(self) -> None:
        document = {"a/b": [10, {"~": 2}], "": 0}
        self.assertEqual(resolve_pointer(document, "/a~1b/1/~0"), 2)
        self.assertEqual(resolve_pointer(document, "/"), 0)
        self.assertEqual(resolve_pointer(document, ""), document)

    def test_resolve_returns_copy(self) -> None:
        document = {"a": [1]}
        resolve_pointer(document, "/a").append(2)
        self.assertEqual(document, {"a": [1]})

    def test_resolve_errors(self) -> None:
        document = {"a": [1], "s": "text"}
        pointers = ("/x", "/a/1", "/a/-", "/a/01", "/a/-1", "/a/+0", "/a/1.0",
                    "/a/", "/a/\u0660", "/a/" + "9" * 5000, "/s/0")
        for pointer in pointers:
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(document, pointer)


class TestOperations(PatchTestCase):
    def test_add(self) -> None:
        self.check({"a": 1}, [{"op": "add", "path": "/b", "value": 2}], {"a": 1, "b": 2})
        self.check({"a": 1}, [{"op": "add", "path": "/a", "value": 2}], {"a": 2})
        self.check([1, 3], [{"op": "add", "path": "/1", "value": 2}], [1, 2, 3])
        self.check([1], [{"op": "add", "path": "/1", "value": 2}], [1, 2])
        self.check([1], [{"op": "add", "path": "/-", "value": 2}], [1, 2])
        self.check({"a": 1}, [{"op": "add", "path": "", "value": [0]}], [0])

    def test_remove(self) -> None:
        self.check({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}], {"b": 2})
        self.check([1, 2, 3], [{"op": "remove", "path": "/1"}], [1, 3])

    def test_replace(self) -> None:
        self.check({"a": 1}, [{"op": "replace", "path": "/a", "value": None}], {"a": None})
        self.check([1, 2], [{"op": "replace", "path": "/0", "value": 9}], [9, 2])
        self.check([1], [{"op": "replace", "path": "", "value": "x"}], "x")

    def test_move(self) -> None:
        self.check(
            {"a": {"b": 1}, "c": {}},
            [{"op": "move", "from": "/a/b", "path": "/c/d"}],
            {"a": {}, "c": {"d": 1}},
        )
        self.check([1, 2, 3], [{"op": "move", "from": "/0", "path": "/2"}], [2, 3, 1])
        self.check({"a": {"b": 1}}, [{"op": "move", "from": "/a/b", "path": "/a"}], {"a": 1})
        self.check({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}], {"a": 1})
        self.check({"a": 1}, [{"op": "move", "from": "", "path": ""}], {"a": 1})
        # "/ab" shares a string prefix with "/a" but is not its descendant.
        self.check({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}], {"ab": 1})

    def test_copy_is_independent(self) -> None:
        self.check(
            {"a": [1]},
            [
                {"op": "copy", "from": "/a", "path": "/b"},
                {"op": "add", "path": "/b/-", "value": 2},
            ],
            {"a": [1], "b": [1, 2]},
        )
        self.check([1], [{"op": "copy", "from": "", "path": "/-"}], [1, [1]])

    def test_test(self) -> None:
        document = {"a": [1, {"b": None}]}
        self.check(document, [{"op": "test", "path": "/a", "value": [1.0, {"b": None}]}], document)
        self.check(document, [{"op": "test", "path": "", "value": document}], document)

    def test_test_mismatches(self) -> None:
        cases = [
            (1, True), (0, False), (True, 1), (1, "1"), ([1, 2], [2, 1]),
            ([1], [1, 2]), ({"a": 1}, {"a": True}), ({}, []), (None, 0),
        ]
        for actual, expected in cases:
            with self.subTest(actual=actual, expected=expected):
                self.check_fails(
                    {"v": actual},
                    [{"op": "test", "path": "/v", "value": expected}],
                    JsonPatchTestError,
                )

    def test_escaped_paths(self) -> None:
        self.check(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "replace", "path": "/a~1b", "value": 3},
                {"op": "remove", "path": "/m~0n"},
            ],
            {"a/b": 3},
        )

    def test_later_operations_do_not_mutate_patch_values(self) -> None:
        self.check(
            {},
            [
                {"op": "add", "path": "/a", "value": []},
                {"op": "add", "path": "/a/-", "value": 1},
            ],
            {"a": [1]},
        )

    def test_shared_references_are_separated(self) -> None:
        shared: list = []
        result = apply_patch(
            {"a": shared, "b": shared}, [{"op": "add", "path": "/a/-", "value": 1}]
        )
        self.assertEqual(result, {"a": [1], "b": []})
        self.assertEqual(shared, [])

    def test_empty_patch_returns_copy(self) -> None:
        document = {"a": []}
        result = apply_patch(document, [])
        self.assertEqual(result, document)
        self.assertIsNot(result["a"], document["a"])


class TestFailures(PatchTestCase):
    def test_rollback_after_failed_test(self) -> None:
        self.check_fails(
            {"a": [1], "b": {"c": 2}},
            [
                {"op": "add", "path": "/a/-", "value": 2},
                {"op": "remove", "path": "/b/c"},
                {"op": "test", "path": "/a/0", "value": 99},
            ],
            JsonPatchTestError,
        )

    def test_rollback_after_move_to_missing_parent(self) -> None:
        self.check_fails(
            {"a": 1}, [{"op": "move", "from": "/a", "path": "/x/y"}], JsonPointerError
        )

    def test_error_names_operation_index(self) -> None:
        patch = [{"op": "add", "path": "/a", "value": 1}, {"op": "remove", "path": "/x"}]
        with self.assertRaisesRegex(JsonPointerError, "operation 1:"):
            apply_patch({}, patch)

    def test_invalid_targets(self) -> None:
        document = {"list": [1], "n": 5}
        operations = [
            {"op": "add", "path": "/list/2", "value": 0},
            {"op": "add", "path": "/list/01", "value": 0},
            {"op": "add", "path": "/missing/a", "value": 0},
            {"op": "add", "path": "/n/a", "value": 0},
            {"op": "remove", "path": "/list/-"},
            {"op": "remove", "path": "/list/1"},
            {"op": "replace", "path": "/list/-", "value": 0},
            {"op": "replace", "path": "/missing", "value": 0},
            {"op": "test", "path": "/missing", "value": None},
            {"op": "copy", "from": "/missing", "path": "/a"},
            {"op": "move", "from": "/missing", "path": "/missing"},
        ]
        for operation in operations:
            with self.subTest(operation=operation):
                self.check_fails(document, [operation], JsonPointerError)

    def test_move_into_descendant(self) -> None:
        for source, path in (("/a", "/a/b"), ("/a", "/a/b/c"), ("", "/a")):
            with self.subTest(source=source, path=path):
                self.check_fails(
                    {"a": {"b": {}}}, [{"op": "move", "from": source, "path": path}]
                )

    def test_remove_root(self) -> None:
        self.check_fails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_malformed_operations(self) -> None:
        operations = [
            "add",
            {},
            {"op": "merge", "path": "/a"},
            {"op": ["add"], "path": "/a"},
            {"op": "remove"},
            {"op": "remove", "path": "a"},
            {"op": "add", "path": "/b"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "move", "path": "/b"},
            {"op": "copy", "path": "/b"},
        ]
        for operation in operations:
            with self.subTest(operation=operation):
                self.check_fails({"a": 1}, [operation])

    def test_patch_must_be_list(self) -> None:
        for patch in ({}, "[]", None):
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                apply_patch({}, patch)


if __name__ == "__main__":
    unittest.main()
