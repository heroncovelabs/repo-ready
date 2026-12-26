import copy
import unittest

from repo_ready.json_patch_engine_d26o7a_001 import (
    JsonPatchError,
    JsonPatchTestError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class PatchTestCase(unittest.TestCase):
    def apply(self, document: object, *operations: dict) -> object:
        """Apply ``operations`` and check that neither input was mutated."""
        patch = list(operations)
        before = copy.deepcopy((document, patch))
        try:
            return apply_patch(document, patch)
        finally:
            self.assertEqual((document, patch), before)

    def assert_fails(
        self, document: object, operation: object, error: type = JsonPatchError
    ) -> None:
        with self.assertRaises(error):
            self.apply(document, operation)


class TestPointer(PatchTestCase):
    def test_unescape_order(self) -> None:
        self.assertEqual(unescape_token("a~1b~0c"), "a/b~c")
        self.assertEqual(unescape_token("~01"), "~1")
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b//0"), ["a/b", "", "0"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "#/a", "/~", "/~2", "/a~", None, 1):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_resolve_returns_a_copy(self) -> None:
        document = {"a/b": [{"~": [1]}]}

        value = resolve_pointer(document, "/a~1b/0/~0")
        value.append(2)

        self.assertEqual(document, {"a/b": [{"~": [1]}]})
        self.assertEqual(resolve_pointer(document, ""), document)

    def test_resolve_errors(self) -> None:
        for pointer in ("/x", "/a/1", "/a/-", "/a/00", "/a/0/b", "/s/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer({"a": [1], "s": "text"}, pointer)


class TestOperations(PatchTestCase):
    def test_add(self) -> None:
        result = self.apply(
            {"a": [1, 3]},
            {"op": "add", "path": "/a/1", "value": 2},
            {"op": "add", "path": "/a/-", "value": 5},
            {"op": "add", "path": "/a/4", "value": 6},
            {"op": "add", "path": "/b", "value": None},
            {"op": "add", "path": "/a~1b", "value": "x"},
        )

        self.assertEqual(result, {"a": [1, 2, 3, 5, 6], "b": None, "a/b": "x"})

    def test_add_and_replace_root(self) -> None:
        for op in ("add", "replace"):
            self.assertEqual(self.apply({"a": 1}, {"op": op, "path": "", "value": [2]}), [2])

    def test_remove(self) -> None:
        result = self.apply(
            {"a": [1, 2], "~": 3},
            {"op": "remove", "path": "/a/0"},
            {"op": "remove", "path": "/~0"},
        )

        self.assertEqual(result, {"a": [2]})

    def test_replace(self) -> None:
        result = self.apply(
            {"a": [1, 2], "b": 3},
            {"op": "replace", "path": "/a/1", "value": 9},
            {"op": "replace", "path": "/b", "value": {}},
        )

        self.assertEqual(result, {"a": [1, 9], "b": {}})

    def test_move(self) -> None:
        result = self.apply(
            {"a": {"x": 1}, "l": [1, 2, 3]},
            {"op": "move", "from": "/a/x", "path": "/y"},
            {"op": "move", "from": "/l/0", "path": "/l/-"},
        )

        self.assertEqual(result, {"a": {}, "l": [2, 3, 1], "y": 1})

    def test_move_to_same_location_is_a_no_op(self) -> None:
        for pointer in ("", "/a"):
            operation = {"op": "move", "from": pointer, "path": pointer}
            self.assertEqual(self.apply({"a": 1}, operation), {"a": 1})

    def test_move_to_sibling_sharing_a_string_prefix(self) -> None:
        result = self.apply({"a": 1}, {"op": "move", "from": "/a", "path": "/ab"})

        self.assertEqual(result, {"ab": 1})

    def test_copy_is_independent(self) -> None:
        result = self.apply(
            {"a": [1]},
            {"op": "copy", "from": "/a", "path": "/b"},
            {"op": "add", "path": "/b/-", "value": 2},
        )

        self.assertEqual(result, {"a": [1], "b": [1, 2]})

    def test_shared_references_are_separated(self) -> None:
        shared = [1]

        result = self.apply(
            {"a": shared, "b": shared}, {"op": "add", "path": "/a/-", "value": 2}
        )

        self.assertEqual(result, {"a": [1, 2], "b": [1]})

    def test_patch_values_are_not_aliased(self) -> None:
        result = self.apply(
            {},
            {"op": "add", "path": "/a", "value": []},
            {"op": "add", "path": "/a/-", "value": 1},
        )

        self.assertEqual(result, {"a": [1]})

    def test_test_success(self) -> None:
        document = {"a": [1, {"b": None, "c": True}]}

        result = self.apply(
            document,
            {"op": "test", "path": "/a", "value": [1.0, {"c": True, "b": None}]},
        )

        self.assertEqual(result, document)
        self.assertIsNot(result, document)

    def test_test_mismatch(self) -> None:
        cases = [(1, True), (0, False), ([1], [True]), (1, "1"), ([1, 2], [2, 1]), ({}, [])]
        for actual, expected in cases:
            with self.subTest(actual=actual, expected=expected):
                self.assert_fails(
                    {"a": actual},
                    {"op": "test", "path": "/a", "value": expected},
                    JsonPatchTestError,
                )


class TestAtomicity(PatchTestCase):
    def test_failed_test_rolls_back(self) -> None:
        document = {"a": [1], "b": {"c": 2}}

        with self.assertRaisesRegex(JsonPatchTestError, "operation 2"):
            self.apply(
                document,
                {"op": "add", "path": "/a/-", "value": 2},
                {"op": "remove", "path": "/b/c"},
                {"op": "test", "path": "/a/0", "value": 99},
            )

        self.assertEqual(document, {"a": [1], "b": {"c": 2}})

    def test_failed_move_destination_rolls_back(self) -> None:
        document = {"a": 1}

        self.assert_fails(
            document, {"op": "move", "from": "/a", "path": "/x/y"}, JsonPointerError
        )

        self.assertEqual(document, {"a": 1})


class TestErrors(PatchTestCase):
    def test_invalid_array_indices(self) -> None:
        for token in ("2", "-1", "01", "+0", "1.0", "", " 0", "\u0661", "9" * 5000):
            with self.subTest(token=token[:10]):
                self.assert_fails(
                    [0], {"op": "add", "path": f"/{token}", "value": 1}, JsonPointerError
                )
        for op in ("remove", "replace", "test"):
            for path in ("/1", "/-"):
                with self.subTest(op=op, path=path):
                    self.assert_fails(
                        [0], {"op": op, "path": path, "value": 0}, JsonPointerError
                    )

    def test_missing_parents_and_targets(self) -> None:
        operations = [
            {"op": "add", "path": "/x/y", "value": 1},
            {"op": "add", "path": "/s/y", "value": 1},
            {"op": "remove", "path": "/x"},
            {"op": "replace", "path": "/x", "value": 1},
            {"op": "move", "from": "/x", "path": "/y"},
            {"op": "move", "from": "/x", "path": "/x"},
            {"op": "copy", "from": "/x", "path": "/y"},
            {"op": "test", "path": "/x", "value": None},
        ]
        for operation in operations:
            with self.subTest(operation=operation):
                self.assert_fails({"s": "text"}, operation, JsonPointerError)

    def test_move_into_own_descendant(self) -> None:
        for source, path in (("/a", "/a/b/c"), ("", "/a"), ("/l/0", "/l/0/x")):
            with self.subTest(source=source), self.assertRaisesRegex(JsonPatchError, "child"):
                self.apply(
                    {"a": {"b": {}}, "l": [{}, {}]},
                    {"op": "move", "from": source, "path": path},
                )

    def test_remove_root(self) -> None:
        self.assert_fails({}, {"op": "remove", "path": ""})

    def test_malformed_operations(self) -> None:
        operations = [
            "add",
            {},
            {"op": "merge", "path": "/a"},
            {"op": ["add"], "path": "/a"},
            {"op": "remove"},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "move", "path": "/a"},
            {"op": "copy", "path": "/a"},
        ]
        for operation in operations:
            with self.subTest(operation=operation):
                self.assert_fails({"a": 1}, operation)

    def test_patch_must_be_a_list(self) -> None:
        for patch in ({}, "[]", None):
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                apply_patch({}, patch)


if __name__ == "__main__":
    unittest.main()
