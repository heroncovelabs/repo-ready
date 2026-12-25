import copy
import unittest

from repo_ready.json_patch_engine_d25o2_188 import (
    JsonPatchError,
    JsonPatchTestFailed,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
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

    def assert_rejected(
        self, document: object, operation: object, error: type = JsonPointerError
    ) -> None:
        with self.assertRaises(error):
            self.apply(document, operation)


class TestPointer(PatchTestCase):
    def test_parse_and_unescape(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01/0"), ["a/b", "m~n", "~1", "0"])

    def test_malformed_pointers(self) -> None:
        for pointer in ("a", "#/a", "/~", "/~2", "/a~", "/~~0", None, 1):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_resolve_over_dicts_and_lists(self) -> None:
        document = {"a/b": [10, {"m~n": None}], "": 1}
        before = copy.deepcopy(document)

        self.assertIs(resolve_pointer(document, ""), document)
        self.assertEqual(resolve_pointer(document, "/a~1b/0"), 10)
        self.assertIsNone(resolve_pointer(document, "/a~1b/1/m~0n"))
        self.assertEqual(resolve_pointer(document, "/"), 1)
        self.assertEqual(document, before)

    def test_unresolvable_pointers(self) -> None:
        document = {"list": [1, 2], "text": "abc"}
        tokens = ("2", "-", "-1", "01", "1.0", "+1", " 1", "", "\u0661", "9" * 5000)
        pointers = [f"/list/{token}" for token in tokens]
        for pointer in pointers + ["/missing", "/text/0", "/list/0/x"]:
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(document, pointer)


class TestOperations(PatchTestCase):
    def test_add(self) -> None:
        result = self.apply(
            {"list": [1, 3]},
            {"op": "add", "path": "/list/1", "value": 2},
            {"op": "add", "path": "/list/-", "value": 4},
            {"op": "add", "path": "/list/4", "value": 5},
            {"op": "add", "path": "/a~1b", "value": {}},
            {"op": "add", "path": "/a~1b/m~0n", "value": True},
        )

        self.assertEqual(result, {"list": [1, 2, 3, 4, 5], "a/b": {"m~n": True}})

    def test_add_and_replace_root(self) -> None:
        for op in ("add", "replace"):
            self.assertEqual(self.apply({"a": 1}, {"op": op, "path": "", "value": [2]}), [2])

    def test_remove(self) -> None:
        result = self.apply(
            {"a": 1, "list": [1, 2, 3]},
            {"op": "remove", "path": "/a"},
            {"op": "remove", "path": "/list/1"},
        )

        self.assertEqual(result, {"list": [1, 3]})

    def test_replace(self) -> None:
        result = self.apply(
            {"a": 1, "list": [1, 2]},
            {"op": "replace", "path": "/a", "value": None},
            {"op": "replace", "path": "/list/0", "value": 9},
        )

        self.assertEqual(result, {"a": None, "list": [9, 2]})

    def test_move(self) -> None:
        result = self.apply(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            {"op": "move", "from": "/a/b", "path": "/c"},
            {"op": "move", "from": "/list/0", "path": "/list/-"},
        )

        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_onto_itself_and_to_ancestor(self) -> None:
        document = {"a": {"b": 1}}

        for pointer in ("", "/a"):
            operation = {"op": "move", "from": pointer, "path": pointer}
            self.assertEqual(self.apply(document, operation), document)
        operation = {"op": "move", "from": "/a/b", "path": "/a"}
        self.assertEqual(self.apply(document, operation), {"a": 1})

    def test_move_sibling_sharing_text_prefix(self) -> None:
        operation = {"op": "move", "from": "/a", "path": "/ab"}

        self.assertEqual(self.apply({"a": 1}, operation), {"ab": 1})

    def test_copy_is_independent(self) -> None:
        result = self.apply(
            {"a": {"x": [1]}},
            {"op": "copy", "from": "/a", "path": "/b"},
            {"op": "add", "path": "/b/x/-", "value": 2},
        )

        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1, 2]}})

    def test_copy_into_own_descendant_is_allowed(self) -> None:
        operation = {"op": "copy", "from": "/a", "path": "/a/b"}

        self.assertEqual(self.apply({"a": {}}, operation), {"a": {"b": {}}})

    def test_shared_containers_are_independent(self) -> None:
        shared = [1]
        result = self.apply(
            {"a": shared, "b": shared}, {"op": "add", "path": "/a/-", "value": 2}
        )

        self.assertEqual(result, {"a": [1, 2], "b": [1]})

    def test_result_shares_nothing_with_inputs(self) -> None:
        document = {"keep": []}
        value: list = []

        result = apply_patch(document, [{"op": "add", "path": "/new", "value": value}])

        self.assertIsNot(result["keep"], document["keep"])
        self.assertIsNot(result["new"], value)

    def test_test_success(self) -> None:
        document = {"n": 1, "o": {"x": [True, None, "s"]}}

        result = self.apply(
            document,
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/o", "value": {"x": [True, None, "s"]}},
            {"op": "test", "path": "", "value": document},
        )

        self.assertEqual(result, document)

    def test_test_mismatch(self) -> None:
        cases = [
            (1, True),
            (False, 0),
            (1, "1"),
            ([1, 2], [2, 1]),
            ([True], [1]),
            ({"a": 1}, {"a": 1, "b": 2}),
            (None, False),
        ]
        for actual, expected in cases:
            with self.subTest(actual=actual, expected=expected):
                self.assert_rejected(
                    {"v": actual},
                    {"op": "test", "path": "/v", "value": expected},
                    JsonPatchTestFailed,
                )


class TestAtomicity(PatchTestCase):
    def test_failed_test_rolls_back(self) -> None:
        document = {"a": [1], "b": {"c": 2}}

        with self.assertRaisesRegex(JsonPatchTestFailed, "operation 3"):
            self.apply(
                document,
                {"op": "add", "path": "/a/-", "value": 2},
                {"op": "remove", "path": "/b/c"},
                {"op": "replace", "path": "/a/0", "value": 9},
                {"op": "test", "path": "/a/0", "value": 1},
            )

        self.assertEqual(document, {"a": [1], "b": {"c": 2}})

    def test_failed_move_destination_rolls_back(self) -> None:
        document = {"a": 1}

        self.assert_rejected(document, {"op": "move", "from": "/a", "path": "/x/y"})

        self.assertEqual(document, {"a": 1})


class TestErrors(PatchTestCase):
    def test_invalid_locations(self) -> None:
        document = {"list": [1], "obj": {"k": 1}, "s": "x"}
        operations = [
            {"op": "add", "path": "/list/2", "value": 0},
            {"op": "add", "path": "/list/01", "value": 0},
            {"op": "add", "path": "/missing/child", "value": 0},
            {"op": "add", "path": "/s/0", "value": 0},
            {"op": "remove", "path": "/list/-"},
            {"op": "remove", "path": "/list/1"},
            {"op": "remove", "path": "/missing"},
            {"op": "remove", "path": ""},
            {"op": "replace", "path": "/missing", "value": 0},
            {"op": "replace", "path": "/list/-", "value": 0},
            {"op": "test", "path": "/missing", "value": None},
            {"op": "copy", "from": "/missing", "path": "/x"},
            {"op": "move", "from": "/missing", "path": "/missing"},
            {"op": "move", "from": "/obj", "path": "/obj/k/deeper"},
            {"op": "move", "from": "", "path": "/x"},
        ]
        for operation in operations:
            with self.subTest(operation=operation):
                self.assert_rejected(document, operation)

    def test_malformed_operations(self) -> None:
        operations = [
            "add",
            {},
            {"op": "merge", "path": ""},
            {"op": ["add"], "path": ""},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "move", "path": "/a"},
            {"op": "copy", "path": "/a"},
        ]
        for operation in operations:
            with self.subTest(operation=operation):
                self.assert_rejected({"a": 1}, operation, JsonPatchError)

    def test_patch_must_be_a_list(self) -> None:
        for patch in ({}, None, "[]", ()):
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                apply_patch({}, patch)

    def test_empty_patch_and_extra_members(self) -> None:
        self.assertEqual(self.apply({"a": 1}), {"a": 1})
        operation = {"op": "remove", "path": "/a", "extra": True}
        self.assertEqual(self.apply({"a": 1}, operation), {})


if __name__ == "__main__":
    unittest.main()
