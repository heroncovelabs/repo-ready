import copy
import unittest

from repo_ready.json_patch_engine_d25o1_157 import (
    JsonPatchError,
    JsonPatchTestError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PatchTestCase(unittest.TestCase):
    def patched(self, document: object, *operations: dict) -> object:
        """Apply ``operations`` and check that neither input was mutated."""
        patch = list(operations)
        before = copy.deepcopy((document, patch))
        result = apply_patch(document, patch)
        self.assertEqual((document, patch), before)
        return result

    def assert_fails(
        self, document: object, *operations: dict, error: type = JsonPatchError
    ) -> None:
        patch = list(operations)
        before = copy.deepcopy((document, patch))
        with self.assertRaises(error):
            apply_patch(document, patch)
        self.assertEqual((document, patch), before)


class TestPointer(unittest.TestCase):
    def test_parse_and_unescape(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01/~10"), ["a/b", "m~n", "~1", "/0"])

    def test_resolve(self) -> None:
        document = {"a/b": [{"m~n": 1}], "": 2}
        before = copy.deepcopy(document)

        self.assertIs(resolve_pointer(document, ""), document)
        self.assertEqual(resolve_pointer(document, "/a~1b/0/m~0n"), 1)
        self.assertEqual(resolve_pointer(document, "/"), 2)
        self.assertEqual(document, before)

    def test_invalid_syntax(self) -> None:
        for pointer in ("a", "/~", "/~2", "/a~", None, 1):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_unresolvable(self) -> None:
        document = {"list": [1, 2], "text": "abc"}
        pointers = (
            "/missing",
            "/list/2",
            "/list/-",
            "/list/-1",
            "/list/01",
            "/list/+1",
            "/list/1.0",
            "/list/ 1",
            "/list/\u0661",
            "/list/" + "9" * 5000,
            "/list/",
            "/text/0",
        )
        for pointer in pointers:
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(document, pointer)


class TestAdd(PatchTestCase):
    def test_object_and_array(self) -> None:
        result = self.patched(
            {"a": [1, 3]},
            {"op": "add", "path": "/a/1", "value": 2},
            {"op": "add", "path": "/a/-", "value": 4},
            {"op": "add", "path": "/a/4", "value": 5},
            {"op": "add", "path": "/b~1c", "value": None},
        )

        self.assertEqual(result, {"a": [1, 2, 3, 4, 5], "b/c": None})

    def test_existing_member_and_root(self) -> None:
        self.assertEqual(self.patched({"a": 1}, {"op": "add", "path": "/a", "value": 2}), {"a": 2})
        self.assertEqual(self.patched({"a": 1}, {"op": "add", "path": "", "value": [1]}), [1])

    def test_later_operations_do_not_mutate_patch_value(self) -> None:
        result = self.patched(
            {},
            {"op": "add", "path": "/a", "value": []},
            {"op": "add", "path": "/a/-", "value": 1},
        )

        self.assertEqual(result, {"a": [1]})

    def test_errors(self) -> None:
        for path in ("/missing/x", "/list/2", "/list/01", "/n/x", "/list/-/x"):
            with self.subTest(path=path):
                self.assert_fails(
                    {"list": [1], "n": 5},
                    {"op": "add", "path": path, "value": 0},
                    error=JsonPointerError,
                )


class TestRemoveAndReplace(PatchTestCase):
    def test_remove(self) -> None:
        result = self.patched(
            {"a": [1, 2], "b": 3},
            {"op": "remove", "path": "/a/0"},
            {"op": "remove", "path": "/b"},
        )

        self.assertEqual(result, {"a": [2]})

    def test_replace(self) -> None:
        result = self.patched(
            {"a": [1, 2]},
            {"op": "replace", "path": "/a/1", "value": 9},
            {"op": "replace", "path": "/a/0", "value": {"x": 1}},
        )

        self.assertEqual(result, {"a": [{"x": 1}, 9]})
        self.assertEqual(self.patched([1], {"op": "replace", "path": "", "value": 7}), 7)

    def test_missing_targets(self) -> None:
        for path in ("/missing", "/list/1", "/list/-", "/missing/x"):
            with self.subTest(path=path):
                self.assert_fails({"list": [1]}, {"op": "remove", "path": path})
                self.assert_fails({"list": [1]}, {"op": "replace", "path": path, "value": 0})

    def test_remove_root_fails(self) -> None:
        self.assert_fails({"a": 1}, {"op": "remove", "path": ""})


class TestMoveAndCopy(PatchTestCase):
    def test_move(self) -> None:
        result = self.patched(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            {"op": "move", "from": "/a/b", "path": "/c"},
            {"op": "move", "from": "/list/0", "path": "/list/-"},
        )

        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_ancestor_and_similar_prefix(self) -> None:
        result = self.patched(
            {"a": {"b": 1}},
            {"op": "move", "from": "/a/b", "path": "/a"},
            {"op": "move", "from": "/a", "path": "/ab"},
        )

        self.assertEqual(result, {"ab": 1})

    def test_move_onto_itself(self) -> None:
        for pointer in ("", "/a"):
            with self.subTest(pointer=pointer):
                result = self.patched({"a": 1}, {"op": "move", "from": pointer, "path": pointer})
                self.assertEqual(result, {"a": 1})
        self.assert_fails({}, {"op": "move", "from": "/x", "path": "/x"})

    def test_move_into_descendant_fails(self) -> None:
        for source, path in (("/a", "/a/b/c"), ("", "/a"), ("/list/0", "/list/0/x")):
            with self.subTest(source=source, path=path):
                self.assert_fails(
                    {"a": {"b": {}}, "list": [{}, {}]},
                    {"op": "move", "from": source, "path": path},
                )

    def test_copy_is_independent(self) -> None:
        result = self.patched(
            {"a": {"x": [1]}},
            {"op": "copy", "from": "/a", "path": "/b"},
            {"op": "add", "path": "/b/x/-", "value": 2},
        )

        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1, 2]}})

    def test_shared_references_are_patched_independently(self) -> None:
        shared: list = []

        result = apply_patch([shared, shared], [{"op": "add", "path": "/0/-", "value": 1}])

        self.assertEqual(result, [[1], []])
        self.assertEqual(shared, [])

    def test_missing_source(self) -> None:
        for name in ("move", "copy"):
            with self.subTest(op=name):
                self.assert_fails(
                    {}, {"op": name, "from": "/x", "path": "/y"}, error=JsonPointerError
                )
                self.assert_fails({}, {"op": name, "path": "/y"})


class TestTestOperation(PatchTestCase):
    def test_equal_values(self) -> None:
        document = {"a": [1, {"b": None, "c": True}]}

        result = self.patched(
            document,
            {"op": "test", "path": "/a", "value": [1.0, {"c": True, "b": None}]},
        )

        self.assertEqual(result, document)
        self.assertIsNot(result, document)

    def test_unequal_values(self) -> None:
        cases = ((1, True), (0, False), (1, "1"), ([1], [1, 2]), ({"a": 1}, {"a": True}), (None, 0))
        for actual, expected in cases:
            with self.subTest(actual=actual, expected=expected):
                self.assert_fails(
                    {"v": actual},
                    {"op": "test", "path": "/v", "value": expected},
                    error=JsonPatchTestError,
                )


class TestAtomicityAndValidation(PatchTestCase):
    def test_failed_test_rolls_back(self) -> None:
        document = {"a": [1], "b": {"c": 2}}

        self.assert_fails(
            document,
            {"op": "add", "path": "/a/-", "value": 2},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
            error=JsonPatchTestError,
        )
        self.assertEqual(document, {"a": [1], "b": {"c": 2}})

    def test_failed_move_destination_rolls_back(self) -> None:
        self.assert_fails({"a": 1}, {"op": "move", "from": "/a", "path": "/x/y"})

    def test_error_names_operation_index(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "operation 1:"):
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1}, {"op": "nope"}])

    def test_malformed_operations(self) -> None:
        operations = (
            "add",
            {},
            {"op": "nope", "path": ""},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "add", "path": 1, "value": 1},
        )
        for operation in operations:
            with self.subTest(operation=operation):
                self.assert_fails({"a": 1}, operation)

    def test_patch_must_be_list(self) -> None:
        for patch in ({}, "[]", None):
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                apply_patch({}, patch)

    def test_empty_patch_returns_copy(self) -> None:
        document = {"a": []}

        result = apply_patch(document, [])

        self.assertEqual(result, document)
        self.assertIsNot(result["a"], document["a"])


if __name__ == "__main__":
    unittest.main()
