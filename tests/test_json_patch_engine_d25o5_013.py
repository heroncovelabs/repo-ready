import copy
import unittest

from repo_ready.json_patch_engine_d25o5_013 import (
    JSONPatchError,
    JSONPatchTestFailed,
    JSONPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class JsonPatchTestCase(unittest.TestCase):
    def apply(self, document: object, *operations: dict) -> object:
        """Apply ``operations`` and check that neither argument was mutated."""
        patch = list(operations)
        before = copy.deepcopy((document, patch))
        try:
            return apply_patch(document, patch)
        finally:
            self.assertEqual((document, patch), before)


class TestPointer(JsonPatchTestCase):
    def test_parse_and_unescape(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01/0"), ["a/b", "m~n", "~1", "0"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "#/a", "/~", "/~2", "/a~", None, 1):
            with self.subTest(pointer=pointer), self.assertRaises(JSONPointerError):
                parse_pointer(pointer)

    def test_resolve_dicts_and_lists(self) -> None:
        document = {"a/b": [{"m~n": 1}], "": 2}
        self.assertEqual(resolve_pointer(document, "/a~1b/0/m~0n"), 1)
        self.assertEqual(resolve_pointer(document, "/"), 2)
        self.assertEqual(resolve_pointer(document, ""), document)

    def test_resolve_returns_a_copy(self) -> None:
        document = {"a": [1]}
        resolve_pointer(document, "/a").append(2)
        self.assertEqual(document, {"a": [1]})

    def test_resolve_errors(self) -> None:
        document = {"a": [1, 2], "s": "text"}
        bad = ("/x", "/a/2", "/a/-", "/a/-1", "/a/01", "/a/1.0", "/a/", "/a/\u0661",
               "/a/" + "9" * 5000, "/s/0", "/x/y")
        for pointer in bad:
            with self.subTest(pointer=pointer[:20]), self.assertRaises(JSONPointerError):
                resolve_pointer(document, pointer)


class TestOperations(JsonPatchTestCase):
    def test_add(self) -> None:
        result = self.apply(
            {"list": [1, 3]},
            {"op": "add", "path": "/list/1", "value": 2},
            {"op": "add", "path": "/list/-", "value": 4},
            {"op": "add", "path": "/list/4", "value": 5},
            {"op": "add", "path": "/a~1b", "value": None},
        )
        self.assertEqual(result, {"list": [1, 2, 3, 4, 5], "a/b": None})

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
            {"op": "replace", "path": "/a", "value": 9},
            {"op": "replace", "path": "/list/0", "value": 8},
        )
        self.assertEqual(result, {"a": 9, "list": [8, 2]})

    def test_move(self) -> None:
        result = self.apply(
            {"a": {"x": 1}, "list": [1, 2, 3]},
            {"op": "move", "from": "/a/x", "path": "/y"},
            {"op": "move", "from": "/list/0", "path": "/list/-"},
        )
        self.assertEqual(result, {"a": {}, "list": [2, 3, 1], "y": 1})

    def test_move_to_same_location(self) -> None:
        for pointer in ("", "/a"):
            operation = {"op": "move", "from": pointer, "path": pointer}
            self.assertEqual(self.apply({"a": 1}, operation), {"a": 1})

    def test_move_child_to_ancestor_and_similar_prefix(self) -> None:
        self.assertEqual(self.apply({"a": {"b": 1}}, {"op": "move", "from": "/a/b", "path": "/a"}), {"a": 1})
        self.assertEqual(self.apply({"a": 1}, {"op": "move", "from": "/a", "path": "/ab"}), {"ab": 1})

    def test_copy_is_independent(self) -> None:
        result = self.apply(
            {"a": {"x": [1]}},
            {"op": "copy", "from": "/a", "path": "/b"},
            {"op": "add", "path": "/b/x/-", "value": 2},
        )
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1, 2]}})

    def test_copy_into_own_child(self) -> None:
        result = self.apply({"a": 1}, {"op": "copy", "from": "", "path": "/b"})
        self.assertEqual(result, {"a": 1, "b": {"a": 1}})

    def test_test(self) -> None:
        document = {"n": 1, "o": {"l": [True, None, "x"]}}
        result = self.apply(
            document,
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/o", "value": {"l": [True, None, "x"]}},
        )
        self.assertEqual(result, document)

    def test_test_mismatches(self) -> None:
        cases = ((1, True), (0, False), ([1], [True]), ([1, 2], [2, 1]), ({"a": 1}, {"b": 1}),
                 ("1", 1), (None, 0), ([], {}))
        for actual, expected in cases:
            with self.subTest(actual=actual, expected=expected):
                with self.assertRaises(JSONPatchTestFailed):
                    self.apply({"v": actual}, {"op": "test", "path": "/v", "value": expected})

    def test_whole_document_targets(self) -> None:
        for name in ("add", "replace"):
            self.assertEqual(self.apply({"a": 1}, {"op": name, "path": "", "value": [2]}), [2])
        self.assertEqual(self.apply({"a": [1]}, {"op": "move", "from": "/a", "path": ""}), [1])

    def test_result_shares_nothing_with_inputs(self) -> None:
        shared = [1]
        document = {"a": shared, "b": shared}
        value = {"k": []}
        result = apply_patch(
            document,
            [{"op": "add", "path": "/a/-", "value": 2}, {"op": "add", "path": "/v", "value": value}],
        )
        result["v"]["k"].append(1)
        self.assertEqual(result["b"], [1])
        self.assertEqual(shared, [1])
        self.assertEqual(value, {"k": []})


class TestFailures(JsonPatchTestCase):
    def test_rollback_after_failed_test(self) -> None:
        document = {"a": [1], "b": {"c": 2}}
        with self.assertRaises(JSONPatchTestFailed) as caught:
            self.apply(
                document,
                {"op": "add", "path": "/a/-", "value": 2},
                {"op": "remove", "path": "/b/c"},
                {"op": "test", "path": "/a/0", "value": 99},
            )
        self.assertEqual(document, {"a": [1], "b": {"c": 2}})
        self.assertTrue(str(caught.exception).startswith("operation 2: "))

    def test_pointer_errors(self) -> None:
        operations = (
            {"op": "add", "path": "/missing/x", "value": 1},
            {"op": "add", "path": "/list/3", "value": 1},
            {"op": "add", "path": "/list/01", "value": 1},
            {"op": "add", "path": "/s/x", "value": 1},
            {"op": "remove", "path": "/list/-"},
            {"op": "remove", "path": "/missing"},
            {"op": "replace", "path": "/missing", "value": 1},
            {"op": "replace", "path": "/list/2", "value": 1},
            {"op": "test", "path": "/missing", "value": None},
            {"op": "copy", "from": "/missing", "path": "/x"},
            {"op": "move", "from": "/missing", "path": "/missing"},
            {"op": "move", "from": "/s", "path": "/missing/x"},
        )
        for operation in operations:
            with self.subTest(operation=operation), self.assertRaises(JSONPointerError):
                self.apply({"list": [1, 2], "s": "text"}, operation)

    def test_move_into_descendant(self) -> None:
        for source, target in (("/a", "/a/b/c"), ("", "/a"), ("/l/0", "/l/0/x")):
            with self.subTest(source=source), self.assertRaisesRegex(JSONPatchError, "own child"):
                self.apply({"a": {"b": {}}, "l": [{}]}, {"op": "move", "from": source, "path": target})

    def test_malformed_operations(self) -> None:
        operations = (
            "add",
            {"path": "/a"},
            {"op": "merge", "path": "/a"},
            {"op": "remove"},
            {"op": "add", "path": "/b"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "move", "path": "/b"},
            {"op": "copy", "path": "/b"},
            {"op": "remove", "path": ""},
            {"op": "remove", "path": "a"},
        )
        for operation in operations:
            with self.subTest(operation=operation), self.assertRaises(JSONPatchError):
                self.apply({"a": 1}, operation)

    def test_patch_must_be_a_list(self) -> None:
        for patch in ({}, "[]", None):
            with self.subTest(patch=patch), self.assertRaises(JSONPatchError):
                apply_patch({}, patch)


if __name__ == "__main__":
    unittest.main()
