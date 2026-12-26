import copy
import unittest

from repo_ready.json_patch_engine_d26o7c_037 import (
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
        original_document = copy.deepcopy(document)
        original_patch = copy.deepcopy(patch)
        try:
            return apply_patch(document, patch)
        finally:
            self.assertEqual(document, original_document)
            self.assertEqual(patch, original_patch)

    def assert_fails(self, document: object, *operations: dict) -> None:
        with self.assertRaises(JsonPatchError):
            self.apply(document, *operations)


class TestPointer(unittest.TestCase):
    def test_unescape_order(self) -> None:
        self.assertEqual(unescape_token("a~1b"), "a/b")
        self.assertEqual(unescape_token("m~0n"), "m~n")
        self.assertEqual(unescape_token("~01"), "~1")
        self.assertEqual(unescape_token("~10"), "/0")

    def test_parse(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b//0"), ["a/b", "", "0"])

    def test_malformed(self) -> None:
        for pointer in ("a", "#/a", "/~", "/~2", "/a~", None, 1):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_resolve(self) -> None:
        document = {"a/b": [10, {"m~n": 2}], "": 0}
        original = copy.deepcopy(document)

        self.assertIs(resolve_pointer(document, ""), document)
        self.assertEqual(resolve_pointer(document, "/a~1b/0"), 10)
        self.assertEqual(resolve_pointer(document, "/a~1b/1/m~0n"), 2)
        self.assertEqual(resolve_pointer(document, "/"), 0)
        self.assertEqual(document, original)

    def test_resolve_errors(self) -> None:
        document = {"list": [1, 2], "text": "abc"}
        pointers = ["/missing", "/text/0", "/missing/child"]
        pointers += [f"/list/{token}" for token in ("2", "-", "-1", "01", "+1", " 1", "1.0", "x", "")]
        pointers += ["/list/\u0661", "/list/" + "9" * 10_000]
        for pointer in pointers:
            with self.subTest(pointer=pointer[:20]), self.assertRaises(JsonPointerError):
                resolve_pointer(document, pointer)


class TestOperations(PatchTestCase):
    def test_add(self) -> None:
        result = self.apply(
            {"list": [1, 3]},
            {"op": "add", "path": "/list/1", "value": 2},
            {"op": "add", "path": "/list/-", "value": 4},
            {"op": "add", "path": "/list/4", "value": 5},
            {"op": "add", "path": "/new", "value": None},
        )
        self.assertEqual(result, {"list": [1, 2, 3, 4, 5], "new": None})

    def test_add_replaces_member_and_root(self) -> None:
        self.assertEqual(self.apply({"a": 1}, {"op": "add", "path": "/a", "value": 2}), {"a": 2})
        self.assertEqual(self.apply({"a": 1}, {"op": "add", "path": "", "value": [1]}), [1])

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
            {"op": "replace", "path": "/a", "value": "x"},
            {"op": "replace", "path": "/list/0", "value": 9},
        )
        self.assertEqual(result, {"a": "x", "list": [9, 2]})
        self.assertEqual(self.apply([1], {"op": "replace", "path": "", "value": 7}), 7)

    def test_move(self) -> None:
        result = self.apply(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            {"op": "move", "from": "/a/b", "path": "/c"},
            {"op": "move", "from": "/list/0", "path": "/list/2"},
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_location_and_to_ancestor(self) -> None:
        self.assertEqual(self.apply({"a": 1}, {"op": "move", "from": "/a", "path": "/a"}), {"a": 1})
        self.assertEqual(self.apply({"a": 1}, {"op": "move", "from": "", "path": ""}), {"a": 1})
        self.assertEqual(self.apply({"a": {"b": 2}}, {"op": "move", "from": "/a/b", "path": "/a"}), {"a": 2})

    def test_move_to_sibling_with_shared_string_prefix(self) -> None:
        result = self.apply({"a": 1}, {"op": "move", "from": "/a", "path": "/ab"})
        self.assertEqual(result, {"ab": 1})

    def test_copy_is_independent(self) -> None:
        result = self.apply(
            {"a": {"x": [1]}},
            {"op": "copy", "from": "/a", "path": "/b"},
            {"op": "add", "path": "/b/x/-", "value": 2},
        )
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1, 2]}})

    def test_copy_into_own_descendant_is_allowed(self) -> None:
        result = self.apply({"a": {}}, {"op": "copy", "from": "/a", "path": "/a/b"})
        self.assertEqual(result, {"a": {"b": {}}})

    def test_patch_values_and_aliases_are_isolated(self) -> None:
        shared: list = []
        result = self.apply(
            {"a": shared, "b": shared},
            {"op": "add", "path": "/c", "value": []},
            {"op": "add", "path": "/c/-", "value": 1},
            {"op": "add", "path": "/a/-", "value": 2},
        )
        self.assertEqual(result, {"a": [2], "b": [], "c": [1]})

    def test_test(self) -> None:
        document = {"a": [1, {"b": None}], "n": 1}
        result = self.apply(
            document,
            {"op": "test", "path": "/a", "value": [1, {"b": None}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "", "value": document},
        )
        self.assertEqual(result, document)
        self.assertIsNot(result, document)

    def test_test_mismatches(self) -> None:
        cases = [(1, True), (0, False), ([1], [True]), ("1", 1), ([1, 2], [2, 1]), ({}, []), ({"a": 1}, {})]
        for actual, expected in cases:
            with self.subTest(actual=actual, expected=expected), self.assertRaises(JsonPatchTestError):
                self.apply({"v": actual}, {"op": "test", "path": "/v", "value": expected})

    def test_escaped_paths(self) -> None:
        result = self.apply(
            {"a/b": 1, "m~n": 2},
            {"op": "replace", "path": "/a~1b", "value": 3},
            {"op": "move", "from": "/m~0n", "path": "/~01"},
        )
        self.assertEqual(result, {"a/b": 3, "~1": 2})

    def test_empty_patch_and_extra_members(self) -> None:
        self.assertEqual(self.apply({"a": 1}), {"a": 1})
        self.assertEqual(self.apply({"a": 1}, {"op": "remove", "path": "/a", "note": "x"}), {})


class TestErrors(PatchTestCase):
    def test_rollback_after_failed_test(self) -> None:
        document = {"a": {"list": [1]}}
        with self.assertRaisesRegex(JsonPatchTestError, "operation 2"):
            self.apply(
                document,
                {"op": "add", "path": "/a/list/-", "value": 2},
                {"op": "remove", "path": "/a/list/0"},
                {"op": "test", "path": "/a/list/0", "value": 99},
            )
        self.assertEqual(document, {"a": {"list": [1]}})

    def test_invalid_indices(self) -> None:
        document = {"list": [1]}
        for path in ("/list/2", "/list/01", "/list/-1", "/list/x"):
            with self.subTest(path=path):
                self.assert_fails(document, {"op": "add", "path": path, "value": 0})
        for op in ("remove", "replace", "test"):
            for path in ("/list/1", "/list/-"):
                with self.subTest(op=op, path=path):
                    self.assert_fails(document, {"op": op, "path": path, "value": 0})
        self.assert_fails(document, {"op": "copy", "from": "/list/-", "path": "/x"})

    def test_missing_parents_and_targets(self) -> None:
        self.assert_fails({}, {"op": "add", "path": "/a/b", "value": 1})
        self.assert_fails({"a": 1}, {"op": "add", "path": "/a/b", "value": 1})
        self.assert_fails({}, {"op": "remove", "path": "/a"})
        self.assert_fails({}, {"op": "replace", "path": "/a", "value": 1})
        self.assert_fails({}, {"op": "move", "from": "/a", "path": "/a"})
        self.assert_fails({}, {"op": "copy", "from": "/a", "path": "/b"})
        self.assert_fails({"a": 1}, {"op": "move", "from": "/a", "path": "/x/y"})

    def test_move_into_descendant(self) -> None:
        self.assert_fails({"a": {"b": {}}}, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assert_fails([[], []], {"op": "move", "from": "/0", "path": "/0/-"})
        self.assert_fails({}, {"op": "move", "from": "", "path": "/a"})

    def test_remove_root(self) -> None:
        self.assert_fails({}, {"op": "remove", "path": ""})

    def test_malformed_operations(self) -> None:
        operations = [
            "add",
            {},
            {"op": "nope", "path": ""},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "move", "path": "/a"},
            {"op": "copy", "path": "/a"},
            {"op": "add", "path": "a", "value": 1},
            {"op": "add", "path": "/~2", "value": 1},
            {"op": "copy", "from": 3, "path": "/a"},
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
