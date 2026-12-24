import copy
import unittest

from repo_ready.json_patch_engine_d24a6_019 import (
    JsonPatchError,
    JsonPatchTestError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PatchTestCase(unittest.TestCase):
    def apply(self, document: object, *operations: dict) -> object:
        """Apply ``operations`` and check that neither argument was mutated."""
        patch = list(operations)
        before = copy.deepcopy((document, patch))
        try:
            return apply_patch(document, patch)
        finally:
            self.assertEqual((document, patch), before)


class TestPointer(unittest.TestCase):
    def test_parse_and_unescape(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01/~10"), ["a/b", "m~n", "~1", "/0"])

    def test_resolve(self) -> None:
        document = {"a/b": [{"m~n": 1}], "": 2}

        self.assertEqual(resolve_pointer(document, "/a~1b/0/m~0n"), 1)
        self.assertEqual(resolve_pointer(document, "/"), 2)
        self.assertIs(resolve_pointer(document, ""), document)

    def test_malformed_pointers(self) -> None:
        for pointer in ("a", "#/a", "/~", "/~2", "/a~", None, 1):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_unresolvable_pointers(self) -> None:
        document = {"list": [1, 2], "text": "abc"}
        pointers = (
            "/missing",
            "/missing/child",
            "/text/0",
            "/list/2",
            "/list/-",
            "/list/-1",
            "/list/01",
            "/list/+1",
            "/list/ 1",
            "/list/1.0",
            "/list/\u0661",
            "/list/",
            "/list/" + "9" * 5000,
        )
        for pointer in pointers:
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(document, pointer)


class TestAdd(PatchTestCase):
    def test_object_member_and_overwrite(self) -> None:
        result = self.apply(
            {"a": 1},
            {"op": "add", "path": "/b", "value": 2},
            {"op": "add", "path": "/a", "value": 3},
        )
        self.assertEqual(result, {"a": 3, "b": 2})

    def test_array_insert_and_append(self) -> None:
        result = self.apply(
            [1, 3],
            {"op": "add", "path": "/1", "value": 2},
            {"op": "add", "path": "/3", "value": 4},
            {"op": "add", "path": "/-", "value": 5},
        )
        self.assertEqual(result, [1, 2, 3, 4, 5])

    def test_root_and_escaped_names(self) -> None:
        self.assertEqual(self.apply({"a": 1}, {"op": "add", "path": "", "value": [0]}), [0])
        self.assertEqual(
            self.apply({}, {"op": "add", "path": "/a~1b~0", "value": None}), {"a/b~": None}
        )

    def test_value_is_not_aliased(self) -> None:
        result = self.apply(
            {},
            {"op": "add", "path": "/a", "value": []},
            {"op": "add", "path": "/a/-", "value": 1},
        )
        self.assertEqual(result, {"a": [1]})

    def test_errors(self) -> None:
        for path in ("/missing/x", "/list/2", "/list/01", "/list/x", "/n/x"):
            with self.subTest(path=path), self.assertRaises(JsonPointerError):
                self.apply({"list": [0], "n": 1}, {"op": "add", "path": path, "value": 1})


class TestRemoveAndReplace(PatchTestCase):
    def test_remove(self) -> None:
        result = self.apply(
            {"a": 1, "b": [1, 2]},
            {"op": "remove", "path": "/a"},
            {"op": "remove", "path": "/b/0"},
        )
        self.assertEqual(result, {"b": [2]})

    def test_replace(self) -> None:
        result = self.apply(
            {"a": [1, 2]},
            {"op": "replace", "path": "/a/1", "value": 9},
        )
        self.assertEqual(result, {"a": [1, 9]})
        self.assertEqual(self.apply({}, {"op": "replace", "path": "", "value": 7}), 7)

    def test_missing_targets(self) -> None:
        for op in ("remove", "replace"):
            for path in ("/x", "/list/1", "/list/-", "/x/y"):
                with self.subTest(op=op, path=path), self.assertRaises(JsonPointerError):
                    self.apply({"list": [0]}, {"op": op, "path": path, "value": 1})

    def test_remove_root_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            self.apply({}, {"op": "remove", "path": ""})


class TestMoveAndCopy(PatchTestCase):
    def test_move(self) -> None:
        result = self.apply({"a": {"x": 1}}, {"op": "move", "from": "/a/x", "path": "/y"})
        self.assertEqual(result, {"a": {}, "y": 1})

    def test_move_within_array(self) -> None:
        result = self.apply([1, 2, 3], {"op": "move", "from": "/0", "path": "/-"})
        self.assertEqual(result, [2, 3, 1])

    def test_move_to_sibling_with_common_text_prefix(self) -> None:
        result = self.apply({"a": 1}, {"op": "move", "from": "/a", "path": "/ab"})
        self.assertEqual(result, {"ab": 1})

    def test_move_to_ancestor(self) -> None:
        result = self.apply({"a": {"b": 1}}, {"op": "move", "from": "/a/b", "path": "/a"})
        self.assertEqual(result, {"a": 1})

    def test_move_onto_itself(self) -> None:
        for path in ("", "/a"):
            operation = {"op": "move", "from": path, "path": path}
            self.assertEqual(self.apply({"a": 1}, operation), {"a": 1})
        with self.assertRaises(JsonPointerError):
            self.apply({}, {"op": "move", "from": "/x", "path": "/x"})

    def test_move_into_descendant_is_rejected(self) -> None:
        for source, path in (("/a", "/a/b/c"), ("", "/a"), ("/l/0", "/l/0/x")):
            with self.subTest(source=source), self.assertRaisesRegex(JsonPatchError, "descendant"):
                self.apply(
                    {"a": {"b": {}}, "l": [{}, {}]},
                    {"op": "move", "from": source, "path": path},
                )

    def test_copy_is_independent(self) -> None:
        result = self.apply(
            {"a": {"x": []}},
            {"op": "copy", "from": "/a", "path": "/b"},
            {"op": "add", "path": "/b/x/-", "value": 1},
        )
        self.assertEqual(result, {"a": {"x": []}, "b": {"x": [1]}})

    def test_copy_into_descendant_is_allowed(self) -> None:
        result = self.apply({"a": 1}, {"op": "copy", "from": "", "path": "/b"})
        self.assertEqual(result, {"a": 1, "b": {"a": 1}})

    def test_missing_source_or_parent(self) -> None:
        for op in ("move", "copy"):
            for source, path in (("/x", "/y"), ("/a", "/x/y")):
                with self.subTest(op=op, source=source), self.assertRaises(JsonPointerError):
                    self.apply({"a": 1}, {"op": op, "from": source, "path": path})


class TestTestOperation(PatchTestCase):
    def test_matching_values(self) -> None:
        document = {"a": [1, {"b": None, "c": True}], "s": "x"}
        result = self.apply(
            document,
            {"op": "test", "path": "/a", "value": [1.0, {"c": True, "b": None}]},
            {"op": "test", "path": "/s", "value": "x"},
        )
        self.assertEqual(result, document)
        self.assertIsNot(result, document)

    def test_mismatches(self) -> None:
        cases = ((1, True), (0, False), ([1], [True]), ("1", 1), ([1, 2], [2, 1]), ({}, []))
        for actual, expected in cases:
            with self.subTest(actual=actual), self.assertRaises(JsonPatchTestError):
                self.apply({"v": actual}, {"op": "test", "path": "/v", "value": expected})

    def test_missing_target(self) -> None:
        with self.assertRaises(JsonPointerError):
            self.apply({}, {"op": "test", "path": "/x", "value": None})


class TestAtomicityAndValidation(PatchTestCase):
    def test_rollback_after_failed_test(self) -> None:
        document = {"a": {"list": [1, 2]}, "b": 2}
        with self.assertRaisesRegex(JsonPatchTestError, "operation 3"):
            self.apply(
                document,
                {"op": "add", "path": "/a/list/-", "value": 3},
                {"op": "remove", "path": "/b"},
                {"op": "move", "from": "/a", "path": "/c"},
                {"op": "test", "path": "/c/list/0", "value": 99},
            )
        self.assertEqual(document, {"a": {"list": [1, 2]}, "b": 2})

    def test_invalid_operations(self) -> None:
        operations = (
            "add",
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
            with self.subTest(operation=operation), self.assertRaises(JsonPatchError):
                apply_patch({}, [operation])

    def test_patch_must_be_a_list(self) -> None:
        for patch in ({}, "[]", None):
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                apply_patch({}, patch)

    def test_empty_patch_returns_a_copy(self) -> None:
        document = {"a": [1]}
        result = apply_patch(document, [])
        self.assertEqual(result, document)
        self.assertIsNot(result["a"], document["a"])


if __name__ == "__main__":
    unittest.main()
