import copy
import unittest

from repo_ready.json_pointer_patch_applier_a23p1 import (
    PatchError,
    PatchTestError,
    apply_patch,
    parse_pointer,
)


def op(name: str, path: str, *value: object) -> dict:
    operation = {"op": name, "path": path}
    if value:
        operation["value"] = value[0]
    return operation


class TestParsePointer(unittest.TestCase):
    def test_valid_pointers(self) -> None:
        cases = {
            "": [],
            "/": [""],
            "//": ["", ""],
            "/a/0": ["a", "0"],
            "/a~1b": ["a/b"],
            "/m~0n": ["m~n"],
            "/~01": ["~1"],
            "/~10": ["/0"],
        }
        for pointer, tokens in cases.items():
            with self.subTest(pointer=pointer):
                self.assertEqual(parse_pointer(pointer), tokens)

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "#/a", "/~", "/~2", "/a~/b", "/~~0"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(PatchError):
                    parse_pointer(pointer)

    def test_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_pointer(None)


class TestOperations(unittest.TestCase):
    def test_add(self) -> None:
        cases = [
            ({"a": 1}, "/b", {"a": 1, "b": 2}),
            ({"a": 1}, "/a", {"a": 2}),
            ({}, "/", {"": 2}),
            ({}, "/-", {"-": 2}),
            ([1, 3], "/0", [2, 1, 3]),
            ([1, 3], "/1", [1, 2, 3]),
            ([1, 3], "/2", [1, 3, 2]),
            ([1, 3], "/-", [1, 3, 2]),
            ([], "/0", [2]),
            ({"a": 1}, "", 2),
        ]
        for document, path, expected in cases:
            with self.subTest(document=document, path=path):
                self.assertEqual(apply_patch(document, [op("add", path, 2)]), expected)

    def test_remove(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [op("remove", "/a")]), {"b": 2})
        self.assertEqual(apply_patch([1, 2, 3], [op("remove", "/1")]), [1, 3])

    def test_replace(self) -> None:
        self.assertEqual(apply_patch({"a": [1, 2]}, [op("replace", "/a/1", 9)]), {"a": [1, 9]})
        self.assertEqual(apply_patch({"a": 1}, [op("replace", "/a", None)]), {"a": None})
        self.assertEqual(apply_patch({"a": 1}, [op("replace", "", [])]), [])

    def test_escaped_members(self) -> None:
        document = {"a/b": 1, "m~n": 2, "~1": 3}
        patch = [op("remove", "/a~1b"), op("replace", "/m~0n", 4), op("test", "/~01", 3)]
        self.assertEqual(apply_patch(document, patch), {"m~n": 4, "~1": 3})

    def test_operations_apply_in_order(self) -> None:
        patch = (op("add", "/a", []), op("add", "/a/-", 1), op("test", "/a", [1]))
        self.assertEqual(apply_patch({}, patch), {"a": [1]})

    def test_empty_patch_returns_copy(self) -> None:
        document = {"a": [1]}
        result = apply_patch(document, [])
        self.assertEqual(result, document)
        self.assertIsNot(result, document)
        self.assertIsNot(result["a"], document["a"])

    def test_unused_members_are_ignored(self) -> None:
        operation = {"op": "remove", "path": "/a", "value": 5, "extra": True}
        self.assertEqual(apply_patch({"a": 1}, [operation]), {})


class TestTestOperation(unittest.TestCase):
    def test_matching_values(self) -> None:
        cases = [
            (1, 1.0),
            ("x", "x"),
            (None, None),
            (True, True),
            ([1, [2]], [1, [2]]),
            ({"a": 1, "b": 2}, {"b": 2, "a": 1}),
        ]
        for actual, expected in cases:
            with self.subTest(actual=actual):
                patch = [op("test", "/v", expected), op("test", "", {"v": expected})]
                self.assertEqual(apply_patch({"v": actual}, patch), {"v": actual})

    def test_mismatching_values(self) -> None:
        cases = [
            (1, True),
            (False, 0),
            (1, "1"),
            (None, 0),
            ([1, 2], [2, 1]),
            ([1], [1, 2]),
            ([True], [1]),
            ({"a": 1}, {"a": 1, "b": 2}),
            ({"a": False}, {"a": 0}),
        ]
        for actual, expected in cases:
            for path, document in (("/v", {"v": actual}), ("", actual)):
                with self.subTest(actual=actual, expected=expected, path=path):
                    with self.assertRaises(PatchTestError):
                        apply_patch(document, [op("test", path, expected)])


class TestImmutability(unittest.TestCase):
    def test_inputs_are_not_modified(self) -> None:
        document = {"a": {"b": [1]}}
        patch = [op("add", "/c", {"d": []}), op("add", "/c/d/-", 1), op("remove", "/a/b/0")]
        original_document = copy.deepcopy(document)
        original_patch = copy.deepcopy(patch)

        result = apply_patch(document, patch)

        self.assertEqual(result, {"a": {"b": []}, "c": {"d": [1]}})
        self.assertEqual(document, original_document)
        self.assertEqual(patch, original_patch)

    def test_failed_patch_leaves_document_unchanged(self) -> None:
        document = {"a": [1]}
        with self.assertRaises(PatchTestError):
            apply_patch(document, [op("add", "/a/-", 2), op("test", "/a", [])])
        self.assertEqual(document, {"a": [1]})

    def test_shared_references_are_separated(self) -> None:
        shared = [1]
        result = apply_patch({"a": shared, "b": shared}, [op("add", "/a/-", 2)])
        self.assertEqual(result, {"a": [1, 2], "b": [1]})
        self.assertEqual(shared, [1])

    def test_root_value_is_copied(self) -> None:
        value = {"a": []}
        result = apply_patch(None, [op("replace", "", value)])
        result["a"].append(1)
        self.assertEqual(value, {"a": []})


class TestErrors(unittest.TestCase):
    def test_inapplicable_operations(self) -> None:
        document = {"o": {}, "l": [1, 2], "s": "text"}
        cases = [
            op("remove", ""),
            op("remove", "/missing"),
            op("replace", "/missing", 1),
            op("test", "/missing", None),
            op("add", "/missing/a", 1),
            op("add", "/s/0", 1),
            op("remove", "/s/0"),
            op("add", "/l/3", 1),
            op("remove", "/l/2"),
            op("replace", "/l/-", 1),
            op("remove", "/l/-"),
            op("test", "/l/-", 1),
            op("add", "/l/01", 1),
            op("add", "/l/-1", 1),
            op("add", "/l/+1", 1),
            op("add", "/l/1.0", 1),
            op("add", "/l/ 1", 1),
            op("add", "/l/\u0661", 1),
            op("add", "/l/", 1),
            op("add", "/l/" + "9" * 5000, 1),
            op("add", "bad", 1),
            op("add", "/~2", 1),
        ]
        for operation in cases:
            with self.subTest(path=operation["path"][:20], op=operation["op"]):
                with self.assertRaises(PatchError):
                    apply_patch(document, [operation])

    def test_index_into_empty_array(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([], [op("remove", "/0")])

    def test_malformed_operations(self) -> None:
        cases = [
            {"path": "/a"},
            {"op": "remove"},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "move", "path": "/a", "from": "/b"},
            {"op": "copy", "path": "/a", "from": "/b"},
            {"op": "ADD", "path": "/a", "value": 1},
        ]
        for operation in cases:
            with self.subTest(operation=operation):
                with self.assertRaises(PatchError):
                    apply_patch({"a": 1}, [operation])

    def test_wrong_types(self) -> None:
        cases = [
            None,
            {"op": "remove", "path": "/a"},
            "[]",
            ["remove"],
            [{"op": 1, "path": "/a"}],
            [{"op": "remove", "path": None}],
        ]
        for operations in cases:
            with self.subTest(operations=operations):
                with self.assertRaises(TypeError):
                    apply_patch({"a": 1}, operations)

    def test_message_names_failing_operation(self) -> None:
        with self.assertRaises(PatchError) as caught:
            apply_patch({}, [op("add", "/a", 1), op("remove", "/b")])
        self.assertEqual(str(caught.exception), "operation 1: member 'b' does not exist")


if __name__ == "__main__":
    unittest.main()
