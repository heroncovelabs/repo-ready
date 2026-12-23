import copy
import unittest

from repo_ready.json_pointer_patch_applier_a23p1_d23m2_072 import (
    JsonPatchError,
    JsonPatchTestFailed,
    JsonPointerError,
    apply_patch,
    parse_pointer,
)


def op(name: str, path: str, *value: object) -> dict:
    operation = {"op": name, "path": path}
    if value:
        operation["value"] = value[0]
    return operation


class TestParsePointer(unittest.TestCase):
    def test_tokens(self) -> None:
        cases = {
            "": [],
            "/": [""],
            "//": ["", ""],
            "/a/0": ["a", "0"],
            "/a~1b": ["a/b"],
            "/m~0n": ["m~n"],
            "/~01": ["~1"],
            "/~10": ["/0"],
            "/ /%25": [" ", "%25"],
        }
        for pointer, tokens in cases.items():
            with self.subTest(pointer=pointer):
                self.assertEqual(parse_pointer(pointer), tokens)

    def test_malformed(self) -> None:
        for pointer in ("a", "#/a", "/~", "/~2", "/a~/b", "/~~0", None, 1):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    parse_pointer(pointer)


class TestOperations(unittest.TestCase):
    def test_add(self) -> None:
        cases = [
            ({"a": 1}, "/b", {"a": 1, "b": 2}),
            ({"a": 1}, "/a", {"a": 2}),
            ([1, 3], "/1", [1, 2, 3]),
            ([1, 3], "/0", [2, 1, 3]),
            ([1, 3], "/2", [1, 3, 2]),
            ([1, 3], "/-", [1, 3, 2]),
            ([], "/0", [2]),
            ({}, "/-", {"-": 2}),
            ({}, "/01", {"01": 2}),
            ({}, "/", {"": 2}),
            ({"a": [{}]}, "/a/0/b", {"a": [{"b": 2}]}),
            ({"a": 1}, "", 2),
        ]
        for document, path, expected in cases:
            with self.subTest(document=document, path=path):
                self.assertEqual(apply_patch(document, [op("add", path, 2)]), expected)

    def test_remove(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [op("remove", "/a")]), {"b": 2})
        self.assertEqual(apply_patch([1, 2, 3], [op("remove", "/1")]), [1, 3])

    def test_replace(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [op("replace", "/a", None)]), {"a": None})
        self.assertEqual(apply_patch([1, 2], [op("replace", "/1", 9)]), [1, 9])
        self.assertEqual(apply_patch({"a": 1}, [op("replace", "", [])]), [])

    def test_escaped_paths(self) -> None:
        document = {"a/b": 1, "m~n": 2, "~1": 3}
        patch = [op("replace", "/a~1b", 10), op("remove", "/m~0n"), op("test", "/~01", 3)]
        self.assertEqual(apply_patch(document, patch), {"a/b": 10, "~1": 3})

    def test_operations_apply_in_order(self) -> None:
        patch = [op("add", "/a", []), op("add", "/a/-", 1), op("test", "/a/0", 1)]
        self.assertEqual(apply_patch({}, patch), {"a": [1]})

    def test_empty_patch_and_extra_members(self) -> None:
        self.assertEqual(apply_patch([1], []), [1])
        patch = [{"op": "remove", "path": "/0", "value": object(), "note": 1}]
        self.assertEqual(apply_patch([1], patch), [])


class TestTestOperation(unittest.TestCase):
    def test_matches(self) -> None:
        document = {"n": 1, "o": {"x": [1, None], "y": "s"}, "t": True}
        for path, value in (
            ("/n", 1.0),
            ("/o", {"y": "s", "x": [1, None]}),
            ("/t", True),
            ("", document),
        ):
            with self.subTest(path=path):
                self.assertEqual(apply_patch(document, [op("test", path, value)]), document)

    def test_mismatches(self) -> None:
        document = {"n": 1, "z": 0, "l": [1, 2], "o": {"a": True}, "s": "1"}
        for path, value in (
            ("/n", True),
            ("/z", False),
            ("/n", "1"),
            ("/s", 1),
            ("/l", [2, 1]),
            ("/l", [1]),
            ("/o", {"a": 1}),
            ("/o", {}),
            ("/o", None),
            ("", {}),
        ):
            with self.subTest(path=path, value=value):
                with self.assertRaises(JsonPatchTestFailed):
                    apply_patch(document, [op("test", path, value)])


class TestImmutability(unittest.TestCase):
    def test_inputs_are_not_mutated(self) -> None:
        document = {"a": {"b": [1, 2]}, "c": [3]}
        patch = [op("add", "/d", {"e": []}), op("add", "/d/e/-", 1), op("remove", "/a/b/0")]
        original_document, original_patch = copy.deepcopy(document), copy.deepcopy(patch)
        result = apply_patch(document, patch)
        self.assertEqual(result, {"a": {"b": [2]}, "c": [3], "d": {"e": [1]}})
        self.assertEqual(document, original_document)
        self.assertEqual(patch, original_patch)

    def test_result_shares_no_containers(self) -> None:
        document = {"a": [1]}
        value = {"b": [2]}
        result = apply_patch(document, [op("add", "/v", value)])
        result["a"].append(9)
        result["v"]["b"].append(9)
        self.assertEqual(document, {"a": [1]})
        self.assertEqual(value, {"b": [2]})

    def test_aliased_containers_are_patched_independently(self) -> None:
        shared = [1]
        result = apply_patch({"a": shared, "b": shared}, [op("add", "/a/-", 2)])
        self.assertEqual(result, {"a": [1, 2], "b": [1]})

    def test_failure_leaves_document_untouched(self) -> None:
        document = {"a": [1]}
        with self.assertRaisesRegex(JsonPatchTestFailed, "operation 1"):
            apply_patch(document, [op("add", "/a/-", 2), op("test", "/a/0", 5)])
        self.assertEqual(document, {"a": [1]})


class TestErrors(unittest.TestCase):
    def test_unresolvable_paths(self) -> None:
        document = {"a": [1, 2], "s": "text", "e": []}
        cases = [
            op("remove", "/missing"),
            op("replace", "/missing", 1),
            op("test", "/missing", None),
            op("add", "/missing/b", 1),
            op("add", "/s/0", 1),
            op("remove", "/s/0"),
            op("add", "/s/0/x", 1),
            op("add", "/a/3", 1),
            op("remove", "/a/2"),
            op("replace", "/a/-", 1),
            op("remove", "/a/-"),
            op("remove", "/e/0"),
            op("remove", "/a/01"),
            op("remove", "/a/-1"),
            op("remove", "/a/+1"),
            op("remove", "/a/1.0"),
            op("remove", "/a/ 1"),
            op("remove", "/a/\u0661"),
            op("remove", "/a/" + "9" * 5000),
        ]
        for operation in cases:
            with self.subTest(operation=operation["op"], path=operation["path"][:20]):
                with self.assertRaises(JsonPointerError):
                    apply_patch(document, [operation])

    def test_invalid_operations(self) -> None:
        cases = [
            "remove",
            {"path": "/a"},
            {"op": "move", "from": "/a", "path": "/b"},
            {"op": "copy", "from": "/a", "path": "/b"},
            {"op": ["add"], "path": "/a"},
            {"op": "remove"},
            op("add", "/a"),
            op("replace", "/a"),
            op("test", "/a"),
            op("remove", ""),
        ]
        for operation in cases:
            with self.subTest(operation=operation):
                with self.assertRaises(JsonPatchError):
                    apply_patch({"a": 1}, [operation])

    def test_patch_must_be_a_list(self) -> None:
        for patch in (None, {}, "[]", op("remove", "/a")):
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError):
                    apply_patch({"a": 1}, patch)

    def test_non_json_values_are_rejected(self) -> None:
        for value in ((1,), {1}, b"x", float("nan"), float("inf"), {1: 2}):
            with self.subTest(value=value):
                with self.assertRaises(JsonPatchError):
                    apply_patch(value, [])
                with self.assertRaises(JsonPatchError):
                    apply_patch({}, [op("add", "/a", value)])


if __name__ == "__main__":
    unittest.main()
