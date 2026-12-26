import copy
import unittest

from repo_ready.json_patch_engine_d26o8a_013 import (
    JsonPatchError,
    JsonPatchTestError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PatchTestCase(unittest.TestCase):
    def assert_patch(self, document: object, patch: list, expected: object) -> None:
        original_document = copy.deepcopy(document)
        original_patch = copy.deepcopy(patch)
        self.assertEqual(apply_patch(document, patch), expected)
        self.assertEqual(document, original_document)
        self.assertEqual(patch, original_patch)

    def assert_fails(
        self, document: object, patch: list, error: type[Exception] = JsonPatchError
    ) -> None:
        original = copy.deepcopy(document)
        with self.assertRaises(error):
            apply_patch(document, patch)
        self.assertEqual(document, original)


class TestPointer(unittest.TestCase):
    def test_parse_and_unescape(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_malformed_pointers(self) -> None:
        for pointer in ("a", "#/a", "/~", "/~2", "/a~", None, 1):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_resolve(self) -> None:
        document = {"a/b": [10, {"~": 20}], "": 30}
        self.assertIs(resolve_pointer(document, ""), document)
        self.assertEqual(resolve_pointer(document, "/a~1b/1/~0"), 20)
        self.assertEqual(resolve_pointer(document, "/"), 30)

    def test_resolve_errors(self) -> None:
        document = {"list": [1, 2], "text": "ab"}
        pointers = ["/missing", "/text/0", "/list/x/y"]
        pointers += [
            f"/list/{token}"
            for token in ("2", "-", "-1", "01", "+1", "1.0", " 1", "", "\u0661", "9" * 5000)
        ]
        for pointer in pointers:
            with self.subTest(pointer=pointer[:20]), self.assertRaises(JsonPointerError):
                resolve_pointer(document, pointer)


class TestOperations(PatchTestCase):
    def test_add(self) -> None:
        self.assert_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}], {"a": 1, "b": 2})
        self.assert_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}], {"a": 2})
        self.assert_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}], [1, 2, 3])
        self.assert_patch([1], [{"op": "add", "path": "/1", "value": 2}], [1, 2])
        self.assert_patch([1], [{"op": "add", "path": "/-", "value": [2]}], [1, [2]])
        self.assert_patch({"a": 1}, [{"op": "add", "path": "", "value": [0]}], [0])

    def test_remove(self) -> None:
        self.assert_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}], {"b": 2})
        self.assert_patch([1, 2, 3], [{"op": "remove", "path": "/1"}], [1, 3])

    def test_replace(self) -> None:
        self.assert_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": None}], {"a": None})
        self.assert_patch([1, 2], [{"op": "replace", "path": "/0", "value": 9}], [9, 2])
        self.assert_patch({"a": 1}, [{"op": "replace", "path": "", "value": 5}], 5)

    def test_move(self) -> None:
        self.assert_patch(
            {"a": {"x": 1}, "b": {}},
            [{"op": "move", "from": "/a/x", "path": "/b/y"}],
            {"a": {}, "b": {"y": 1}},
        )
        self.assert_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/-"}], [2, 3, 1])
        self.assert_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a/b", "path": "/a"}], {"a": 1})
        self.assert_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}], {"a": 1})
        self.assert_patch({"a": 1}, [{"op": "move", "from": "", "path": ""}], {"a": 1})
        # A shared string prefix is not a pointer prefix.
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
        self.assert_patch(
            {"a": 1}, [{"op": "copy", "from": "", "path": "/b"}], {"a": 1, "b": {"a": 1}}
        )

    def test_test(self) -> None:
        document = {"a": [1, {"b": None}], "n": 1}
        self.assert_patch(
            document,
            [
                {"op": "test", "path": "/a", "value": [1, {"b": None}]},
                {"op": "test", "path": "/n", "value": 1.0},
                {"op": "test", "path": "", "value": document},
            ],
            document,
        )

    def test_test_mismatches(self) -> None:
        cases = [(1, True), (0, False), (True, 1), ("1", 1), ([1, 2], [2, 1]), ([1], [1, 2])]
        cases += [({"a": 1}, {"a": 1, "b": 2}), ([True], [1]), (None, False)]
        for actual, expected in cases:
            with self.subTest(actual=actual, expected=expected):
                patch = [{"op": "test", "path": "/v", "value": expected}]
                self.assert_fails({"v": actual}, patch, JsonPatchTestError)

    def test_patch_values_are_not_shared(self) -> None:
        patch = [
            {"op": "add", "path": "/a", "value": []},
            {"op": "add", "path": "/a/-", "value": 1},
        ]
        self.assert_patch({}, patch, {"a": [1]})

    def test_aliased_input_containers_are_patched_separately(self) -> None:
        shared: list = []
        result = apply_patch({"a": shared, "b": shared}, [{"op": "add", "path": "/a/-", "value": 1}])
        self.assertEqual(result, {"a": [1], "b": []})
        self.assertEqual(shared, [])

    def test_empty_patch_returns_copy(self) -> None:
        document = {"a": [1]}
        result = apply_patch(document, [])
        self.assertEqual(result, document)
        self.assertIsNot(result["a"], document["a"])


class TestFailures(PatchTestCase):
    def test_rollback_after_failed_test(self) -> None:
        document = {"a": [1, 2], "b": {"c": 3}}
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchTestError, "^operation 2: "):
            apply_patch(document, patch)
        self.assertEqual(document, {"a": [1, 2], "b": {"c": 3}})

    def test_rollback_after_failed_move(self) -> None:
        patch = [{"op": "move", "from": "/a", "path": "/missing/x"}]
        self.assert_fails({"a": {"b": 1}}, patch, JsonPointerError)

    def test_move_into_descendant(self) -> None:
        for source, target in (("/a", "/a/b/c"), ("", "/a"), ("/l/0", "/l/0/x")):
            with self.subTest(source=source, target=target):
                patch = [{"op": "move", "from": source, "path": target}]
                self.assert_fails({"a": {"b": {}}, "l": [{}, {}]}, patch)

    def test_missing_locations_and_bad_indices(self) -> None:
        document = {"list": [1], "n": 1}
        patches = [
            {"op": "add", "path": "/x/y", "value": 1},
            {"op": "add", "path": "/n/y", "value": 1},
            {"op": "add", "path": "/list/2", "value": 1},
            {"op": "add", "path": "/list/01", "value": 1},
            {"op": "remove", "path": "/x"},
            {"op": "remove", "path": "/list/1"},
            {"op": "remove", "path": "/list/-"},
            {"op": "replace", "path": "/x", "value": 1},
            {"op": "replace", "path": "/list/-", "value": 1},
            {"op": "test", "path": "/x", "value": None},
            {"op": "move", "from": "/x", "path": "/x"},
            {"op": "copy", "from": "/x", "path": "/y"},
        ]
        for operation in patches:
            with self.subTest(operation=operation):
                self.assert_fails(document, [operation], JsonPointerError)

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
            {"op": "remove", "path": "a"},
            {"op": "remove", "path": ""},
        ]
        for operation in operations:
            with self.subTest(operation=operation):
                self.assert_fails({"a": 1}, [operation])

    def test_patch_must_be_a_list(self) -> None:
        for patch in ({}, "[]", None):
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                apply_patch({}, patch)


if __name__ == "__main__":
    unittest.main()
