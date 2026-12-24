import copy
import unittest

from repo_ready.json_patch_engine_d24e1_055 import (
    JsonPatchError,
    JsonPatchTestFailed,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class PatchTestCase(unittest.TestCase):
    def assert_patch(self, document: object, patch: list, expected: object) -> None:
        original = copy.deepcopy(document)
        original_patch = copy.deepcopy(patch)
        self.assertEqual(apply_patch(document, patch), expected)
        self.assertEqual(document, original)
        self.assertEqual(patch, original_patch)

    def assert_fails(
        self, document: object, operation: object, error: type = JsonPatchError
    ) -> None:
        original = copy.deepcopy(document)
        with self.assertRaises(error):
            apply_patch(document, [operation])
        self.assertEqual(document, original)


class TestPointer(unittest.TestCase):
    def test_unescape(self) -> None:
        self.assertEqual(unescape_token("a~1b~0c"), "a/b~c")
        self.assertEqual(unescape_token("~01"), "~1")

    def test_parse(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b//0"), ["a/b", "", "0"])

    def test_resolve(self) -> None:
        document = {"a/b": [{"~": 1}], "": 2}
        original = copy.deepcopy(document)
        self.assertEqual(resolve_pointer(document, "/a~1b/0/~0"), 1)
        self.assertEqual(resolve_pointer(document, "/"), 2)
        self.assertIs(resolve_pointer(document, ""), document)
        self.assertEqual(document, original)

    def test_invalid(self) -> None:
        document = {"a": [1, 2], "s": "text"}
        pointers = [
            "a", "/~", "/~2", "/missing", "/a/-", "/a/2", "/a/01", "/a/-1",
            "/a/+1", "/a/1.0", "/a/ 1", "/a/\u0661", "/a/" + "9" * 5000,
            "/s/0", None,
        ]
        for pointer in pointers:
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(document, pointer)


class TestOperations(PatchTestCase):
    def test_add(self) -> None:
        self.assert_patch(
            {"a": [1, 3]},
            [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 5},
                {"op": "add", "path": "/a/3", "value": 4},
                {"op": "add", "path": "/b", "value": None},
            ],
            {"a": [1, 2, 3, 4, 5], "b": None},
        )
        self.assert_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}], [1])

    def test_remove(self) -> None:
        self.assert_patch(
            {"a": [1, 2], "b": 3},
            [{"op": "remove", "path": "/a/0"}, {"op": "remove", "path": "/b"}],
            {"a": [2]},
        )

    def test_replace(self) -> None:
        self.assert_patch(
            {"a": [1, 2]},
            [{"op": "replace", "path": "/a/1", "value": 9}],
            {"a": [1, 9]},
        )
        self.assert_patch({"a": 1}, [{"op": "replace", "path": "", "value": 7}], 7)

    def test_move(self) -> None:
        self.assert_patch(
            {"a": {"x": 1}, "b": {}},
            [{"op": "move", "from": "/a/x", "path": "/b/y"}],
            {"a": {}, "b": {"y": 1}},
        )
        self.assert_patch(
            [1, 2, 3], [{"op": "move", "from": "/0", "path": "/2"}], [2, 3, 1]
        )
        self.assert_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": ""}], {"b": 1})
        self.assert_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}], {"a": 1})
        # A string prefix that is not a token prefix is allowed.
        self.assert_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}], {"ab": 1})

    def test_copy_is_independent(self) -> None:
        self.assert_patch(
            {"a": {"x": []}},
            [
                {"op": "copy", "from": "/a", "path": "/a/self"},
                {"op": "add", "path": "/a/x/-", "value": 1},
            ],
            {"a": {"x": [1], "self": {"x": []}}},
        )

    def test_test(self) -> None:
        document = {"a": [1, {"b": None}]}
        self.assert_patch(
            document, [{"op": "test", "path": "/a", "value": [1.0, {"b": None}]}], document
        )
        for value in ([True, {"b": None}], [1], [1, {}], {"0": 1}, None):
            with self.subTest(value=value):
                self.assert_fails(
                    document,
                    {"op": "test", "path": "/a", "value": value},
                    JsonPatchTestFailed,
                )

    def test_escaped_paths(self) -> None:
        self.assert_patch(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "replace", "path": "/a~1b", "value": 3},
                {"op": "move", "from": "/m~0n", "path": "/~01"},
            ],
            {"a/b": 3, "~1": 2},
        )

    def test_result_shares_nothing_with_inputs(self) -> None:
        shared: list = []
        value: list = []
        document = {"a": shared, "b": shared}
        result = apply_patch(
            document,
            [
                {"op": "add", "path": "/v", "value": value},
                {"op": "add", "path": "/a/-", "value": 1},
                {"op": "add", "path": "/v/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": [1], "b": [], "v": [2]})
        self.assertEqual(shared, [])
        self.assertEqual(value, [])


class TestRollbackAndErrors(PatchTestCase):
    def test_rollback_after_failed_test(self) -> None:
        document = {"a": [1], "b": {"c": 2}}
        patch = [
            {"op": "add", "path": "/a/-", "value": 2},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchTestFailed, "^operation 2: "):
            apply_patch(document, patch)
        self.assertEqual(document, {"a": [1], "b": {"c": 2}})

    def test_invalid_operations(self) -> None:
        document = {"a": {"b": [1]}, "s": "x"}
        operations = [
            None,
            {},
            {"op": "merge", "path": "/a"},
            {"op": [], "path": "/a"},
            {"op": "remove"},
            {"op": "remove", "path": ""},
            {"op": "remove", "path": "/missing"},
            {"op": "remove", "path": "/a/b/-"},
            {"op": "add", "path": "/x"},
            {"op": "add", "path": "/x/y", "value": 1},
            {"op": "add", "path": "/s/y", "value": 1},
            {"op": "add", "path": "/a/b/2", "value": 1},
            {"op": "add", "path": "/a/b/01", "value": 1},
            {"op": "replace", "path": "/x", "value": 1},
            {"op": "replace", "path": "/a/b/1", "value": 1},
            {"op": "test", "path": "/x", "value": None},
            {"op": "copy", "path": "/x"},
            {"op": "copy", "from": "/x", "path": "/y"},
            {"op": "move", "from": "/x", "path": "/x"},
            {"op": "move", "from": "/a/b", "path": "/missing/c"},
            {"op": "move", "from": "/a", "path": "/a/b/0"},
            {"op": "move", "from": "", "path": "/a"},
        ]
        for operation in operations:
            with self.subTest(operation=operation):
                self.assert_fails(document, operation)

    def test_move_into_descendant_message(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "descendant"):
            apply_patch({"a": {}}, [{"op": "move", "from": "/a", "path": "/a/b"}])

    def test_pointer_error_type_is_preserved(self) -> None:
        self.assert_fails({}, {"op": "remove", "path": "bad"}, JsonPointerError)

    def test_patch_must_be_a_list(self) -> None:
        for patch in ({}, "[]", None):
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                apply_patch({}, patch)


if __name__ == "__main__":
    unittest.main()
