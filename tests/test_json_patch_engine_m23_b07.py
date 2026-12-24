import copy
import unittest

from repo_ready.json_patch_engine_m23_b07 import (
    JsonPatchError,
    JsonPatchTestError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class PatchTestCase(unittest.TestCase):
    def assert_patch(self, document: object, patch: list, expected: object) -> None:
        original_document = copy.deepcopy(document)
        original_patch = copy.deepcopy(patch)

        self.assertEqual(apply_patch(document, patch), expected)
        self.assertEqual(document, original_document)
        self.assertEqual(patch, original_patch)

    def assert_fails(self, document: object, operation: object) -> JsonPatchError:
        original = copy.deepcopy(document)
        with self.assertRaises(JsonPatchError) as caught:
            apply_patch(document, [operation])
        self.assertEqual(document, original)
        return caught.exception


class TestPointer(unittest.TestCase):
    def test_parse_and_unescape(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b/m~0n//0"), ["a/b", "m~n", "", "0"])
        self.assertEqual(unescape_token("~01"), "~1")
        self.assertEqual(unescape_token("~10"), "/0")

    def test_resolve(self) -> None:
        document = {"a/b": [{"~": 1}], "": 2}

        self.assertIs(resolve_pointer(document, ""), document)
        self.assertEqual(resolve_pointer(document, "/a~1b/0/~0"), 1)
        self.assertEqual(resolve_pointer(document, "/"), 2)
        self.assertEqual(document, {"a/b": [{"~": 1}], "": 2})

    def test_malformed_pointers(self) -> None:
        for pointer in ("a", "#/a", "/~", "/~2", "/a~"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_non_string_arguments(self) -> None:
        with self.assertRaises(TypeError):
            parse_pointer(None)
        with self.assertRaises(TypeError):
            unescape_token(1)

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
            "/text/0",
        )
        for pointer in pointers:
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(document, pointer)


class TestOperations(PatchTestCase):
    def test_add(self) -> None:
        self.assert_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}], {"a": 1, "b": 2})
        self.assert_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}], {"a": 2})
        self.assert_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}], [1, 2, 3])
        self.assert_patch([1], [{"op": "add", "path": "/1", "value": 2}], [1, 2])
        self.assert_patch([1], [{"op": "add", "path": "/-", "value": None}], [1, None])
        self.assert_patch({"a": 1}, [{"op": "add", "path": "", "value": [0]}], [0])
        self.assert_patch({}, [{"op": "add", "path": "/-", "value": 1}], {"-": 1})

    def test_remove(self) -> None:
        self.assert_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}], {"b": 2})
        self.assert_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/1"}], {"l": [1, 3]})

    def test_replace(self) -> None:
        self.assert_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 2}], {"a": 2})
        self.assert_patch([1, 2], [{"op": "replace", "path": "/1", "value": 9}], [1, 9])
        self.assert_patch({"a": 1}, [{"op": "replace", "path": "", "value": 5}], 5)

    def test_move(self) -> None:
        self.assert_patch(
            {"a": {"x": 1}, "b": {}},
            [{"op": "move", "from": "/a/x", "path": "/b/y"}],
            {"a": {}, "b": {"y": 1}},
        )
        self.assert_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/2"}], [2, 3, 1])
        self.assert_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a/b", "path": "/a"}], {"a": 1})
        self.assert_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}], {"a": 1})
        self.assert_patch({"a": 1}, [{"op": "move", "from": "", "path": ""}], {"a": 1})
        # A textual prefix that is not a token prefix is allowed.
        self.assert_patch(
            {"a": 1, "ab": {}},
            [{"op": "move", "from": "/a", "path": "/ab/c"}],
            {"ab": {"c": 1}},
        )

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
            {"a": 1},
            [{"op": "copy", "from": "", "path": "/self"}],
            {"a": 1, "self": {"a": 1}},
        )

    def test_test(self) -> None:
        document = {"n": 1, "o": {"l": [True, None, "s"]}}
        self.assert_patch(
            document,
            [
                {"op": "test", "path": "/n", "value": 1.0},
                {"op": "test", "path": "/o", "value": {"l": [True, None, "s"]}},
                {"op": "test", "path": "", "value": document},
            ],
            document,
        )

    def test_test_mismatches(self) -> None:
        cases = (
            (1, True),
            (0, False),
            (1, "1"),
            ([1, 2], [2, 1]),
            ([1], [1, 1]),
            ({"a": 1}, {"a": 1, "b": 2}),
            ([True], [1]),
            (None, 0),
        )
        for actual, expected in cases:
            with self.subTest(actual=actual, expected=expected):
                error = self.assert_fails(
                    {"v": actual}, {"op": "test", "path": "/v", "value": expected}
                )
                self.assertIsInstance(error, JsonPatchTestError)

    def test_extra_members_and_empty_patch(self) -> None:
        self.assert_patch({}, [{"op": "add", "path": "/a", "value": 1, "x": 2}], {"a": 1})
        document = {"a": []}
        result = apply_patch(document, [])
        self.assertEqual(result, document)
        self.assertIsNot(result["a"], document["a"])


class TestIsolation(unittest.TestCase):
    def test_patch_values_are_not_shared_or_mutated(self) -> None:
        patch = [
            {"op": "add", "path": "/a", "value": []},
            {"op": "add", "path": "/a/-", "value": 1},
        ]

        self.assertEqual(apply_patch({}, patch), {"a": [1]})
        self.assertEqual(patch[0]["value"], [])

    def test_shared_containers_are_patched_independently(self) -> None:
        shared: list = []

        result = apply_patch({"a": shared, "b": shared}, [{"op": "add", "path": "/a/-", "value": 1}])

        self.assertEqual(result, {"a": [1], "b": []})
        self.assertEqual(shared, [])


class TestRollback(unittest.TestCase):
    def test_failed_test_rolls_back_earlier_operations(self) -> None:
        document = {"a": [1, 2], "b": {"c": 3}}
        patch = [
            {"op": "remove", "path": "/a/0"},
            {"op": "add", "path": "/b/d", "value": 4},
            {"op": "move", "from": "/b/c", "path": "/e"},
            {"op": "test", "path": "/e", "value": 99},
        ]

        with self.assertRaises(JsonPatchTestError) as caught:
            apply_patch(document, patch)

        self.assertTrue(str(caught.exception).startswith("operation 3:"))
        self.assertEqual(document, {"a": [1, 2], "b": {"c": 3}})

    def test_failed_move_target_rolls_back_removal(self) -> None:
        document = {"a": 1}

        with self.assertRaises(JsonPatchError):
            apply_patch(document, [{"op": "move", "from": "/a", "path": "/no/parent"}])

        self.assertEqual(document, {"a": 1})


class TestErrors(PatchTestCase):
    def test_pointer_failures(self) -> None:
        document = {"a": {"b": 1}, "l": [1], "s": "text"}
        operations = (
            {"op": "add", "path": "/no/parent", "value": 1},
            {"op": "add", "path": "/s/0", "value": 1},
            {"op": "add", "path": "/l/2", "value": 1},
            {"op": "add", "path": "/l/01", "value": 1},
            {"op": "add", "path": "/l/x", "value": 1},
            {"op": "add", "path": "a", "value": 1},
            {"op": "remove", "path": "/missing"},
            {"op": "remove", "path": "/l/-"},
            {"op": "remove", "path": "/l/1"},
            {"op": "remove", "path": ""},
            {"op": "replace", "path": "/missing", "value": 1},
            {"op": "replace", "path": "/l/-", "value": 1},
            {"op": "move", "from": "/missing", "path": "/x"},
            {"op": "move", "from": "/missing", "path": "/missing"},
            {"op": "copy", "from": "/l/-", "path": "/x"},
            {"op": "test", "path": "/missing", "value": None},
        )
        for operation in operations:
            with self.subTest(operation=operation):
                error = self.assert_fails(document, operation)
                self.assertIsInstance(error.__cause__, JsonPointerError)

    def test_move_into_own_descendant(self) -> None:
        for source, path in (("/a", "/a/b/c"), ("", "/a"), ("/l/0", "/l/0/x")):
            with self.subTest(source=source, path=path):
                error = self.assert_fails(
                    {"a": {"b": {}}, "l": [{}]}, {"op": "move", "from": source, "path": path}
                )
                self.assertIn("descendant", str(error))

    def test_malformed_operations(self) -> None:
        operations = (
            None,
            [],
            {},
            {"path": "/a"},
            {"op": "merge", "path": "/a"},
            {"op": ["add"], "path": "/a"},
            {"op": "remove"},
            {"op": "remove", "path": 1},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "move", "path": "/b"},
            {"op": "copy", "path": "/b", "from": None},
        )
        for operation in operations:
            with self.subTest(operation=operation):
                self.assert_fails({"a": 1}, operation)

    def test_patch_must_be_a_list(self) -> None:
        for patch in (None, {}, "[]"):
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                apply_patch({}, patch)


if __name__ == "__main__":
    unittest.main()
