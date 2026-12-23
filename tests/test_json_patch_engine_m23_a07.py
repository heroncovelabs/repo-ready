import copy
import unittest

from repo_ready.json_patch_engine_m23_a07 import (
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

    def assert_fails(
        self, document: object, operation: object, error: type = JsonPointerError
    ) -> None:
        original = copy.deepcopy(document)
        with self.assertRaises(error):
            apply_patch(document, [operation])
        self.assertEqual(document, original)


class TestPointer(PatchTestCase):
    def test_unescape(self) -> None:
        self.assertEqual(unescape_token("a~1b~0c"), "a/b~c")
        self.assertEqual(unescape_token("~01"), "~1")
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b//m~0n"), ["a/b", "", "m~n"])

    def test_malformed(self) -> None:
        for pointer in ("a", "/~", "/~2", "/a~", None, 1):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_resolve(self) -> None:
        document = {"a/b": [{"~": 1}], "": 2}
        self.assertEqual(resolve_pointer(document, "/a~1b/0/~0"), 1)
        self.assertEqual(resolve_pointer(document, "/"), 2)
        resolved = resolve_pointer(document, "")
        self.assertEqual(resolved, document)
        resolved["a/b"].clear()
        self.assertEqual(document, {"a/b": [{"~": 1}], "": 2})

    def test_escaped_paths_in_patch(self) -> None:
        self.assert_patch(
            {"a/b": 1, "m~n": 2},
            [{"op": "move", "from": "/a~1b", "path": "/m~0n"}],
            {"m~n": 1},
        )


class TestOperations(PatchTestCase):
    def test_add(self) -> None:
        self.assert_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}], {"a": 1, "b": 2})
        self.assert_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}], {"a": 2})
        self.assert_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}], [1, 2, 3])
        self.assert_patch([1], [{"op": "add", "path": "/1", "value": 2}], [1, 2])
        self.assert_patch([1], [{"op": "add", "path": "/-", "value": 2}], [1, 2])
        self.assert_patch({"a": 1}, [{"op": "add", "path": "", "value": [0]}], [0])

    def test_remove(self) -> None:
        self.assert_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}], {"b": 2})
        self.assert_patch([1, 2, 3], [{"op": "remove", "path": "/1"}], [1, 3])

    def test_replace(self) -> None:
        self.assert_patch({"a": [1]}, [{"op": "replace", "path": "/a/0", "value": 9}], {"a": [9]})
        self.assert_patch({"a": 1}, [{"op": "replace", "path": "", "value": None}], None)

    def test_move(self) -> None:
        self.assert_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/2"}], [2, 3, 1])
        self.assert_patch(
            {"a": {"b": 1}}, [{"op": "move", "from": "/a/b", "path": "/a"}], {"a": 1}
        )
        self.assert_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}], {"a": 1})
        self.assert_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}], {"ab": 1})

    def test_copy_is_independent(self) -> None:
        self.assert_patch(
            {"a": [1]},
            [
                {"op": "copy", "from": "/a", "path": "/b"},
                {"op": "add", "path": "/b/-", "value": 2},
            ],
            {"a": [1], "b": [1, 2]},
        )
        self.assert_patch(
            {"a": {}}, [{"op": "copy", "from": "/a", "path": "/a/b"}], {"a": {"b": {}}}
        )

    def test_test(self) -> None:
        document = {"a": [1, {"b": None}]}
        self.assert_patch(
            document, [{"op": "test", "path": "/a", "value": [1.0, {"b": None}]}], document
        )

    def test_test_mismatches(self) -> None:
        cases = [(1, True), (0, False), ("1", 1), ([1, 2], [2, 1]), ({"a": 1}, {}), ([True], [1])]
        for actual, expected in cases:
            with self.subTest(actual=actual, expected=expected):
                self.assert_fails(
                    {"v": actual},
                    {"op": "test", "path": "/v", "value": expected},
                    JsonPatchTestError,
                )

    def test_patch_values_and_aliases_are_not_shared(self) -> None:
        shared: list = []
        self.assert_patch(
            {"a": shared, "b": shared},
            [{"op": "add", "path": "/a/-", "value": 1}],
            {"a": [1], "b": []},
        )
        self.assert_patch(
            {},
            [
                {"op": "add", "path": "/a", "value": []},
                {"op": "add", "path": "/a/-", "value": 1},
            ],
            {"a": [1]},
        )


class TestAtomicity(PatchTestCase):
    def test_failed_test_discards_earlier_operations(self) -> None:
        document = {"a": {"b": [1]}}
        patch = [
            {"op": "add", "path": "/a/b/-", "value": 2},
            {"op": "remove", "path": "/a/b/0"},
            {"op": "test", "path": "/a/b/0", "value": 99},
        ]
        result = None
        with self.assertRaisesRegex(JsonPatchTestError, "^operation 2: "):
            result = apply_patch(document, patch)
        self.assertIsNone(result)
        self.assertEqual(document, {"a": {"b": [1]}})

    def test_failed_move_destination_leaves_source(self) -> None:
        self.assert_fails({"a": 1}, {"op": "move", "from": "/a", "path": "/x/y"})


class TestErrors(PatchTestCase):
    def test_invalid_array_indices(self) -> None:
        for token in ("01", "-1", "+1", "1.0", "a", "", " 1", "\u0661", "2", "9" * 5000):
            for op in ("remove", "replace", "test"):
                with self.subTest(op=op, token=token[:10]):
                    self.assert_fails([1, 2], {"op": op, "path": f"/{token}", "value": 0})
        self.assert_fails([1, 2], {"op": "add", "path": "/3", "value": 0})
        self.assert_fails([1, 2], {"op": "remove", "path": "/-"})

    def test_missing_targets_and_parents(self) -> None:
        operations = [
            {"op": "add", "path": "/x/y", "value": 1},
            {"op": "add", "path": "/s/y", "value": 1},
            {"op": "remove", "path": "/x"},
            {"op": "replace", "path": "/x", "value": 1},
            {"op": "test", "path": "/x", "value": None},
            {"op": "copy", "from": "/x", "path": "/y"},
            {"op": "move", "from": "/x", "path": "/x"},
        ]
        for operation in operations:
            with self.subTest(operation=operation):
                self.assert_fails({"s": "text"}, operation)

    def test_move_into_descendant(self) -> None:
        for source, path in (("/a", "/a/b"), ("", "/a"), ("/a", "/a/b/c")):
            with self.subTest(source=source, path=path):
                self.assert_fails(
                    {"a": {"b": {}}},
                    {"op": "move", "from": source, "path": path},
                    JsonPatchError,
                )

    def test_malformed_operations(self) -> None:
        operations = [
            "add",
            {},
            {"op": "merge", "path": "/a"},
            {"op": "remove"},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "move", "path": "/a"},
            {"op": "copy", "path": "/a"},
            {"op": "remove", "path": ""},
        ]
        for operation in operations:
            with self.subTest(operation=operation):
                self.assert_fails({"a": 1}, operation, JsonPatchError)

    def test_patch_must_be_a_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "remove", "path": "/a"})


if __name__ == "__main__":
    unittest.main()
