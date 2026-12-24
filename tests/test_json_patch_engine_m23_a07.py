import copy
import unittest

from repo_ready.json_patch_engine_m23_a07 import (
    JsonPatchError,
    JsonPatchTestError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PatchTestCase(unittest.TestCase):
    def assert_patch(self, document: object, patch: list, expected: object) -> None:
        """Apply ``patch`` and check the result and that the inputs are untouched."""
        original_document = copy.deepcopy(document)
        original_patch = copy.deepcopy(patch)

        self.assertEqual(apply_patch(document, patch), expected)
        self.assertEqual(document, original_document)
        self.assertEqual(patch, original_patch)

    def assert_fails(
        self, document: object, patch: list, error: type = JsonPointerError
    ) -> None:
        original = copy.deepcopy(document)
        with self.assertRaises(error):
            apply_patch(document, patch)
        self.assertEqual(document, original)


class TestPointer(unittest.TestCase):
    def test_parse(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a//0"), ["a", "", "0"])

    def test_unescaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01/~10"), ["a/b", "m~n", "~1", "/0"])

    def test_resolve(self) -> None:
        document = {"a/b": [{"m~n": 1}], "": 2}

        self.assertEqual(resolve_pointer(document, "/a~1b/0/m~0n"), 1)
        self.assertEqual(resolve_pointer(document, "/"), 2)
        self.assertIs(resolve_pointer(document, ""), document)

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "#/a", "/~", "/~2", "/a~", None, 1):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_unresolvable(self) -> None:
        document = {"list": [1], "text": "abc"}
        for pointer in ("/missing", "/list/1", "/list/-", "/list/01", "/text/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(document, pointer)


class TestAdd(PatchTestCase):
    def test_object_member(self) -> None:
        self.assert_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}], {"a": 1, "b": 2})
        self.assert_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}], {"a": 2})

    def test_array_positions(self) -> None:
        for path, expected in (
            ("/0", [9, 1, 2]),
            ("/1", [1, 9, 2]),
            ("/2", [1, 2, 9]),
            ("/-", [1, 2, 9]),
        ):
            with self.subTest(path=path):
                self.assert_patch([1, 2], [{"op": "add", "path": path, "value": 9}], expected)

    def test_root(self) -> None:
        self.assert_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}], [1])

    def test_value_is_not_aliased(self) -> None:
        patch = [
            {"op": "add", "path": "/a", "value": []},
            {"op": "add", "path": "/a/-", "value": 1},
        ]
        self.assert_patch({}, patch, {"a": [1]})

    def test_shared_containers_are_edited_independently(self) -> None:
        shared = [1]
        self.assert_patch(
            {"a": shared, "b": shared},
            [{"op": "add", "path": "/a/-", "value": 2}],
            {"a": [1, 2], "b": [1]},
        )

    def test_errors(self) -> None:
        for path in ("/x/y", "/list/2", "/list/-1", "/list/01", "/list/1.0", "/list/",
                     "/list/\u0661", "/list/" + "9" * 5000, "/n/a", "/list/-/a"):
            with self.subTest(path=path[:20]):
                self.assert_fails(
                    {"list": [1], "n": 5}, [{"op": "add", "path": path, "value": 0}]
                )


class TestRemove(PatchTestCase):
    def test_member_and_element(self) -> None:
        self.assert_patch(
            {"a": 1, "l": [1, 2, 3]},
            [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/l/1"}],
            {"l": [1, 3]},
        )

    def test_errors(self) -> None:
        for path in ("/missing", "/l/1", "/l/-", "/x/y"):
            with self.subTest(path=path):
                self.assert_fails({"l": [1]}, [{"op": "remove", "path": path}])
        self.assert_fails({}, [{"op": "remove", "path": ""}], JsonPatchError)


class TestReplace(PatchTestCase):
    def test_member_element_and_root(self) -> None:
        self.assert_patch(
            {"a": 1, "l": [1, 2]},
            [
                {"op": "replace", "path": "/a", "value": None},
                {"op": "replace", "path": "/l/0", "value": 7},
            ],
            {"a": None, "l": [7, 2]},
        )
        self.assert_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}], 3)

    def test_target_must_exist(self) -> None:
        for path in ("/missing", "/l/1", "/l/-", "/x/y"):
            with self.subTest(path=path):
                self.assert_fails({"l": [1]}, [{"op": "replace", "path": path, "value": 0}])


class TestMove(PatchTestCase):
    def test_member(self) -> None:
        self.assert_patch(
            {"a": {"b": 1}}, [{"op": "move", "from": "/a/b", "path": "/c"}], {"a": {}, "c": 1}
        )

    def test_array_reorder_uses_indices_after_removal(self) -> None:
        self.assert_patch(
            [1, 2, 3], [{"op": "move", "from": "/0", "path": "/2"}], [2, 3, 1]
        )

    def test_to_ancestor(self) -> None:
        self.assert_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a/b", "path": "/a"}], {"a": 1})

    def test_same_location_is_noop(self) -> None:
        for pointer in ("", "/a"):
            with self.subTest(pointer=pointer):
                self.assert_patch(
                    {"a": 1}, [{"op": "move", "from": pointer, "path": pointer}], {"a": 1}
                )

    def test_string_prefix_is_not_pointer_prefix(self) -> None:
        self.assert_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}], {"ab": 1})

    def test_into_own_descendant(self) -> None:
        for source, path in (("/a", "/a/b/c"), ("", "/a"), ("/l/0", "/l/0/x")):
            with self.subTest(source=source, path=path):
                self.assert_fails(
                    {"a": {"b": {}}, "l": [{}, {}]},
                    [{"op": "move", "from": source, "path": path}],
                    JsonPatchError,
                )

    def test_errors(self) -> None:
        self.assert_fails({}, [{"op": "move", "from": "/x", "path": "/y"}])
        self.assert_fails({}, [{"op": "move", "from": "/x", "path": "/x"}])
        self.assert_fails({"a": 1}, [{"op": "move", "from": "/a", "path": "/x/y"}])


class TestCopy(PatchTestCase):
    def test_copy_is_independent(self) -> None:
        self.assert_patch(
            {"a": {"l": []}},
            [
                {"op": "copy", "from": "/a", "path": "/b"},
                {"op": "add", "path": "/b/l/-", "value": 1},
            ],
            {"a": {"l": []}, "b": {"l": [1]}},
        )

    def test_into_own_descendant_is_allowed(self) -> None:
        self.assert_patch(
            {"a": 1}, [{"op": "copy", "from": "", "path": "/b"}], {"a": 1, "b": {"a": 1}}
        )

    def test_errors(self) -> None:
        self.assert_fails({}, [{"op": "copy", "from": "/x", "path": "/y"}])
        self.assert_fails([1], [{"op": "copy", "from": "/-", "path": "/0"}])


class TestTestOperation(PatchTestCase):
    def test_matching_values(self) -> None:
        document = {"a/b": [1, {"x": None, "y": True}]}
        self.assert_patch(
            document,
            [{"op": "test", "path": "/a~1b", "value": [1.0, {"y": True, "x": None}]}],
            document,
        )

    def test_mismatches(self) -> None:
        for actual, expected in (
            (1, True),
            (False, 0),
            (1, "1"),
            ([1, 2], [2, 1]),
            ([1], [1, 1]),
            ({"a": 1}, {"a": 1, "b": 2}),
            ([True], [1]),
            (None, False),
        ):
            with self.subTest(actual=actual, expected=expected):
                self.assert_fails(
                    {"v": actual},
                    [{"op": "test", "path": "/v", "value": expected}],
                    JsonPatchTestError,
                )

    def test_missing_target(self) -> None:
        self.assert_fails({}, [{"op": "test", "path": "/a", "value": None}])


class TestAtomicityAndValidation(PatchTestCase):
    def test_rollback_after_failed_test(self) -> None:
        document = {"a": {"l": [1]}, "b": 2}
        patch = [
            {"op": "add", "path": "/a/l/-", "value": 3},
            {"op": "remove", "path": "/b"},
            {"op": "test", "path": "/a/l/0", "value": 99},
        ]

        with self.assertRaisesRegex(JsonPatchTestError, "^operation 2: "):
            apply_patch(document, patch)

        self.assertEqual(document, {"a": {"l": [1]}, "b": 2})

    def test_empty_patch_returns_copy(self) -> None:
        document = {"a": [1]}

        result = apply_patch(document, [])

        self.assertEqual(result, document)
        self.assertIsNot(result["a"], document["a"])

    def test_extra_members_are_ignored(self) -> None:
        self.assert_patch({"a": 1}, [{"op": "remove", "path": "/a", "value": 5}], {})

    def test_malformed_operations(self) -> None:
        for operation in (
            None,
            {},
            {"op": "merge", "path": ""},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "move", "path": "/b"},
            {"op": "copy", "path": "/b"},
        ):
            with self.subTest(operation=operation):
                self.assert_fails({"a": 1}, [operation], JsonPatchError)

    def test_patch_must_be_a_list(self) -> None:
        for patch in (None, {}, "[]"):
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                apply_patch({}, patch)


if __name__ == "__main__":
    unittest.main()
