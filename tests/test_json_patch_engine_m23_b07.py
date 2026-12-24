import copy
import unittest

from repo_ready.json_patch_engine_m23_b07 import (
    JsonPatchError,
    JsonPointerError,
    PatchTestError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class PatchTestCase(unittest.TestCase):
    def check(self, document: object, patch: list, expected: object) -> None:
        """Apply ``patch`` and verify the result and that inputs are untouched."""
        original_document = copy.deepcopy(document)
        original_patch = copy.deepcopy(patch)

        self.assertEqual(apply_patch(document, patch), expected)
        self.assertEqual(document, original_document)
        self.assertEqual(patch, original_patch)

    def check_error(
        self, document: object, operation: object, error: type = JsonPatchError
    ) -> None:
        original = copy.deepcopy(document)
        with self.assertRaises(error):
            apply_patch(document, [operation])
        self.assertEqual(document, original)


class TestPointer(unittest.TestCase):
    def test_parse_and_unescape(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b/m~0n/0"), ["a/b", "m~n", "0"])
        self.assertEqual(unescape_token("~01"), "~1")

    def test_malformed_pointers(self) -> None:
        for pointer in ("a", "/~", "/~2", "/a~", None, 1):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_resolve_returns_a_copy(self) -> None:
        document = {"a": [{"b/c": [1]}]}

        value = resolve_pointer(document, "/a/0/b~1c")
        value.append(2)

        self.assertEqual(document, {"a": [{"b/c": [1]}]})
        self.assertEqual(resolve_pointer(document, ""), document)

    def test_resolve_errors(self) -> None:
        document = {"a": [1], "s": "text"}
        for pointer in ("/x", "/a/1", "/a/-", "/a/01", "/s/0", "/x/y"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(document, pointer)


class TestAdd(PatchTestCase):
    def test_member_and_array_positions(self) -> None:
        self.check({"a": 1}, [{"op": "add", "path": "/b", "value": 2}], {"a": 1, "b": 2})
        self.check({"a": 1}, [{"op": "add", "path": "/a", "value": 2}], {"a": 2})
        self.check([1, 3], [{"op": "add", "path": "/1", "value": 2}], [1, 2, 3])
        self.check([1], [{"op": "add", "path": "/1", "value": 2}], [1, 2])
        self.check([1], [{"op": "add", "path": "/-", "value": 2}], [1, 2])

    def test_root_and_escaped_names(self) -> None:
        self.check({"a": 1}, [{"op": "add", "path": "", "value": [0]}], [0])
        self.check(
            {},
            [{"op": "add", "path": "/a~1b~0c", "value": None}],
            {"a/b~c": None},
        )

    def test_added_value_is_not_shared_with_patch(self) -> None:
        patch = [
            {"op": "add", "path": "/a", "value": []},
            {"op": "add", "path": "/a/-", "value": 1},
        ]

        self.check({}, patch, {"a": [1]})

    def test_missing_parent_and_scalar_parent(self) -> None:
        self.check_error({}, {"op": "add", "path": "/a/b", "value": 1}, JsonPointerError)
        self.check_error({"a": 5}, {"op": "add", "path": "/a/b", "value": 1}, JsonPointerError)

    def test_invalid_indices(self) -> None:
        for token in ("2", "-1", "01", "+1", "1.0", "x", "", "\u0661", "9" * 5000):
            with self.subTest(token=token[:10]):
                self.check_error(
                    [0], {"op": "add", "path": f"/{token}", "value": 1}, JsonPointerError
                )


class TestRemoveAndReplace(PatchTestCase):
    def test_remove(self) -> None:
        self.check({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}], {"b": 2})
        self.check({"a": [1, 2, 3]}, [{"op": "remove", "path": "/a/1"}], {"a": [1, 3]})

    def test_replace(self) -> None:
        self.check({"a": 1}, [{"op": "replace", "path": "/a", "value": 2}], {"a": 2})
        self.check([1, 2], [{"op": "replace", "path": "/1", "value": 3}], [1, 3])
        self.check({"a": 1}, [{"op": "replace", "path": "", "value": 7}], 7)

    def test_missing_targets(self) -> None:
        for name in ("remove", "replace"):
            for path in ("/x", "/a/1", "/a/-", "/x/y"):
                with self.subTest(op=name, path=path):
                    self.check_error(
                        {"a": [0]}, {"op": name, "path": path, "value": 1}, JsonPointerError
                    )

    def test_remove_root_is_rejected(self) -> None:
        self.check_error({"a": 1}, {"op": "remove", "path": ""})


class TestMoveAndCopy(PatchTestCase):
    def test_move(self) -> None:
        self.check(
            {"a": {"x": 1}, "b": {}},
            [{"op": "move", "from": "/a/x", "path": "/b/y"}],
            {"a": {}, "b": {"y": 1}},
        )
        self.check([1, 2, 3], [{"op": "move", "from": "/0", "path": "/2"}], [2, 3, 1])
        self.check([1, 2], [{"op": "move", "from": "/0", "path": "/-"}], [2, 1])

    def test_move_to_same_location_and_to_ancestor(self) -> None:
        self.check({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}], {"a": 1})
        self.check({"a": 1}, [{"op": "move", "from": "", "path": ""}], {"a": 1})
        self.check({"a": {"b": 1}}, [{"op": "move", "from": "/a/b", "path": "/a"}], {"a": 1})

    def test_move_to_sibling_sharing_a_string_prefix(self) -> None:
        self.check({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}], {"ab": 1})

    def test_move_into_own_descendant(self) -> None:
        document = {"a": {"b": {}}, "l": [{}, {}]}
        for source, path in (("/a", "/a/b/c"), ("/l/0", "/l/0/x"), ("", "/a")):
            with self.subTest(source=source, path=path):
                self.check_error(document, {"op": "move", "from": source, "path": path})

    def test_copy_is_independent(self) -> None:
        self.check(
            {"a": {"n": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/b"},
                {"op": "add", "path": "/b/n/-", "value": 2},
            ],
            {"a": {"n": [1]}, "b": {"n": [1, 2]}},
        )

    def test_shared_input_containers_are_patched_separately(self) -> None:
        shared: list = []
        self.check(
            {"a": shared, "b": shared},
            [{"op": "add", "path": "/a/-", "value": 1}],
            {"a": [1], "b": []},
        )

    def test_missing_source(self) -> None:
        for name in ("move", "copy"):
            with self.subTest(op=name):
                self.check_error(
                    {}, {"op": name, "from": "/x", "path": "/x"}, JsonPointerError
                )


class TestTestOperation(PatchTestCase):
    def test_equal_values(self) -> None:
        document = {"n": 1, "o": {"a": [True, None, "s"], "b": 2}}
        self.check(
            document,
            [
                {"op": "test", "path": "/n", "value": 1.0},
                {"op": "test", "path": "/o", "value": {"b": 2, "a": [True, None, "s"]}},
                {"op": "test", "path": "", "value": document},
            ],
            document,
        )

    def test_unequal_values(self) -> None:
        cases = ((1, True), (0, False), (1, "1"), ([1, 2], [2, 1]), ([1], [1, 1]))
        for actual, expected in (*cases, ({"a": 1}, {"a": True}), (None, 0)):
            with self.subTest(actual=actual, expected=expected):
                self.check_error(
                    {"v": actual},
                    {"op": "test", "path": "/v", "value": expected},
                    PatchTestError,
                )


class TestAtomicityAndValidation(PatchTestCase):
    def test_rollback_after_failed_test(self) -> None:
        document = {"a": [1], "b": {"c": 2}}
        patch = [
            {"op": "add", "path": "/a/-", "value": 2},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]

        with self.assertRaisesRegex(PatchTestError, "^operation 2: "):
            apply_patch(document, patch)

        self.assertEqual(document, {"a": [1], "b": {"c": 2}})

    def test_empty_patch_returns_a_copy(self) -> None:
        document = {"a": []}

        result = apply_patch(document, [])

        self.assertEqual(result, document)
        self.assertIsNot(result["a"], document["a"])

    def test_malformed_operations(self) -> None:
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
            with self.subTest(operation=operation):
                self.check_error({}, operation)

    def test_patch_must_be_a_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "remove", "path": "/a"})


if __name__ == "__main__":
    unittest.main()
