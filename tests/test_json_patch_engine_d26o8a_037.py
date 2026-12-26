import copy
import unittest

from repo_ready.json_patch_engine_d26o8a_037 import (
    JsonPatchError,
    JsonPatchTestError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class PatchTestCase(unittest.TestCase):
    def patched(self, document: object, *operations: dict) -> object:
        """Apply ``operations`` and check that neither input was modified."""
        original = copy.deepcopy(document)
        patch = list(operations)
        original_patch = copy.deepcopy(patch)
        result = apply_patch(document, patch)
        self.assertEqual(document, original)
        self.assertEqual(patch, original_patch)
        return result

    def assert_fails(
        self, document: object, operation: object, error: type = JsonPatchError
    ) -> None:
        original = copy.deepcopy(document)
        with self.assertRaises(error):
            apply_patch(document, [operation])
        self.assertEqual(document, original)


class TestPointer(unittest.TestCase):
    def test_unescaping_order(self) -> None:
        self.assertEqual(unescape_token("a~1b~0c"), "a/b~c")
        self.assertEqual(unescape_token("~01"), "~1")
        self.assertEqual(unescape_token("~10"), "/0")

    def test_parse(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b//0"), ["a/b", "", "0"])

    def test_resolve(self) -> None:
        document = {"a/b": [10, {"~": 20}], "": 1, "-": 2}
        original = copy.deepcopy(document)

        self.assertIs(resolve_pointer(document, ""), document)
        self.assertEqual(resolve_pointer(document, "/a~1b/1/~0"), 20)
        self.assertEqual(resolve_pointer(document, "/"), 1)
        self.assertEqual(resolve_pointer(document, "/-"), 2)
        self.assertEqual(document, original)

    def test_invalid_pointers(self) -> None:
        document = {"a": [1, 2], "s": "text"}
        pointers = (
            "a",
            "/~",
            "/~2",
            "/missing",
            "/a/2",
            "/a/-",
            "/a/-1",
            "/a/01",
            "/a/+1",
            "/a/1.0",
            "/a/ 1",
            "/a/\u0661",
            "/a/",
            "/a/" + "9" * 5000,
            "/s/0",
            None,
        )
        for pointer in pointers:
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    resolve_pointer(document, pointer)


class TestAdd(PatchTestCase):
    def test_object_and_array(self) -> None:
        result = self.patched(
            {"a": [1, 3]},
            {"op": "add", "path": "/a/1", "value": 2},
            {"op": "add", "path": "/a/3", "value": 4},
            {"op": "add", "path": "/a/-", "value": 5},
            {"op": "add", "path": "/b", "value": None},
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4, 5], "b": None})

    def test_existing_member_and_root(self) -> None:
        self.assertEqual(self.patched({"a": 1}, {"op": "add", "path": "/a", "value": 2}), {"a": 2})
        self.assertEqual(self.patched({"a": 1}, {"op": "add", "path": "", "value": [1]}), [1])

    def test_escaped_names(self) -> None:
        result = self.patched({}, {"op": "add", "path": "/a~1b~0c", "value": 1})
        self.assertEqual(result, {"a/b~c": 1})

    def test_patch_value_is_not_shared(self) -> None:
        result = self.patched(
            {},
            {"op": "add", "path": "/a", "value": []},
            {"op": "add", "path": "/a/-", "value": 1},
        )
        self.assertEqual(result, {"a": [1]})

    def test_errors(self) -> None:
        for path in ("/x/y", "/a/3", "/a/01", "/a/-/b", "/n/b"):
            with self.subTest(path=path):
                self.assert_fails(
                    {"a": [1, 2], "n": 5},
                    {"op": "add", "path": path, "value": 0},
                    JsonPointerError,
                )


class TestRemoveAndReplace(PatchTestCase):
    def test_remove(self) -> None:
        result = self.patched(
            {"a": [1, 2], "b": 3},
            {"op": "remove", "path": "/a/0"},
            {"op": "remove", "path": "/b"},
        )
        self.assertEqual(result, {"a": [2]})

    def test_replace(self) -> None:
        result = self.patched(
            {"a": [1, 2]},
            {"op": "replace", "path": "/a/1", "value": 9},
        )
        self.assertEqual(result, {"a": [1, 9]})
        self.assertEqual(self.patched([1], {"op": "replace", "path": "", "value": 2}), 2)

    def test_missing_targets(self) -> None:
        for op in ("remove", "replace"):
            for path in ("/x", "/x/y", "/a/1", "/a/-"):
                with self.subTest(op=op, path=path):
                    self.assert_fails(
                        {"a": [1]}, {"op": op, "path": path, "value": 0}, JsonPointerError
                    )

    def test_remove_root(self) -> None:
        self.assert_fails({"a": 1}, {"op": "remove", "path": ""})


class TestMoveAndCopy(PatchTestCase):
    def test_move(self) -> None:
        result = self.patched(
            {"a": {"b": 1}, "c": [1, 2, 3]},
            {"op": "move", "from": "/a/b", "path": "/d"},
            {"op": "move", "from": "/c/0", "path": "/c/-"},
        )
        self.assertEqual(result, {"a": {}, "c": [2, 3, 1], "d": 1})

    def test_move_to_ancestor_and_similar_name(self) -> None:
        self.assertEqual(
            self.patched({"a": {"b": 1}}, {"op": "move", "from": "/a/b", "path": "/a"}),
            {"a": 1},
        )
        self.assertEqual(
            self.patched({"a": 1}, {"op": "move", "from": "/a", "path": "/ab"}),
            {"ab": 1},
        )

    def test_move_to_same_location(self) -> None:
        for pointer in ("", "/a"):
            with self.subTest(pointer=pointer):
                result = self.patched({"a": 1}, {"op": "move", "from": pointer, "path": pointer})
                self.assertEqual(result, {"a": 1})
        self.assert_fails({}, {"op": "move", "from": "/x", "path": "/x"}, JsonPointerError)

    def test_move_into_descendant(self) -> None:
        for source, path in (("/a", "/a/b"), ("", "/a"), ("/l/0", "/l/0/x")):
            with self.subTest(source=source, path=path):
                self.assert_fails(
                    {"a": {}, "l": [{}, {}]}, {"op": "move", "from": source, "path": path}
                )

    def test_copy_is_independent(self) -> None:
        result = self.patched(
            {"a": {"b": []}},
            {"op": "copy", "from": "/a", "path": "/c"},
            {"op": "add", "path": "/c/b/-", "value": 1},
        )
        self.assertEqual(result, {"a": {"b": []}, "c": {"b": [1]}})

    def test_copy_into_descendant(self) -> None:
        result = self.patched({"a": 1}, {"op": "copy", "from": "", "path": "/self"})
        self.assertEqual(result, {"a": 1, "self": {"a": 1}})

    def test_aliased_input_containers_are_separated(self) -> None:
        shared: list = []
        result = apply_patch({"a": shared, "b": shared}, [{"op": "add", "path": "/a/-", "value": 1}])
        self.assertEqual(result, {"a": [1], "b": []})
        self.assertEqual(shared, [])

    def test_missing_source_or_parent(self) -> None:
        for op in ("move", "copy"):
            with self.subTest(op=op):
                self.assert_fails({}, {"op": op, "from": "/x", "path": "/y"}, JsonPointerError)
                self.assert_fails(
                    {"a": 1}, {"op": op, "from": "/a", "path": "/x/y"}, JsonPointerError
                )
                self.assert_fails({"a": 1}, {"op": op, "path": "/y"})


class TestTestOperation(PatchTestCase):
    def test_match(self) -> None:
        document = {"a": [1, {"b": None, "c": True}]}
        result = self.patched(
            document, {"op": "test", "path": "/a", "value": [1.0, {"c": True, "b": None}]}
        )
        self.assertEqual(result, document)

    def test_mismatch(self) -> None:
        cases = ((1, True), (0, False), (1, "1"), ([1, 2], [2, 1]), ({"a": 1}, {}), (None, 0))
        for actual, expected in cases:
            with self.subTest(actual=actual, expected=expected):
                self.assert_fails(
                    {"v": actual},
                    {"op": "test", "path": "/v", "value": expected},
                    JsonPatchTestError,
                )


class TestAtomicityAndValidation(PatchTestCase):
    def test_rollback_after_failed_test(self) -> None:
        document = {"a": [1, 2], "b": {"c": 3}}
        patch = [
            {"op": "add", "path": "/a/-", "value": 4},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchTestError, "operation 2"):
            apply_patch(document, patch)
        self.assertEqual(document, {"a": [1, 2], "b": {"c": 3}})

    def test_empty_patch_returns_a_copy(self) -> None:
        document = {"a": []}
        result = apply_patch(document, [])
        self.assertEqual(result, document)
        self.assertIsNot(result["a"], document["a"])

    def test_malformed_operations(self) -> None:
        operations = (
            "add",
            {},
            {"op": "add"},
            {"op": "merge", "path": "/a"},
            {"op": ["add"], "path": "/a"},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "remove", "path": 1},
            {"op": "remove", "path": "a"},
        )
        for operation in operations:
            with self.subTest(operation=operation):
                self.assert_fails({"a": 1}, operation)

    def test_patch_must_be_a_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "remove", "path": "/a"})


if __name__ == "__main__":
    unittest.main()
