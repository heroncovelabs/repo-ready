import copy
import unittest

from repo_ready.json_patch_engine_d25o1_081 import (
    JsonPatchError,
    JsonPatchTestError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class PatchTestCase(unittest.TestCase):
    def apply(self, document: object, *operations: object) -> object:
        """Apply ``operations`` and check that neither input was modified."""
        patch = list(operations)
        before = copy.deepcopy((document, patch))
        try:
            return apply_patch(document, patch)
        finally:
            self.assertEqual((document, patch), before)

    def assert_fails(
        self, document: object, operation: object, error: type = JsonPatchError
    ) -> None:
        with self.assertRaises(error):
            self.apply(document, operation)


class TestPointer(PatchTestCase):
    def test_unescaping(self) -> None:
        self.assertEqual(unescape_token("a~1b~0c"), "a/b~c")
        self.assertEqual(unescape_token("~01"), "~1")
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b//m~0n"), ["a/b", "", "m~n"])

    def test_traversal(self) -> None:
        document = {"a/b": [{"~": 1}], "": 2, "-": 3}
        before = copy.deepcopy(document)

        self.assertIs(resolve_pointer(document, ""), document)
        self.assertEqual(resolve_pointer(document, "/a~1b/0/~0"), 1)
        self.assertEqual(resolve_pointer(document, "/"), 2)
        self.assertEqual(resolve_pointer(document, "/-"), 3)
        self.assertEqual(document, before)

    def test_malformed_pointers(self) -> None:
        for pointer in ("a", "#/a", "/~", "/~2", "/a~", None, 1):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer({"a": 1}, pointer)

    def test_unresolvable_pointers(self) -> None:
        document = {"list": [1, 2], "text": "abc"}
        pointers = (
            "/missing",
            "/missing/child",
            "/list/2",
            "/list/-",
            "/list/-1",
            "/list/01",
            "/list/+1",
            "/list/1.0",
            "/list/ 1",
            "/list/\u0661",
            "/list/",
            "/list/" + "9" * 5000,
            "/text/0",
        )
        for pointer in pointers:
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(document, pointer)


class TestAdd(PatchTestCase):
    def test_members_and_elements(self) -> None:
        result = self.apply(
            {"a": [1, 3]},
            {"op": "add", "path": "/a/1", "value": 2},
            {"op": "add", "path": "/a/-", "value": 5},
            {"op": "add", "path": "/a/4", "value": 6},
            {"op": "add", "path": "/m~1n", "value": None},
        )

        self.assertEqual(result, {"a": [1, 2, 3, 5, 6], "m/n": None})

    def test_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(self.apply({"a": 1}, {"op": "add", "path": "/a", "value": 2}), {"a": 2})
        self.assertEqual(self.apply({"a": 1}, {"op": "add", "path": "", "value": [1]}), [1])

    def test_errors(self) -> None:
        for path in ("/x/y", "/list/2", "/list/01", "/list/-/a", "/n/a"):
            with self.subTest(path=path):
                self.assert_fails(
                    {"list": [1], "n": 1},
                    {"op": "add", "path": path, "value": 0},
                    JsonPointerError,
                )

    def test_result_does_not_share_containers(self) -> None:
        shared = [1]
        document = {"a": shared, "b": shared}
        value = {"k": []}

        result = apply_patch(
            document,
            [{"op": "add", "path": "/a/-", "value": 2}, {"op": "add", "path": "/v", "value": value}],
        )
        result["v"]["k"].append(1)

        self.assertEqual(result["a"], [1, 2])
        self.assertEqual(result["b"], [1])
        self.assertEqual(shared, [1])
        self.assertEqual(value, {"k": []})


class TestRemoveAndReplace(PatchTestCase):
    def test_remove(self) -> None:
        result = self.apply(
            {"a": [1, 2], "b": 3},
            {"op": "remove", "path": "/a/0"},
            {"op": "remove", "path": "/b"},
        )

        self.assertEqual(result, {"a": [2]})

    def test_replace(self) -> None:
        result = self.apply(
            {"a": [1, 2]},
            {"op": "replace", "path": "/a/1", "value": 9},
        )

        self.assertEqual(result, {"a": [1, 9]})
        self.assertEqual(self.apply({"a": 1}, {"op": "replace", "path": "", "value": 7}), 7)

    def test_missing_targets(self) -> None:
        for op in ("remove", "replace"):
            for path in ("/x", "/x/y", "/list/1", "/list/-"):
                with self.subTest(op=op, path=path):
                    self.assert_fails(
                        {"list": [1]}, {"op": op, "path": path, "value": 0}, JsonPointerError
                    )

    def test_remove_root(self) -> None:
        self.assert_fails({"a": 1}, {"op": "remove", "path": ""})


class TestMoveAndCopy(PatchTestCase):
    def test_move(self) -> None:
        result = self.apply(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            {"op": "move", "from": "/a/b", "path": "/c"},
            {"op": "move", "from": "/list/0", "path": "/list/-"},
        )

        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_ancestor_and_similar_name(self) -> None:
        self.assertEqual(
            self.apply({"a": {"b": 1}}, {"op": "move", "from": "/a/b", "path": "/a"}), {"a": 1}
        )
        self.assertEqual(
            self.apply({"a": 1}, {"op": "move", "from": "/a", "path": "/ab"}), {"ab": 1}
        )

    def test_move_onto_itself(self) -> None:
        for path in ("", "/a"):
            with self.subTest(path=path):
                self.assertEqual(
                    self.apply({"a": 1}, {"op": "move", "from": path, "path": path}), {"a": 1}
                )
        self.assert_fails({}, {"op": "move", "from": "/a", "path": "/a"}, JsonPointerError)

    def test_move_into_descendant(self) -> None:
        for source, path in (("/a", "/a/b"), ("", "/a"), ("/list/0", "/list/0/x")):
            with self.subTest(source=source, path=path):
                self.assert_fails(
                    {"a": {}, "list": [{}, {}]}, {"op": "move", "from": source, "path": path}
                )

    def test_copy_is_independent(self) -> None:
        result = self.apply(
            {"a": {"x": []}},
            {"op": "copy", "from": "/a", "path": "/b"},
            {"op": "add", "path": "/b/x/-", "value": 1},
            {"op": "copy", "from": "/a", "path": "/a/self"},
        )

        self.assertEqual(result, {"a": {"x": [], "self": {"x": []}}, "b": {"x": [1]}})

    def test_missing_source_or_parent(self) -> None:
        for op in ("move", "copy"):
            for source, path in (("/x", "/y"), ("/list/-", "/y"), ("/a", "/x/y")):
                with self.subTest(op=op, source=source, path=path):
                    self.assert_fails(
                        {"a": 1, "list": []},
                        {"op": op, "from": source, "path": path},
                        JsonPointerError,
                    )


class TestTestOperation(PatchTestCase):
    def test_matching_values(self) -> None:
        document = {"n": 1, "o": {"a": [True, None, "s"], "b": 2}}

        result = self.apply(
            document,
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/o", "value": {"b": 2, "a": [True, None, "s"]}},
            {"op": "test", "path": "", "value": document},
        )

        self.assertEqual(result, document)

    def test_mismatches(self) -> None:
        cases = ((1, True), (0, False), (1, "1"), ([1, 2], [2, 1]), ([1], [True]), ({}, []))
        for actual, expected in cases:
            with self.subTest(actual=actual, expected=expected):
                self.assert_fails(
                    {"v": actual},
                    {"op": "test", "path": "/v", "value": expected},
                    JsonPatchTestError,
                )


class TestAtomicityAndValidation(PatchTestCase):
    def test_rollback_after_failed_test(self) -> None:
        document = {"a": [1], "b": {"c": 2}}

        with self.assertRaisesRegex(JsonPatchTestError, "^operation 2: "):
            self.apply(
                document,
                {"op": "add", "path": "/a/-", "value": 2},
                {"op": "remove", "path": "/b/c"},
                {"op": "test", "path": "/a/0", "value": 99},
            )

        self.assertEqual(document, {"a": [1], "b": {"c": 2}})

    def test_malformed_operations(self) -> None:
        operations = (
            "add",
            {},
            {"path": "/a"},
            {"op": "merge", "path": "/a"},
            {"op": "remove"},
            {"op": "add", "path": "/b"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "move", "path": "/b"},
            {"op": "copy", "path": "/b"},
            {"op": "remove", "path": "a"},
            {"op": "copy", "from": None, "path": "/b"},
        )
        for operation in operations:
            with self.subTest(operation=operation):
                self.assert_fails({"a": 1}, operation)

    def test_patch_must_be_a_list(self) -> None:
        for patch in (None, {}, "[]"):
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                apply_patch({}, patch)

    def test_empty_patch_returns_copy(self) -> None:
        document = {"a": []}

        result = apply_patch(document, [])

        self.assertEqual(result, document)
        self.assertIsNot(result["a"], document["a"])


if __name__ == "__main__":
    unittest.main()
