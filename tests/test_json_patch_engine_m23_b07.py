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


def op(name: str, path: str, **members: object) -> dict:
    if "source" in members:
        members["from"] = members.pop("source")
    return {"op": name, "path": path, **members}


class PatchTestCase(unittest.TestCase):
    def assert_fails(
        self, document: object, patch: list, error: type = JsonPatchError
    ) -> None:
        original = copy.deepcopy(document)
        with self.assertRaises(error):
            apply_patch(document, patch)
        self.assertEqual(document, original)


class TestPointer(PatchTestCase):
    def test_unescape(self) -> None:
        self.assertEqual(unescape_token("a~1b"), "a/b")
        self.assertEqual(unescape_token("m~0n"), "m~n")
        self.assertEqual(unescape_token("~01"), "~1")

    def test_parse(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b/0/"), ["a/b", "0", ""])

    def test_malformed(self) -> None:
        for pointer in ("a", "/~", "/~2", "/a~", None, 1):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_resolve(self) -> None:
        document = {"a/b": [10, {"m~n": 3}], "": 0}
        self.assertEqual(resolve_pointer(document, "/a~1b/1/m~0n"), 3)
        self.assertEqual(resolve_pointer(document, "/"), 0)
        self.assertEqual(resolve_pointer(document, ""), document)
        resolve_pointer(document, "/a~1b").append(1)
        self.assertEqual(document, {"a/b": [10, {"m~n": 3}], "": 0})

    def test_resolve_errors(self) -> None:
        document = {"a": [1, 2], "s": "text"}
        for pointer in ("/x", "/a/2", "/a/-", "/a/01", "/a/-1", "/a/+1", "/a/1.0",
                        "/a/\u0661", "/a/" + "9" * 5000, "/s/0", "/a/0/b"):
            with self.subTest(pointer=pointer[:20]), self.assertRaises(JsonPointerError):
                resolve_pointer(document, pointer)


class TestOperations(PatchTestCase):
    def test_add(self) -> None:
        document = {"a": [1, 3]}
        patch = [
            op("add", "/a/1", value=2),
            op("add", "/a/-", value=5),
            op("add", "/a/3", value=4),
            op("add", "/b", value={"c": None}),
        ]
        self.assertEqual(
            apply_patch(document, patch), {"a": [1, 2, 3, 4, 5], "b": {"c": None}}
        )
        self.assertEqual(document, {"a": [1, 3]})

    def test_add_and_replace_root(self) -> None:
        for name in ("add", "replace"):
            self.assertEqual(apply_patch({"a": 1}, [op(name, "", value=[1])]), [1])

    def test_remove(self) -> None:
        document = {"a": [1, 2, 3], "b": 1}
        patch = [op("remove", "/a/1"), op("remove", "/b")]
        self.assertEqual(apply_patch(document, patch), {"a": [1, 3]})
        self.assertEqual(document, {"a": [1, 2, 3], "b": 1})

    def test_replace(self) -> None:
        patch = [op("replace", "/a/0", value=9), op("replace", "/b", value=8)]
        self.assertEqual(apply_patch({"a": [1, 2], "b": 1}, patch), {"a": [9, 2], "b": 8})

    def test_move(self) -> None:
        patch = [op("move", "/b/c", source="/a")]
        self.assertEqual(apply_patch({"a": 1, "b": {}}, patch), {"b": {"c": 1}})
        patch = [op("move", "/2", source="/0")]
        self.assertEqual(apply_patch([1, 2, 3], patch), [2, 3, 1])

    def test_move_to_same_location_and_ancestor(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [op("move", "/a", source="/a")]), {"a": 1})
        self.assertEqual(apply_patch([1], [op("move", "", source="")]), [1])
        patch = [op("move", "/a", source="/a/b")]
        self.assertEqual(apply_patch({"a": {"b": 2}}, patch), {"a": 2})

    def test_move_sibling_with_shared_text_prefix(self) -> None:
        patch = [op("move", "/ab", source="/a")]
        self.assertEqual(apply_patch({"a": 1}, patch), {"ab": 1})

    def test_copy_is_independent(self) -> None:
        patch = [op("copy", "/b", source="/a"), op("add", "/b/-", value=2)]
        self.assertEqual(apply_patch({"a": [1]}, patch), {"a": [1], "b": [1, 2]})

    def test_copy_into_own_descendant(self) -> None:
        patch = [op("copy", "/a/b", source="/a")]
        self.assertEqual(apply_patch({"a": {}}, patch), {"a": {"b": {}}})

    def test_shared_input_containers_are_patched_separately(self) -> None:
        shared: list = []
        result = apply_patch({"a": shared, "b": shared}, [op("add", "/a/-", value=1)])
        self.assertEqual(result, {"a": [1], "b": []})
        self.assertEqual(shared, [])

    def test_patch_values_are_not_mutated(self) -> None:
        value: list = []
        patch = [op("add", "/a", value=value), op("add", "/a/-", value=1)]
        self.assertEqual(apply_patch({}, patch), {"a": [1]})
        self.assertEqual(value, [])

    def test_test_success(self) -> None:
        document = {"a/b": [1, {"x": None, "y": True}]}
        patch = [op("test", "/a~1b", value=[1.0, {"y": True, "x": None}])]
        self.assertEqual(apply_patch(document, patch), document)

    def test_test_mismatch(self) -> None:
        for actual, expected in ((1, True), (False, 0), ("1", 1), ([1, 2], [2, 1]),
                                 ({"a": 1}, {}), (None, False), ([True], [1])):
            with self.subTest(actual=actual, expected=expected):
                self.assert_fails(
                    {"v": actual}, [op("test", "/v", value=expected)], JsonPatchTestError
                )


class TestFailures(PatchTestCase):
    def test_rollback_after_failed_test(self) -> None:
        document = {"a": [1, 2], "b": {"c": 3}}
        patch = [
            op("add", "/a/-", value=3),
            op("remove", "/b/c"),
            op("test", "/a/0", value=99),
        ]
        with self.assertRaisesRegex(JsonPatchTestError, "operation 2"):
            apply_patch(document, patch)
        self.assertEqual(document, {"a": [1, 2], "b": {"c": 3}})

    def test_move_into_descendant(self) -> None:
        for source, path in (("/a", "/a/b/c"), ("", "/a")):
            self.assert_fails({"a": {"b": {}}}, [op("move", path, source=source)])

    def test_missing_targets_and_parents(self) -> None:
        for operation in (
            op("add", "/x/y", value=1),
            op("add", "/s/y", value=1),
            op("remove", "/x"),
            op("replace", "/x", value=1),
            op("test", "/x", value=None),
            op("move", "/y", source="/x"),
            op("move", "/x", source="/x"),
            op("move", "/x/y", source="/s"),
            op("copy", "/y", source="/x"),
        ):
            with self.subTest(operation=operation):
                self.assert_fails({"s": 1}, [operation], JsonPointerError)

    def test_invalid_array_indices(self) -> None:
        for operation in (
            op("add", "/3", value=0),
            op("add", "/01", value=0),
            op("remove", "/2"),
            op("remove", "/-"),
            op("replace", "/-", value=0),
            op("test", "/-1", value=0),
            op("copy", "/-", source="/-"),
        ):
            with self.subTest(operation=operation):
                self.assert_fails([1, 2], [operation], JsonPointerError)

    def test_remove_root(self) -> None:
        self.assert_fails({"a": 1}, [op("remove", "")])

    def test_malformed_operations(self) -> None:
        for operation in (
            "add",
            {"path": "/a"},
            {"op": "add", "value": 1},
            op("increment", "/a"),
            op("add", "/a"),
            op("replace", "/a"),
            op("test", "/a"),
            op("move", "/a"),
            op("copy", "/a"),
            op("remove", "a"),
        ):
            with self.subTest(operation=operation):
                self.assert_fails({"a": 1}, [operation])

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
