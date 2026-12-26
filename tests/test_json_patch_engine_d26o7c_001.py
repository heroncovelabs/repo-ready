import copy
import unittest

from repo_ready.json_patch_engine_d26o7c_001 import (
    JsonPatchError,
    JsonPointerError,
    PatchTestFailedError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_root_pointer_has_no_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/"), ["a/b", "m~n", ""])

    def test_unescapes_tilde_one_before_tilde_zero(self) -> None:
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_rejects_invalid_escape(self) -> None:
        for pointer in ("/a~", "/a~2", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_rejects_pointer_without_leading_slash(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_resolves_through_dicts_and_lists(self) -> None:
        document = {"a/b": [{"m~n": 1}, {"c": [True]}]}
        snapshot = copy.deepcopy(document)
        self.assertEqual(resolve_pointer(document, "/a~1b/0/m~0n"), 1)
        self.assertIs(resolve_pointer(document, "/a~1b/1/c/0"), True)
        self.assertEqual(resolve_pointer(document, ""), document)
        self.assertEqual(document, snapshot)

    def test_resolve_rejects_bad_indices_and_missing_members(self) -> None:
        document = {"list": [1, 2], "scalar": 3}
        for pointer in ("/list/2", "/list/-", "/list/01", "/list/-1", "/missing", "/scalar/x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(document, pointer)


class TestOperations(unittest.TestCase):
    def test_add_to_object_and_array(self) -> None:
        document = {"list": [1, 3]}
        result = apply_patch(
            document,
            [
                {"op": "add", "path": "/name", "value": "x"},
                {"op": "add", "path": "/list/1", "value": 2},
                {"op": "add", "path": "/list/-", "value": 4},
                {"op": "add", "path": "/list/4", "value": 5},
            ],
        )
        self.assertEqual(result, {"name": "x", "list": [1, 2, 3, 4, 5]})
        self.assertEqual(document, {"list": [1, 3]})

    def test_add_replaces_whole_document_at_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_does_not_alias_patch_value(self) -> None:
        value = {"nested": []}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["nested"].append(1)
        self.assertEqual(value, {"nested": []})

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2, 3]},
            [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}],
        )
        self.assertEqual(result, {"b": [1, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2]},
            [{"op": "replace", "path": "/a", "value": 9}, {"op": "replace", "path": "/b/0", "value": 0}],
        )
        self.assertEqual(result, {"a": 9, "b": [0, 2]})

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"b": [1]}}, [{"op": "copy", "from": "/a", "path": "/c"}])
        result["c"]["b"].append(2)
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_passes_on_equal_value(self) -> None:
        document = {"a": [1, {"b": None}]}
        self.assertEqual(apply_patch(document, [{"op": "test", "path": "/a", "value": [1, {"b": None}]}]), document)

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(PatchTestFailedError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_escaped_paths(self) -> None:
        result = apply_patch(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "test", "path": "/a~1b", "value": 1},
                {"op": "replace", "path": "/m~0n", "value": 3},
                {"op": "add", "path": "/x~1y", "value": 4},
            ],
        )
        self.assertEqual(result, {"a/b": 1, "m~n": 3, "x/y": 4})


class TestAtomicity(unittest.TestCase):
    def test_failed_test_rolls_back_earlier_operations(self) -> None:
        document = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(document)
        with self.assertRaises(PatchTestFailedError):
            apply_patch(
                document,
                [
                    {"op": "replace", "path": "/a", "value": 2},
                    {"op": "add", "path": "/list/-", "value": 3},
                    {"op": "remove", "path": "/list/0"},
                    {"op": "test", "path": "/a", "value": 1},
                ],
            )
        self.assertEqual(document, snapshot)

    def test_failed_operation_leaves_input_untouched(self) -> None:
        document = {"a": {"b": 1}}
        with self.assertRaises(JsonPointerError):
            apply_patch(
                document,
                [{"op": "remove", "path": "/a/b"}, {"op": "remove", "path": "/missing"}],
            )
        self.assertEqual(document, {"a": {"b": 1}})


class TestErrors(unittest.TestCase):
    def test_invalid_array_indices(self) -> None:
        document = {"list": [1, 2]}
        patches = [
            {"op": "add", "path": "/list/3", "value": 0},
            {"op": "add", "path": "/list/01", "value": 0},
            {"op": "add", "path": "/list/x", "value": 0},
            {"op": "remove", "path": "/list/2"},
            {"op": "remove", "path": "/list/-"},
            {"op": "replace", "path": "/list/-1", "value": 0},
        ]
        for operation in patches:
            with self.subTest(operation=operation), self.assertRaises(JsonPointerError):
                apply_patch(document, [operation])

    def test_missing_parent(self) -> None:
        for operation in (
            {"op": "add", "path": "/missing/child", "value": 1},
            {"op": "copy", "from": "/a", "path": "/missing/child"},
            {"op": "add", "path": "/a/child", "value": 1},
        ):
            with self.subTest(operation=operation), self.assertRaises(JsonPointerError):
                apply_patch({"a": 1}, [operation])

    def test_missing_targets(self) -> None:
        for operation in (
            {"op": "remove", "path": "/missing"},
            {"op": "replace", "path": "/missing", "value": 1},
            {"op": "move", "from": "/missing", "path": "/b"},
            {"op": "copy", "from": "/missing", "path": "/b"},
            {"op": "test", "path": "/missing", "value": 1},
        ):
            with self.subTest(operation=operation), self.assertRaises(JsonPointerError):
                apply_patch({"a": 1}, [operation])

    def test_move_into_own_descendant(self) -> None:
        document = {"a": {"b": {}}}
        for path in ("/a/b", "/a/b/c"):
            with self.subTest(path=path), self.assertRaises(JsonPatchError):
                apply_patch(document, [{"op": "move", "from": "/a", "path": path}])
        with self.assertRaises(JsonPatchError):
            apply_patch(document, [{"op": "move", "from": "", "path": "/x"}])
        self.assertEqual(document, {"a": {"b": {}}})

    def test_sibling_with_shared_name_prefix_is_not_descendant(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_cannot_remove_root(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_malformed_operations(self) -> None:
        for patch in (
            {"op": "add"},
            ["not an operation"],
            [{"op": "frobnicate", "path": "/a"}],
            [{"path": "/a", "value": 1}],
            [{"op": "add", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            [{"op": "add", "path": "a", "value": 1}],
        ):
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                apply_patch({}, patch)


if __name__ == "__main__":
    unittest.main()
