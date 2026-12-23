import copy
import unittest

from repo_ready.json_patch_engine_m23_b07 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_root_pointer_has_no_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_empty_tokens_are_preserved(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("//x"), ["", "x"])

    def test_rejects_invalid_pointers(self) -> None:
        for pointer in ("a/b", "/a~2", "/a~", 5):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolves_through_dicts_and_lists(self) -> None:
        doc = {"a/b": [{"m~n": 1}, {"c": [10, 20]}]}
        self.assertEqual(resolve_pointer(doc, "/a~1b/0/m~0n"), 1)
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/c/1"), 20)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_errors(self) -> None:
        doc = {"list": [1, 2], "n": 3}
        for pointer in ("/missing", "/list/2", "/list/-", "/list/01", "/list/x", "/n/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add_member_and_array_items(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/b", "value": {"x": 1}},
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/a/4", "value": 5},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4, 5], "b": {"x": 1}})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2, 3]},
            [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}],
        )
        self.assertEqual(result, {"b": [1, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2]},
            [
                {"op": "replace", "path": "/a", "value": "x"},
                {"op": "replace", "path": "/b/0", "value": 9},
            ],
        )
        self.assertEqual(result, {"a": "x", "b": [9, 2]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 7}]), 7)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
                {"op": "move", "from": "/c", "path": "/c"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"x": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/b"},
                {"op": "add", "path": "/b/x/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1, 2]}})

    def test_test_operation(self) -> None:
        doc = {"a/b": [1, {"c": None}], "flag": True, "n": 1}
        patch = [
            {"op": "test", "path": "/a~1b", "value": [1, {"c": None}]},
            {"op": "test", "path": "/flag", "value": True},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": [0]}, [{"op": "test", "path": "/n", "value": [False]}])

    def test_escaped_paths_in_operations(self) -> None:
        result = apply_patch(
            {},
            [
                {"op": "add", "path": "/a~1b", "value": 1},
                {"op": "add", "path": "/m~0n", "value": 2},
                {"op": "move", "from": "/a~1b", "path": "/~01"},
            ],
        )
        self.assertEqual(result, {"m~n": 2, "~1": 1})


class AtomicityTestCase(unittest.TestCase):
    def test_input_is_not_mutated(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        snapshot = copy.deepcopy(doc)
        apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/1/c", "value": 3},
                {"op": "remove", "path": "/a/0"},
            ],
        )
        self.assertEqual(doc, snapshot)

    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        with self.assertRaisesRegex(JsonPatchError, "test"):
            apply_patch(
                doc,
                [
                    {"op": "replace", "path": "/a", "value": 2},
                    {"op": "add", "path": "/list/-", "value": 3},
                    {"op": "test", "path": "/a", "value": 1},
                ],
            )
        self.assertEqual(doc, snapshot)

    def test_failure_after_move_rolls_back(self) -> None:
        doc = {"a": {"b": 1}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [
                    {"op": "move", "from": "/a/b", "path": "/c"},
                    {"op": "remove", "path": "/missing"},
                ],
            )
        self.assertEqual(doc, snapshot)


class ErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, doc: object, patch: list, pattern: str = "") -> None:
        with self.assertRaisesRegex(JsonPatchError, pattern):
            apply_patch(doc, patch)

    def test_invalid_array_indices(self) -> None:
        doc = {"list": [1, 2]}
        cases = [
            {"op": "add", "path": "/list/3", "value": 0},
            {"op": "add", "path": "/list/01", "value": 0},
            {"op": "add", "path": "/list/-1", "value": 0},
            {"op": "remove", "path": "/list/2"},
            {"op": "remove", "path": "/list/-"},
            {"op": "replace", "path": "/list/x", "value": 0},
        ]
        for operation in cases:
            with self.subTest(operation=operation):
                self.assertPatchFails(doc, [operation], "index")

    def test_missing_parent(self) -> None:
        self.assertPatchFails({}, [{"op": "add", "path": "/a/b", "value": 1}], "does not exist")
        self.assertPatchFails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}], "not a container")

    def test_missing_targets(self) -> None:
        for operation in (
            {"op": "remove", "path": "/x"},
            {"op": "replace", "path": "/x", "value": 1},
            {"op": "test", "path": "/x", "value": 1},
            {"op": "move", "from": "/x", "path": "/y"},
            {"op": "copy", "from": "/x", "path": "/y"},
        ):
            with self.subTest(operation=operation):
                self.assertPatchFails({"a": 1}, [operation], "does not exist")

    def test_move_into_own_descendant(self) -> None:
        self.assertPatchFails(
            {"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}], "descendant"
        )
        self.assertPatchFails({"a": 1}, [{"op": "move", "from": "", "path": "/x"}], "descendant")

    def test_remove_root(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": ""}], "root")

    def test_malformed_operations(self) -> None:
        cases = [
            ("not a list", ""),
            (["not an object"], "object"),
            ([{"op": "frobnicate", "path": "/a"}], "unknown op"),
            ([{"path": "/a"}], "unknown op"),
            ([{"op": ["add"], "path": "/a", "value": 1}], "unknown op"),
            ([{"op": "add", "path": "/a"}], "missing 'value'"),
            ([{"op": "move", "path": "/a"}], "missing 'from'"),
            ([{"op": "remove"}], "missing 'path'"),
            ([{"op": "remove", "path": "a"}], "start with '/'"),
        ]
        for patch, pattern in cases:
            with self.subTest(patch=patch):
                self.assertPatchFails({"a": 1}, patch, pattern)


if __name__ == "__main__":
    unittest.main()
