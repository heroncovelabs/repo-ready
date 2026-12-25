import copy
import unittest

from repo_ready.json_patch_engine_d25o1_057 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_root_is_empty_token_list(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_empty_token(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_rejects_bad_escape(self) -> None:
        for pointer in ("/a~", "/a~2", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolves_through_dicts_and_lists(self) -> None:
        doc = {"a/b": [{"m~n": 1}, {"x": 2}]}
        self.assertEqual(resolve_pointer(doc, "/a~1b/0/m~0n"), 1)
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/x"), 2)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_errors(self) -> None:
        doc = {"a": [1, 2], "s": "text"}
        for pointer in ("/missing", "/a/2", "/a/-", "/a/01", "/a/-1", "/s/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add_member_and_array_positions(self) -> None:
        doc = {"list": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/new", "value": {"k": True}},
                {"op": "add", "path": "/list/1", "value": 2},
                {"op": "add", "path": "/list/-", "value": 4},
                {"op": "add", "path": "/list/4", "value": 5},
            ],
        )
        self.assertEqual(result, {"list": [1, 2, 3, 4, 5], "new": {"k": True}})

    def test_add_replaces_root(self) -> None:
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
                {"op": "replace", "path": "/b/0", "value": None},
            ],
        )
        self.assertEqual(result, {"a": "x", "b": [None, 2]})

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
        doc = {"a": {"b": 1}}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"b": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/c"},
                {"op": "add", "path": "/c/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": "x"}], "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": True}])

    def test_escaped_paths(self) -> None:
        result = apply_patch(
            {"a/b": 1},
            [
                {"op": "move", "from": "/a~1b", "path": "/m~0n"},
                {"op": "add", "path": "/~1", "value": 2},
            ],
        )
        self.assertEqual(result, {"m~n": 1, "/": 2})

    def test_does_not_mutate_input_or_share_values(self) -> None:
        doc = {"a": [1, 2]}
        value = {"v": [0]}
        snapshot = copy.deepcopy(doc)
        result = apply_patch(doc, [{"op": "add", "path": "/b", "value": value}])
        self.assertEqual(doc, snapshot)
        result["b"]["v"].append(1)
        result["a"].append(3)
        self.assertEqual(value, {"v": [0]})
        self.assertEqual(doc, snapshot)


class TestAtomicityAndErrors(unittest.TestCase):
    def test_failed_test_rolls_back_earlier_ops(self) -> None:
        doc = {"a": 1, "list": [1]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/list/-", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 3},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 3 \\(test\\)"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failure_on_any_op_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": 1}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [
                    {"op": "remove", "path": "/a/b"},
                    {"op": "replace", "path": "/missing", "value": 1},
                ],
            )
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"list": [1, 2]}
        patches = [
            {"op": "add", "path": "/list/3", "value": 0},
            {"op": "add", "path": "/list/01", "value": 0},
            {"op": "add", "path": "/list/x", "value": 0},
            {"op": "add", "path": "/list/-1", "value": 0},
            {"op": "remove", "path": "/list/2"},
            {"op": "remove", "path": "/list/-"},
            {"op": "replace", "path": "/list/-", "value": 0},
            {"op": "copy", "from": "/list/5", "path": "/x"},
        ]
        for operation in patches:
            with self.subTest(operation=operation), self.assertRaises(JsonPatchError):
                apply_patch(doc, [operation])

    def test_missing_parents(self) -> None:
        doc = {"a": {}, "s": 1}
        patches = [
            {"op": "add", "path": "/missing/child", "value": 0},
            {"op": "add", "path": "/s/child", "value": 0},
            {"op": "remove", "path": "/a/missing"},
            {"op": "move", "from": "/a", "path": "/missing/a"},
            {"op": "copy", "from": "/a", "path": "/x/y/z"},
        ]
        for operation in patches:
            with self.subTest(operation=operation), self.assertRaises(JsonPatchError):
                apply_patch(doc, [operation])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        for source, path in (("/a", "/a/b"), ("/a", "/a/b/c"), ("", "/a")):
            with self.subTest(source=source), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "move", "from": source, "path": path}])
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_remove_root_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": ""}])

    def test_malformed_operations(self) -> None:
        patches = [
            "not an object",
            {"path": "/a"},
            {"op": "frobnicate", "path": "/a"},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "move", "path": "/a"},
            {"op": "copy", "from": 1, "path": "/a"},
            {"op": "add", "path": "a", "value": 1},
        ]
        for operation in patches:
            with self.subTest(operation=operation), self.assertRaises(JsonPatchError):
                apply_patch({}, [operation])

    def test_patch_must_be_a_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})


if __name__ == "__main__":
    unittest.main()
