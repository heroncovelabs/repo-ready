import copy
import unittest

from repo_ready.json_patch_engine_m23_b07 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_root_pointer_is_empty(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_sequences(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_empty_token(self) -> None:
        self.assertEqual(resolve_pointer({"": 1}, "/"), 1)

    def test_rejects_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~2", "/a~", None):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolves_dicts_and_lists_without_mutation(self) -> None:
        document = {"a/b": [{"m~n": 7}]}
        snapshot = copy.deepcopy(document)
        self.assertEqual(resolve_pointer(document, "/a~1b/0/m~0n"), 7)
        self.assertEqual(document, snapshot)

    def test_resolve_errors(self) -> None:
        document = {"a": [1, 2], "s": "x"}
        for pointer in ("/missing", "/a/2", "/a/-", "/a/01", "/a/-1", "/s/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(document, pointer)


class TestOperations(unittest.TestCase):
    def test_add(self) -> None:
        document = {"a": [1, 3]}
        result = apply_patch(
            document,
            [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/b", "value": {"c": 1}},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4], "b": {"c": 1}})
        self.assertEqual(document, {"a": [1, 3]})

    def test_add_replaces_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": [1, 2, 3], "b": 1},
            [{"op": "remove", "path": "/a/1"}, {"op": "remove", "path": "/b"}],
        )
        self.assertEqual(result, {"a": [1, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": [1, 2], "b": 1},
            [
                {"op": "replace", "path": "/a/0", "value": 9},
                {"op": "replace", "path": "/b", "value": None},
            ],
        )
        self.assertEqual(result, {"a": [9, 2], "b": None})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 2}]), 2)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "c": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/d"},
                {"op": "move", "from": "/c/0", "path": "/c/-"},
                {"op": "move", "from": "/a", "path": "/a"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": [2, 3, 1], "d": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"b": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/c"},
                {"op": "add", "path": "/c/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_operation(self) -> None:
        document = {"a~b": [1, {"x": 1.0}], "f": False}
        patch = [
            {"op": "test", "path": "/a~0b", "value": [1, {"x": 1}]},
            {"op": "test", "path": "/f", "value": False},
        ]
        self.assertEqual(apply_patch(document, patch), document)

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [0]}, [{"op": "test", "path": "/a", "value": [False]}])

    def test_added_value_is_not_shared_with_patch(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class TestAtomicity(unittest.TestCase):
    def test_failed_test_rolls_back_earlier_operations(self) -> None:
        document = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(document)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2"):
            apply_patch(document, patch)
        self.assertEqual(document, snapshot)

    def test_failure_in_any_operation_leaves_input_untouched(self) -> None:
        document = {"a": {"b": 1}}
        snapshot = copy.deepcopy(document)
        with self.assertRaises(JsonPatchError):
            apply_patch(
                document,
                [{"op": "move", "from": "/a/b", "path": "/c"}, {"op": "remove", "path": "/zz"}],
            )
        self.assertEqual(document, snapshot)


class TestEdgeErrors(unittest.TestCase):
    def assert_fails(self, document, operation) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(document, [operation])

    def test_invalid_array_indices(self) -> None:
        document = {"a": [1, 2]}
        for path in ("/a/3", "/a/01", "/a/-1", "/a/+1", "/a/x"):
            with self.subTest(path=path):
                self.assert_fails(document, {"op": "add", "path": path, "value": 0})
        for op in ("remove", "replace"):
            with self.subTest(op=op):
                self.assert_fails(document, {"op": op, "path": "/a/2", "value": 0})
                self.assert_fails(document, {"op": op, "path": "/a/-", "value": 0})

    def test_missing_parent(self) -> None:
        self.assert_fails({}, {"op": "add", "path": "/a/b", "value": 1})
        self.assert_fails({"a": 1}, {"op": "add", "path": "/a/b", "value": 1})
        self.assert_fails({}, {"op": "copy", "from": "/x", "path": "/y"})

    def test_missing_targets(self) -> None:
        self.assert_fails({}, {"op": "remove", "path": "/a"})
        self.assert_fails({}, {"op": "replace", "path": "/a", "value": 1})
        self.assert_fails({}, {"op": "test", "path": "/a", "value": 1})
        self.assert_fails({}, {"op": "remove", "path": ""})

    def test_move_into_own_descendant(self) -> None:
        self.assert_fails({"a": {"b": {}}}, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assert_fails({"a": 1}, {"op": "move", "from": "", "path": "/a"})

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_malformed_operations(self) -> None:
        for operation in (
            {"op": "bogus", "path": "/a"},
            {"path": "/a"},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "move", "path": "/a"},
            {"op": "add", "path": "a", "value": 1},
            "not-an-object",
        ):
            with self.subTest(operation=operation):
                self.assert_fails({}, operation)

    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "test", "path": "", "value": {}})


if __name__ == "__main__":
    unittest.main()
