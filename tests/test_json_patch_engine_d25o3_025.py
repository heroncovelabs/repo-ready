import copy
import unittest

from repo_ready.json_patch_engine_d25o3_025 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0"), ["a", "0"])
        self.assertEqual(parse_pointer("/"), [""])

    def test_unescaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~", "/a~2", "/~x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)

    def test_resolve_dicts_and_lists(self) -> None:
        document = {"a/b": [1, {"m~n": "x"}], "": 0}
        self.assertEqual(resolve_pointer(document, "/a~1b/1/m~0n"), "x")
        self.assertEqual(resolve_pointer(document, "/"), 0)
        self.assertEqual(resolve_pointer(document, ""), document)

    def test_resolve_returns_copy(self) -> None:
        document = {"a": {"b": [1]}}
        resolve_pointer(document, "/a")["b"].append(2)
        self.assertEqual(document, {"a": {"b": [1]}})

    def test_resolve_errors(self) -> None:
        document = {"a": [1, 2], "s": "text"}
        for pointer in ("/missing", "/a/2", "/a/-", "/a/01", "/a/x", "/s/0"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(document, pointer)


class TestOperations(unittest.TestCase):
    def test_add(self) -> None:
        document = {"a": [1, 3]}
        result = apply_patch(
            document,
            [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/a/4", "value": 5},
                {"op": "add", "path": "/b", "value": {"c": None}},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4, 5], "b": {"c": None}})
        self.assertEqual(document, {"a": [1, 3]})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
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
                {"op": "replace", "path": "/b", "value": "x"},
            ],
        )
        self.assertEqual(result, {"a": [9, 2], "b": "x"})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)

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
        result = apply_patch(
            {"a": {"b": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/c"},
                {"op": "add", "path": "/c/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_op(self) -> None:
        document = {"a": [1, {"b": "x"}], "n": 1.0}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/n", "value": 1},
        ]
        self.assertEqual(apply_patch(document, patch), document)

    def test_test_op_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [0]}, [{"op": "test", "path": "/a", "value": [False]}])

    def test_escaped_paths(self) -> None:
        result = apply_patch(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "move", "from": "/m~0n", "path": "/x~1y"},
            ],
        )
        self.assertEqual(result, {"a/b": 10, "x/y": 2})

    def test_value_is_copied_from_patch(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back(self) -> None:
        document = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(document)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2: test failed"):
            apply_patch(document, patch)
        self.assertEqual(document, snapshot)

    def test_failure_midway_leaves_input_untouched(self) -> None:
        document = {"a": {"b": 1}}
        snapshot = copy.deepcopy(document)
        with self.assertRaises(JsonPatchError):
            apply_patch(
                document,
                [
                    {"op": "move", "from": "/a/b", "path": "/c"},
                    {"op": "remove", "path": "/missing"},
                ],
            )
        self.assertEqual(document, snapshot)


class TestErrors(unittest.TestCase):
    def assert_fails(self, document, operation) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(document, [operation])

    def test_invalid_array_indices(self) -> None:
        document = {"a": [1, 2]}
        self.assert_fails(document, {"op": "add", "path": "/a/3", "value": 0})
        self.assert_fails(document, {"op": "add", "path": "/a/01", "value": 0})
        self.assert_fails(document, {"op": "add", "path": "/a/-1", "value": 0})
        self.assert_fails(document, {"op": "replace", "path": "/a/2", "value": 0})
        self.assert_fails(document, {"op": "remove", "path": "/a/-"})
        self.assert_fails(document, {"op": "test", "path": "/a/x", "value": 1})

    def test_missing_parents_and_targets(self) -> None:
        document = {"a": {"b": 1}, "s": "text"}
        self.assert_fails(document, {"op": "add", "path": "/x/y", "value": 0})
        self.assert_fails(document, {"op": "add", "path": "/s/0", "value": 0})
        self.assert_fails(document, {"op": "remove", "path": "/a/c"})
        self.assert_fails(document, {"op": "replace", "path": "/a/c", "value": 0})
        self.assert_fails(document, {"op": "copy", "from": "/nope", "path": "/c"})
        self.assert_fails(document, {"op": "remove", "path": ""})

    def test_move_into_own_descendant(self) -> None:
        self.assert_fails({"a": {"b": {}}}, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assert_fails({"a": 1}, {"op": "move", "from": "", "path": "/a"})

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_malformed_operations(self) -> None:
        self.assert_fails({}, {"op": "bogus", "path": "/a"})
        self.assert_fails({}, {"path": "/a", "value": 1})
        self.assert_fails({}, {"op": "add", "path": "/a"})
        self.assert_fails({"a": 1}, {"op": "move", "path": "/b"})
        self.assert_fails({}, {"op": "add", "path": "a", "value": 1})
        self.assert_fails({}, "not an operation")
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})


if __name__ == "__main__":
    unittest.main()
