import copy
import unittest

from repo_ready.json_patch_engine_d25o5_001 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_root_pointer_has_no_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_empty_token_is_valid_key(self) -> None:
        self.assertEqual(resolve_pointer({"": 1}, "/"), 1)

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_rejects_invalid_escapes(self) -> None:
        for pointer in ("/a~2", "/a~", "/~~01"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolves_through_dicts_and_lists(self) -> None:
        document = {"a/b": [{"m~n": "x"}]}
        self.assertEqual(resolve_pointer(document, "/a~1b/0/m~0n"), "x")

    def test_resolve_errors(self) -> None:
        document = {"list": [1, 2], "scalar": 3}
        for pointer in ("/missing", "/list/2", "/list/01", "/list/-", "/list/x", "/scalar/a"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(document, pointer)


class TestOperations(unittest.TestCase):
    def test_add_to_object_and_array(self) -> None:
        document = {"a": [1, 3]}
        result = apply_patch(
            document,
            [
                {"op": "add", "path": "/b", "value": {"c": 1}},
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/a/4", "value": 5},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4, 5], "b": {"c": 1}})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_does_not_alias_patch_value(self) -> None:
        value = {"nested": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2, 3]},
            [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}],
        )
        self.assertEqual(result, {"b": [1, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2]},
            [{"op": "replace", "path": "/a", "value": "x"}, {"op": "replace", "path": "/b/1", "value": 9}],
        )
        self.assertEqual(result, {"a": "x", "b": [1, 9]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/2"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_path_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy(self) -> None:
        result = apply_patch({"a": {"b": [1]}}, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        result["c"]["b"].append(2)
        self.assertEqual(result["a"], {"b": [1]})

    def test_test_op(self) -> None:
        document = {"a": [1, {"b": "x"}], "n": 1, "flag": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/flag", "value": True},
        ]
        self.assertEqual(apply_patch(document, patch), document)

    def test_test_op_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": True}])

    def test_escaped_paths(self) -> None:
        result = apply_patch({"a/b": 1}, [{"op": "move", "from": "/a~1b", "path": "/m~0n"}])
        self.assertEqual(result, {"m~n": 1})


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back_and_leaves_input_untouched(self) -> None:
        document = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(document)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(document, patch)
        self.assertEqual(document, snapshot)

    def test_success_does_not_mutate_input(self) -> None:
        document = {"a": {"b": 1}}
        snapshot = copy.deepcopy(document)
        apply_patch(document, [{"op": "remove", "path": "/a/b"}])
        self.assertEqual(document, snapshot)


class TestEdgeErrors(unittest.TestCase):
    def assert_fails(self, document: object, patch: list) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(document, patch)

    def test_invalid_array_indices(self) -> None:
        document = {"list": [1, 2]}
        for path in ("/list/3", "/list/01", "/list/-1", "/list/x"):
            with self.subTest(path=path):
                self.assert_fails(document, [{"op": "add", "path": path, "value": 0}])
        for path in ("/list/2", "/list/-"):
            with self.subTest(path=path):
                self.assert_fails(document, [{"op": "remove", "path": path}])
                self.assert_fails(document, [{"op": "replace", "path": path, "value": 0}])

    def test_missing_parent(self) -> None:
        self.assert_fails({}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.assert_fails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_missing_target(self) -> None:
        self.assert_fails({}, [{"op": "remove", "path": "/a"}])
        self.assert_fails({}, [{"op": "replace", "path": "/a", "value": 1}])
        self.assert_fails({}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assert_fails({}, [{"op": "move", "from": "/a", "path": "/b"}])
        self.assert_fails({}, [{"op": "test", "path": "/a", "value": 1}])

    def test_move_into_own_descendant(self) -> None:
        document = {"a": {"b": {}}}
        self.assert_fails(document, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assert_fails(document, [{"op": "move", "from": "", "path": "/x"}])

    def test_move_to_sibling_with_shared_name_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_remove_root_is_rejected(self) -> None:
        self.assert_fails({}, [{"op": "remove", "path": ""}])

    def test_malformed_operations(self) -> None:
        for operation in (
            "add",
            {"path": "/a", "value": 1},
            {"op": "merge", "path": "/a"},
            {"op": "add", "value": 1},
            {"op": "add", "path": 1, "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "copy", "path": "/a"},
            {"op": "move", "path": "/a", "from": None},
        ):
            with self.subTest(operation=operation):
                self.assert_fails({"a": 1}, [operation])

    def test_patch_must_be_list(self) -> None:
        self.assert_fails({}, {"op": "add", "path": "/a", "value": 1})


if __name__ == "__main__":
    unittest.main()
