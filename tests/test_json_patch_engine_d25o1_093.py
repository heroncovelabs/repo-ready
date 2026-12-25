import copy
import unittest

from repo_ready.json_patch_engine_d25o1_093 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class JsonPointerTestCase(unittest.TestCase):
    def test_parse_root_and_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_unescape_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~", "/a~2", 5):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    parse_pointer(pointer)

    def test_resolve_dicts_and_lists_without_mutation(self) -> None:
        document = {"a/b": [1, {"m~n": "x"}], "": 0}
        snapshot = copy.deepcopy(document)
        self.assertEqual(resolve_pointer(document, "/a~1b/1/m~0n"), "x")
        self.assertEqual(resolve_pointer(document, "/"), 0)
        self.assertIs(resolve_pointer(document, ""), document)
        self.assertEqual(document, snapshot)

    def test_resolve_errors(self) -> None:
        document = {"list": [1, 2], "scalar": 3}
        for pointer in ("/missing", "/list/2", "/list/-", "/list/01", "/list/x", "/scalar/a"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    resolve_pointer(document, pointer)


class JsonPatchOperationsTestCase(unittest.TestCase):
    def test_add(self) -> None:
        document = {"list": [1, 3]}
        patch = [
            {"op": "add", "path": "/new", "value": {"k": 1}},
            {"op": "add", "path": "/list/1", "value": 2},
            {"op": "add", "path": "/list/-", "value": 4},
            {"op": "add", "path": "/list/4", "value": 5},
            {"op": "add", "path": "/a~1b", "value": "slash"},
        ]
        self.assertEqual(
            apply_patch(document, patch),
            {"list": [1, 2, 3, 4, 5], "new": {"k": 1}, "a/b": "slash"},
        )

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        document = {"a": 1, "b": [1, 2, 3]}
        patch = [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}]
        self.assertEqual(apply_patch(document, patch), {"b": [1, 3]})

    def test_replace(self) -> None:
        document = {"a": 1, "b": [1, 2]}
        patch = [
            {"op": "replace", "path": "/a", "value": "x"},
            {"op": "replace", "path": "/b/1", "value": 9},
        ]
        self.assertEqual(apply_patch(document, patch), {"a": "x", "b": [1, 9]})
        self.assertEqual(apply_patch(document, [{"op": "replace", "path": "", "value": 7}]), 7)

    def test_move(self) -> None:
        document = {"a": {"b": 1}, "list": [1, 2, 3]}
        patch = [
            {"op": "move", "from": "/a/b", "path": "/c"},
            {"op": "move", "from": "/list/0", "path": "/list/-"},
            {"op": "move", "from": "/c", "path": "/c"},
        ]
        self.assertEqual(apply_patch(document, patch), {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_copy_is_independent(self) -> None:
        document = {"a": {"b": [1]}}
        result = apply_patch(
            document,
            [
                {"op": "copy", "from": "/a", "path": "/c"},
                {"op": "add", "path": "/c/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_operation(self) -> None:
        document = {"a": [1, {"b": None}], "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": None}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(document, patch), document)
        with self.assertRaises(JsonPatchError):
            apply_patch(document, [{"op": "test", "path": "/n", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch(document, [{"op": "test", "path": "/a/1/b", "value": 0}])

    def test_does_not_mutate_input_or_alias_patch_values(self) -> None:
        document = {"a": [1]}
        value = {"nested": [1]}
        patch = [{"op": "add", "path": "/v", "value": value}, {"op": "add", "path": "/a/-", "value": 2}]
        result = apply_patch(document, patch)
        self.assertEqual(document, {"a": [1]})
        result["v"]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})


class JsonPatchAtomicityTestCase(unittest.TestCase):
    def test_rollback_after_failed_test_op(self) -> None:
        document = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(document)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2: test failed"):
            apply_patch(document, patch)
        self.assertEqual(document, snapshot)

    def test_rollback_after_failed_pointer(self) -> None:
        document = {"a": {"b": 1}}
        snapshot = copy.deepcopy(document)
        patch = [
            {"op": "remove", "path": "/a/b"},
            {"op": "add", "path": "/missing/child", "value": 1},
        ]
        with self.assertRaises(JsonPointerError):
            apply_patch(document, patch)
        self.assertEqual(document, snapshot)


class JsonPatchErrorTestCase(unittest.TestCase):
    def assert_patch_error(self, document, operation) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(document, [operation])

    def test_invalid_array_indices(self) -> None:
        document = {"list": [1, 2]}
        for operation in (
            {"op": "add", "path": "/list/3", "value": 0},
            {"op": "add", "path": "/list/01", "value": 0},
            {"op": "add", "path": "/list/-1", "value": 0},
            {"op": "remove", "path": "/list/2"},
            {"op": "remove", "path": "/list/-"},
            {"op": "replace", "path": "/list/x", "value": 0},
        ):
            with self.subTest(operation=operation):
                self.assert_patch_error(document, operation)

    def test_missing_targets_and_parents(self) -> None:
        document = {"a": 1}
        for operation in (
            {"op": "add", "path": "/x/y", "value": 0},
            {"op": "add", "path": "/a/b", "value": 0},
            {"op": "remove", "path": "/missing"},
            {"op": "replace", "path": "/missing", "value": 0},
            {"op": "move", "from": "/missing", "path": "/b"},
            {"op": "copy", "from": "/a", "path": "/x/y"},
            {"op": "remove", "path": ""},
        ):
            with self.subTest(operation=operation):
                self.assert_patch_error(document, operation)

    def test_move_into_own_descendant(self) -> None:
        document = {"a": {"b": {}}}
        self.assert_patch_error(document, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assert_patch_error(document, {"op": "move", "from": "", "path": "/a/x"})

    def test_malformed_operations(self) -> None:
        for patch in ({"op": "add"}, "not a patch"):
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                apply_patch({}, patch)
        for operation in (
            {"op": "bogus", "path": "/a"},
            {"path": "/a"},
            {"op": "add", "path": "/a"},
            {"op": "move", "path": "/a"},
            {"op": "remove"},
            "remove",
        ):
            with self.subTest(operation=operation):
                self.assert_patch_error({"a": 1}, operation)


if __name__ == "__main__":
    unittest.main()
