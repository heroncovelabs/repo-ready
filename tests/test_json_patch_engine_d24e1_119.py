import copy
import unittest

from repo_ready.json_patch_engine_d24e1_119 import (
    JsonPatchError,
    JsonPatchTestError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestJsonPointer(unittest.TestCase):
    def test_root_pointer_has_no_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_empty_token_is_a_key(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(resolve_pointer({"": 7}, "/"), 7)

    def test_rejects_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~2", "/a~"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    parse_pointer(pointer)

    def test_resolves_dicts_and_lists_without_mutation(self) -> None:
        document = {"a/b": [{"c~d": 1}, 2]}
        snapshot = copy.deepcopy(document)
        self.assertEqual(resolve_pointer(document, "/a~1b/0/c~0d"), 1)
        self.assertEqual(resolve_pointer(document, ""), document)
        self.assertEqual(document, snapshot)

    def test_resolve_errors(self) -> None:
        document = {"a": [1, 2], "s": "text"}
        for pointer in ("/missing", "/a/2", "/a/01", "/a/-", "/a/x", "/s/0"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(document, pointer)


class TestOperations(unittest.TestCase):
    def test_add(self) -> None:
        document = {"list": [1, 3]}
        result = apply_patch(
            document,
            [
                {"op": "add", "path": "/list/1", "value": 2},
                {"op": "add", "path": "/list/-", "value": 4},
                {"op": "add", "path": "/new", "value": {"x": 1}},
                {"op": "add", "path": "/a~1b", "value": True},
            ],
        )
        self.assertEqual(result, {"list": [1, 2, 3, 4], "new": {"x": 1}, "a/b": True})
        self.assertEqual(document, {"list": [1, 3]})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_at_array_end_index(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2, 3]},
            [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}],
        )
        self.assertEqual(result, {"b": [1, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2]},
            [{"op": "replace", "path": "/a", "value": "x"}, {"op": "replace", "path": "/b/0", "value": 9}],
        )
        self.assertEqual(result, {"a": "x", "b": [9, 2]})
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

    def test_move_to_same_path_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"b": [1]}}, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        result["c"]["b"].append(2)
        self.assertEqual(result["a"], {"b": [1]})

    def test_test_passes_and_compares_strictly(self) -> None:
        document = {"a": [1, {"b": "x"}], "flag": True, "n": 1}
        self.assertEqual(apply_patch(document, [{"op": "test", "path": "/a", "value": [1, {"b": "x"}]}]), document)
        self.assertEqual(apply_patch(document, [{"op": "test", "path": "/n", "value": 1.0}]), document)
        with self.assertRaises(JsonPatchTestError):
            apply_patch(document, [{"op": "test", "path": "/flag", "value": 1}])

    def test_patch_values_are_not_aliased(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class TestAtomicityAndErrors(unittest.TestCase):
    def test_rollback_after_failed_test(self) -> None:
        document = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(document)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(JsonPatchTestError):
            apply_patch(document, patch)
        self.assertEqual(document, snapshot)

    def test_rollback_after_failed_operation(self) -> None:
        document = {"a": {"b": 1}}
        snapshot = copy.deepcopy(document)
        with self.assertRaises(JsonPatchError):
            apply_patch(document, [{"op": "add", "path": "/a/c", "value": 2}, {"op": "remove", "path": "/zzz"}])
        self.assertEqual(document, snapshot)

    def test_invalid_array_indices(self) -> None:
        document = {"list": [1, 2]}
        patches = [
            [{"op": "add", "path": "/list/3", "value": 0}],
            [{"op": "add", "path": "/list/01", "value": 0}],
            [{"op": "add", "path": "/list/-1", "value": 0}],
            [{"op": "remove", "path": "/list/2"}],
            [{"op": "remove", "path": "/list/-"}],
            [{"op": "replace", "path": "/list/x", "value": 0}],
        ]
        for patch in patches:
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError):
                    apply_patch(document, patch)

    def test_missing_targets_and_parents(self) -> None:
        document = {"a": {}, "s": "text"}
        patches = [
            [{"op": "add", "path": "/missing/child", "value": 1}],
            [{"op": "add", "path": "/s/child", "value": 1}],
            [{"op": "remove", "path": "/a/missing"}],
            [{"op": "replace", "path": "/a/missing", "value": 1}],
            [{"op": "copy", "from": "/missing", "path": "/b"}],
            [{"op": "move", "from": "/missing", "path": "/b"}],
            [{"op": "test", "path": "/missing", "value": None}],
        ]
        for patch in patches:
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError):
                    apply_patch(document, patch)

    def test_move_into_own_descendant_is_rejected(self) -> None:
        document = {"a": {"b": {}}}
        with self.assertRaises(JsonPatchError):
            apply_patch(document, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertEqual(document, {"a": {"b": {}}})

    def test_move_to_sibling_with_shared_name_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_remove_root_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_malformed_operations(self) -> None:
        patches = [
            [{"op": "frobnicate", "path": "/a"}],
            [{"path": "/a"}],
            [{"op": "add", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            [{"op": "add", "path": "a", "value": 1}],
            ["not an object"],
        ]
        for patch in patches:
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError):
                    apply_patch({"a": 1}, patch)
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, {"op": "remove", "path": "/a"})


if __name__ == "__main__":
    unittest.main()
