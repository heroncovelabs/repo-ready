import copy
import unittest

from repo_ready.json_patch_engine_d25o1_005 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class JsonPointerTestCase(unittest.TestCase):
    def test_root_pointer_has_no_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_rejects_invalid_pointers(self) -> None:
        for pointer in ("a/b", "/a~2", "/a~"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolves_escaped_keys_and_array_items(self) -> None:
        doc = {"a/b": {"m~n": [10, 20]}, "": 1}
        self.assertEqual(resolve_pointer(doc, "/a~1b/m~0n/1"), 20)
        self.assertEqual(resolve_pointer(doc, "/"), 1)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_rejects_bad_array_indices(self) -> None:
        doc = {"items": [1, 2]}
        for pointer in ("/items/2", "/items/-", "/items/01", "/items/-1", "/items/x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class ApplyPatchTestCase(unittest.TestCase):
    def apply(self, doc: object, patch: list) -> object:
        original = copy.deepcopy(doc)
        result = apply_patch(doc, patch)
        self.assertEqual(doc, original, "caller's document was mutated")
        return result

    def test_add_object_member_and_array_items(self) -> None:
        doc = {"items": [1, 3]}
        patch = [
            {"op": "add", "path": "/items/1", "value": 2},
            {"op": "add", "path": "/items/-", "value": 4},
            {"op": "add", "path": "/name", "value": "x"},
        ]
        self.assertEqual(self.apply(doc, patch), {"items": [1, 2, 3, 4], "name": "x"})

    def test_add_at_root_replaces_document(self) -> None:
        self.assertEqual(self.apply({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_value_is_not_aliased_to_patch(self) -> None:
        value = {"nested": []}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["nested"].append(1)
        self.assertEqual(value, {"nested": []})

    def test_remove(self) -> None:
        doc = {"a": 1, "items": [1, 2, 3]}
        patch = [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/items/0"}]
        self.assertEqual(self.apply(doc, patch), {"items": [2, 3]})

    def test_replace(self) -> None:
        doc = {"a": 1, "items": [1, 2]}
        patch = [
            {"op": "replace", "path": "/a", "value": {"b": 2}},
            {"op": "replace", "path": "/items/1", "value": 9},
        ]
        self.assertEqual(self.apply(doc, patch), {"a": {"b": 2}, "items": [1, 9]})

    def test_replace_root(self) -> None:
        self.assertEqual(self.apply({"a": 1}, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_move(self) -> None:
        doc = {"a": {"b": 1}, "items": [1, 2, 3]}
        patch = [
            {"op": "move", "from": "/a/b", "path": "/c"},
            {"op": "move", "from": "/items/0", "path": "/items/-"},
        ]
        self.assertEqual(self.apply(doc, patch), {"a": {}, "c": 1, "items": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        doc = {"a": [1, 2]}
        self.assertEqual(self.apply(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy_is_independent(self) -> None:
        doc = {"a": {"b": [1]}}
        result = self.apply(doc, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        result["c"]["b"].append(2)
        self.assertEqual(result["a"], {"b": [1]})

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": None}], "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": None}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(self.apply(doc, patch), doc)

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": True}])

    def test_failed_test_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "items": [1]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/items/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2 failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_escaped_paths_in_operations(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        patch = [
            {"op": "replace", "path": "/a~1b", "value": 10},
            {"op": "move", "from": "/m~0n", "path": "/x~1y"},
        ]
        self.assertEqual(self.apply(doc, patch), {"a/b": 10, "x/y": 2})

    def test_invalid_array_indices(self) -> None:
        doc = {"items": [1, 2]}
        patches = [
            [{"op": "add", "path": "/items/3", "value": 0}],
            [{"op": "add", "path": "/items/01", "value": 0}],
            [{"op": "add", "path": "/items/-1", "value": 0}],
            [{"op": "remove", "path": "/items/2"}],
            [{"op": "remove", "path": "/items/-"}],
            [{"op": "replace", "path": "/items/-", "value": 0}],
        ]
        for patch in patches:
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                self.apply(doc, patch)

    def test_missing_targets_and_parents(self) -> None:
        doc = {"a": {"b": 1}, "s": "text"}
        patches = [
            [{"op": "add", "path": "/missing/child", "value": 0}],
            [{"op": "add", "path": "/s/child", "value": 0}],
            [{"op": "remove", "path": "/a/missing"}],
            [{"op": "replace", "path": "/missing", "value": 0}],
            [{"op": "copy", "from": "/missing", "path": "/c"}],
            [{"op": "move", "from": "/missing", "path": "/c"}],
            [{"op": "test", "path": "/missing", "value": 0}],
            [{"op": "remove", "path": ""}],
        ]
        for patch in patches:
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                self.apply(doc, patch)

    def test_move_into_own_descendant_is_rejected(self) -> None:
        doc = {"a": {"b": {}}}
        for target in ("/a/b", "/a/b/c"):
            with self.subTest(target=target), self.assertRaisesRegex(JsonPatchError, "descendant"):
                self.apply(doc, [{"op": "move", "from": "/a", "path": target}])

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        doc = {"a": 1}
        self.assertEqual(self.apply(doc, [{"op": "move", "from": "/a", "path": "/ab"}]), {"ab": 1})

    def test_malformed_operations(self) -> None:
        patches = [
            ["not an object"],
            [{"op": "frobnicate", "path": "/a"}],
            [{"op": "add", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            [{"op": "remove"}],
            [{"op": "remove", "path": 5}],
        ]
        for patch in patches:
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                apply_patch({"a": 1}, patch)
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})


if __name__ == "__main__":
    unittest.main()
