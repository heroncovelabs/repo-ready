import copy
import unittest

from repo_ready.json_patch_engine_d27o9b_188 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestJsonPointer(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        doc = {"a": 1}
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])
        doc = {"a/b": {"m~n": 7}, "": 0, " ": 1}
        self.assertEqual(resolve_pointer(doc, "/a~1b/m~0n"), 7)
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/ "), 1)

    def test_traverses_lists_without_mutation(self) -> None:
        doc = {"items": [{"id": 1}, {"id": 2}]}
        before = copy.deepcopy(doc)
        self.assertEqual(resolve_pointer(doc, "/items/1/id"), 2)
        self.assertEqual(doc, before)

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a", "/a~2", "/a~", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_rejects_invalid_array_indices(self) -> None:
        doc = {"xs": [1, 2]}
        for pointer in ("/xs/01", "/xs/-1", "/xs/2", "/xs/-", "/xs/a", "/xs/"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(doc, pointer)

    def test_rejects_missing_member_and_scalar_traversal(self) -> None:
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/b")
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/a/b")


class TestOperations(unittest.TestCase):
    def test_add_object_member_array_insert_and_append(self) -> None:
        doc = {"xs": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/name", "value": "x"},
                {"op": "add", "path": "/xs/1", "value": 2},
                {"op": "add", "path": "/xs/-", "value": 4},
                {"op": "add", "path": "/xs/4", "value": 5},
            ],
        )
        self.assertEqual(result, {"name": "x", "xs": [1, 2, 3, 4, 5]})
        self.assertEqual(doc, {"xs": [1, 3]})

    def test_add_replaces_root_and_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})

    def test_add_value_is_copied(self) -> None:
        value = {"nested": []}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["nested"].append(1)
        self.assertEqual(value, {"nested": []})

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": 1, "xs": [1, 2, 3]},
            [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/xs/1"}],
        )
        self.assertEqual(result, {"xs": [1, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "xs": [1, 2]},
            [{"op": "replace", "path": "/a", "value": 9}, {"op": "replace", "path": "/xs/0", "value": 0}],
        )
        self.assertEqual(result, {"a": 9, "xs": [0, 2]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "xs": [1, 2, 3]},
            [{"op": "move", "from": "/a/b", "path": "/c"}, {"op": "move", "from": "/xs/0", "path": "/xs/-"}],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "xs": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        doc = {"a": {"b": 1}}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy(self) -> None:
        result = apply_patch({"a": {"b": [1]}}, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        result["c"]["b"].append(2)
        self.assertEqual(result["a"], {"b": [1]})

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": "x"}], "n": 1.0, "flag": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/n", "value": 1},
            {"op": "test", "path": "/flag", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_keeps_booleans_distinct_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": None}, [{"op": "test", "path": "/n", "value": 0}])

    def test_escaped_paths_in_operations(self) -> None:
        result = apply_patch(
            {"a/b": 1},
            [{"op": "move", "from": "/a~1b", "path": "/c~0d"}, {"op": "test", "path": "/c~0d", "value": 1}],
        )
        self.assertEqual(result, {"c~d": 1})


class TestAtomicity(unittest.TestCase):
    def test_failed_test_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "xs": [1]}
        before = copy.deepcopy(doc)
        with self.assertRaisesRegex(JsonPatchError, "operation 2"):
            apply_patch(
                doc,
                [
                    {"op": "replace", "path": "/a", "value": 2},
                    {"op": "add", "path": "/xs/-", "value": 2},
                    {"op": "test", "path": "/a", "value": 1},
                ],
            )
        self.assertEqual(doc, before)

    def test_failure_midway_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": 1}}
        before = copy.deepcopy(doc)
        with self.assertRaises(JsonPointerError):
            apply_patch(doc, [{"op": "remove", "path": "/a/b"}, {"op": "remove", "path": "/missing"}])
        self.assertEqual(doc, before)


class TestEdgeErrors(unittest.TestCase):
    def test_missing_parent(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_invalid_array_indices(self) -> None:
        for path in ("/xs/3", "/xs/01", "/xs/-1", "/xs/x"):
            with self.subTest(path=path), self.assertRaises(JsonPointerError):
                apply_patch({"xs": [1, 2]}, [{"op": "add", "path": path, "value": 0}])
        with self.assertRaises(JsonPointerError):
            apply_patch({"xs": [1]}, [{"op": "remove", "path": "/xs/-"}])
        with self.assertRaises(JsonPointerError):
            apply_patch({"xs": [1]}, [{"op": "replace", "path": "/xs/1", "value": 0}])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        with self.assertRaisesRegex(JsonPatchError, "descendant"):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        with self.assertRaisesRegex(JsonPatchError, "descendant"):
            apply_patch(doc, [{"op": "move", "from": "", "path": "/a"}])
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_move_to_sibling_with_shared_name_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_missing_source_and_target(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "copy", "from": "/x", "path": "/y"}])
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "move", "from": "/x", "path": "/y"}])
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "replace", "path": "/x", "value": 1}])
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "test", "path": "/x", "value": 1}])

    def test_remove_root_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_malformed_operations(self) -> None:
        bad_patches = [
            "not a patch",
            [{"path": "/a"}],
            [{"op": "frobnicate", "path": "/a"}],
            [{"op": "add", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            [{"op": "remove"}],
            [{"op": "add", "path": "a", "value": 1}],
            ["remove /a"],
        ]
        for patch in bad_patches:
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                apply_patch({"a": 1}, patch)


if __name__ == "__main__":
    unittest.main()
