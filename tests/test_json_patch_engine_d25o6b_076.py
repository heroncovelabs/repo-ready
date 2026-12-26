import copy
import unittest

from repo_ready.json_patch_engine_d25o6b_076 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class JsonPointerTestCase(unittest.TestCase):
    def test_root_pointer_is_empty(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])
        self.assertEqual(parse_pointer("/"), [""])

    def test_rejects_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~2", "/a~", "/~x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    parse_pointer(pointer)

    def test_resolves_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_rejects_bad_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for pointer in ("/a/01", "/a/-", "/a/2", "/a/-1", "/a/x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    resolve_pointer(doc, pointer)

    def test_rejects_traversal_into_scalar(self) -> None:
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/a/b")


class ApplyPatchOperationsTestCase(unittest.TestCase):
    def test_add_object_member_and_array_elements(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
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
            {"a": {"x": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/b"},
                {"op": "add", "path": "/b/x/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1, 2]}})

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": None}], "t": True, "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": None}]},
            {"op": "test", "path": "/t", "value": True},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": True}])

    def test_escaped_paths(self) -> None:
        result = apply_patch(
            {"a/b": 1},
            [
                {"op": "move", "from": "/a~1b", "path": "/m~0n"},
                {"op": "add", "path": "/~01", "value": 2},
            ],
        )
        self.assertEqual(result, {"m~n": 1, "~1": 2})


class ApplyPatchAtomicityTestCase(unittest.TestCase):
    def test_input_document_and_patch_not_mutated(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        value = {"nested": [1]}
        patch = [
            {"op": "add", "path": "/a/-", "value": value},
            {"op": "remove", "path": "/b/c"},
        ]
        snapshot = copy.deepcopy(doc)
        patch_snapshot = copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        result["a"][2]["nested"].append(2)
        self.assertEqual(doc, snapshot)
        self.assertEqual(patch, patch_snapshot)

    def test_failed_test_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failure_midway_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": 1}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPointerError):
            apply_patch(
                doc,
                [
                    {"op": "replace", "path": "/a/b", "value": 2},
                    {"op": "remove", "path": "/missing"},
                ],
            )
        self.assertEqual(doc, snapshot)


class ApplyPatchErrorsTestCase(unittest.TestCase):
    def assertPatchFails(self, doc: object, operation: dict, error: type = JsonPatchError) -> None:
        with self.assertRaises(error):
            apply_patch(doc, [operation])

    def test_missing_parent(self) -> None:
        self.assertPatchFails({}, {"op": "add", "path": "/a/b", "value": 1}, JsonPointerError)
        self.assertPatchFails({"a": 1}, {"op": "add", "path": "/a/b", "value": 1}, JsonPointerError)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        self.assertPatchFails(doc, {"op": "add", "path": "/a/3", "value": 0}, JsonPointerError)
        self.assertPatchFails(doc, {"op": "add", "path": "/a/01", "value": 0}, JsonPointerError)
        self.assertPatchFails(doc, {"op": "remove", "path": "/a/2"}, JsonPointerError)
        self.assertPatchFails(doc, {"op": "remove", "path": "/a/-"}, JsonPointerError)
        self.assertPatchFails(doc, {"op": "replace", "path": "/a/-", "value": 0}, JsonPointerError)

    def test_missing_targets(self) -> None:
        self.assertPatchFails({}, {"op": "remove", "path": "/a"}, JsonPointerError)
        self.assertPatchFails({}, {"op": "replace", "path": "/a", "value": 1}, JsonPointerError)
        self.assertPatchFails({}, {"op": "test", "path": "/a", "value": 1}, JsonPointerError)
        self.assertPatchFails({}, {"op": "move", "from": "/a", "path": "/b"}, JsonPointerError)
        self.assertPatchFails({}, {"op": "copy", "from": "/a", "path": "/b"}, JsonPointerError)

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assertPatchFails(doc, {"op": "move", "from": "", "path": "/x"})

    def test_move_to_sibling_with_shared_name_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_remove_root(self) -> None:
        self.assertPatchFails({}, {"op": "remove", "path": ""})

    def test_malformed_operations(self) -> None:
        self.assertPatchFails({}, {"op": "frobnicate", "path": "/a"})
        self.assertPatchFails({}, {"path": "/a"})
        self.assertPatchFails({}, {"op": "add", "path": "/a"})
        self.assertPatchFails({}, {"op": "move", "path": "/a"})
        self.assertPatchFails({}, {"op": "add", "path": "a", "value": 1}, JsonPointerError)
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["not-an-object"])


if __name__ == "__main__":
    unittest.main()
