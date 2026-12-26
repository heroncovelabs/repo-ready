import copy
import unittest

from repo_ready.json_patch_engine_d26o8a_137 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestJsonPointer(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0"), ["a", "0"])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a/b", "/a~", "/a~2"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_resolves_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8}
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/1"), "baz")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)

    def test_resolve_errors(self) -> None:
        doc = {"list": [1, 2], "n": 3}
        for pointer in ("/missing", "/list/2", "/list/-", "/list/01", "/list/x", "/n/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add_to_object_and_array(self) -> None:
        doc = {"a": [1, 3]}
        patch = [
            {"op": "add", "path": "/b", "value": {"c": 1}},
            {"op": "add", "path": "/a/1", "value": 2},
            {"op": "add", "path": "/a/-", "value": 4},
            {"op": "add", "path": "/a/4", "value": 5},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": [1, 2, 3, 4, 5], "b": {"c": 1}})

    def test_add_replaces_root_and_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})

    def test_remove(self) -> None:
        doc = {"a": 1, "b": [1, 2, 3]}
        patch = [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}]
        self.assertEqual(apply_patch(doc, patch), {"b": [1, 3]})

    def test_replace(self) -> None:
        doc = {"a": 1, "b": [1, 2]}
        patch = [
            {"op": "replace", "path": "/a", "value": "x"},
            {"op": "replace", "path": "/b/0", "value": None},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": "x", "b": [None, 2]})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": 7}]), 7)

    def test_replace_requires_existing_target(self) -> None:
        for path in ("/missing", "/b/2", "/b/-"):
            with self.subTest(path=path), self.assertRaises(JsonPointerError):
                apply_patch({"b": [1, 2]}, [{"op": "replace", "path": path, "value": 0}])

    def test_move(self) -> None:
        doc = {"a": {"x": 1}, "b": [1, 2, 3]}
        patch = [
            {"op": "move", "from": "/a/x", "path": "/c"},
            {"op": "move", "from": "/b/0", "path": "/b/-"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {}, "b": [2, 3, 1], "c": 1})

    def test_move_to_same_location_is_noop(self) -> None:
        doc = {"a": [1]}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy_is_independent(self) -> None:
        doc = {"a": {"x": [1]}}
        result = apply_patch(
            doc,
            [
                {"op": "copy", "from": "/a", "path": "/b"},
                {"op": "add", "path": "/b/x/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1, 2]}})

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": "c"}], "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "c"}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": True}])

    def test_escaped_paths(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        patch = [
            {"op": "move", "from": "/a~1b", "path": "/c~0d"},
            {"op": "remove", "path": "/m~0n"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"c~d": 1})


class TestAtomicity(unittest.TestCase):
    def test_failed_test_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2 failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_success_does_not_mutate_input(self) -> None:
        doc = {"a": {"b": [1]}}
        original = copy.deepcopy(doc)
        value = {"v": 1}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/b/-", "value": value},
                {"op": "remove", "path": "/a/b/0"},
            ],
        )
        self.assertEqual(doc, original)
        result["a"]["b"][0]["v"] = 99
        self.assertEqual(value, {"v": 1})


class TestEdgeErrors(unittest.TestCase):
    def assert_fails(self, doc, operation, error=JsonPatchError) -> None:
        original = copy.deepcopy(doc)
        with self.assertRaises(error):
            apply_patch(doc, [operation])
        self.assertEqual(doc, original)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for path in ("/a/3", "/a/01", "/a/-1", "/a/x", "/a/1.0"):
            with self.subTest(path=path):
                self.assert_fails(doc, {"op": "add", "path": path, "value": 0}, JsonPointerError)
        self.assert_fails(doc, {"op": "remove", "path": "/a/2"}, JsonPointerError)
        self.assert_fails(doc, {"op": "remove", "path": "/a/-"}, JsonPointerError)

    def test_missing_parent(self) -> None:
        self.assert_fails({"a": {}}, {"op": "add", "path": "/x/y", "value": 1}, JsonPointerError)
        self.assert_fails({"a": 1}, {"op": "add", "path": "/a/b", "value": 1}, JsonPointerError)
        self.assert_fails({"a": {}}, {"op": "remove", "path": "/a/b"}, JsonPointerError)
        self.assert_fails({"a": {}}, {"op": "copy", "from": "/b", "path": "/c"}, JsonPointerError)

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_fails(doc, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assert_fails(doc, {"op": "move", "from": "", "path": "/a/x"})

    def test_move_to_sibling_with_shared_name_prefix_is_allowed(self) -> None:
        doc = {"a": 1}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/ab"}]), {"ab": 1})

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        self.assert_fails(doc, {"op": "frobnicate", "path": "/a"})
        self.assert_fails(doc, {"path": "/a"})
        self.assert_fails(doc, {"op": "add", "value": 1})
        self.assert_fails(doc, {"op": "add", "path": "/b"})
        self.assert_fails(doc, {"op": "move", "path": "/b"})
        self.assert_fails(doc, {"op": "add", "path": "b", "value": 1}, JsonPointerError)
        self.assert_fails(doc, {"op": "remove", "path": ""})
        self.assert_fails(doc, "not an operation")

    def test_patch_must_be_a_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})


if __name__ == "__main__":
    unittest.main()
