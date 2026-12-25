import copy
import unittest

from repo_ready.json_patch_engine_d24e1_343 import (
    JsonPatchError,
    JsonPatchTestFailed,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestJsonPointer(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0/"), ["a", "0", ""])

    def test_unescapes_tilde_sequences(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_rejects_invalid_syntax(self) -> None:
        for pointer in ("a", "/bad~2", "/trailing~"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_resolves_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "a/b": 1, "m~n": 8, "": 0}
        self.assertEqual(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/1"), "baz")
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/"), 0)

    def test_rejects_bad_array_indices(self) -> None:
        doc = {"foo": ["bar"]}
        for pointer in ("/foo/01", "/foo/-", "/foo/1", "/foo/x", "/foo/-1"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(doc, pointer)

    def test_cannot_descend_into_scalar(self) -> None:
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/a/b")


class TestOperations(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"foo": ["bar", "baz"]}
        patch = [
            {"op": "add", "path": "/foo/1", "value": "qux"},
            {"op": "add", "path": "/foo/-", "value": "end"},
            {"op": "add", "path": "/new", "value": {"x": 1}},
        ]
        self.assertEqual(
            apply_patch(doc, patch),
            {"foo": ["bar", "qux", "baz", "end"], "new": {"x": 1}},
        )

    def test_add_replaces_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        doc = {"a": 1, "b": [1, 2, 3]}
        patch = [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}]
        self.assertEqual(apply_patch(doc, patch), {"b": [1, 3]})

    def test_replace(self) -> None:
        doc = {"a": 1, "b": [1, 2]}
        patch = [
            {"op": "replace", "path": "/a", "value": "x"},
            {"op": "replace", "path": "/b/0", "value": 9},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": "x", "b": [9, 2]})

    def test_move(self) -> None:
        doc = {"foo": {"bar": "baz", "waldo": "fred"}, "qux": {"corge": "grault"}}
        patch = [{"op": "move", "from": "/foo/waldo", "path": "/qux/thud"}]
        self.assertEqual(
            apply_patch(doc, patch),
            {"foo": {"bar": "baz"}, "qux": {"corge": "grault", "thud": "fred"}},
        )

    def test_move_within_array(self) -> None:
        doc = {"foo": ["all", "grass", "cows", "eat"]}
        patch = [{"op": "move", "from": "/foo/1", "path": "/foo/3"}]
        self.assertEqual(apply_patch(doc, patch), {"foo": ["all", "cows", "eat", "grass"]})

    def test_move_to_same_path_is_noop(self) -> None:
        doc = {"a": {"b": 1}}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy_is_independent(self) -> None:
        doc = {"a": {"b": [1]}}
        result = apply_patch(
            doc,
            [
                {"op": "copy", "from": "/a", "path": "/c"},
                {"op": "add", "path": "/c/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": None}], "c~d": "e"}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": None}]},
            {"op": "test", "path": "/c~0d", "value": "e"},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_escaped_keys_are_written(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}])
        self.assertEqual(result, {"a/b~c": 1})


class TestAtomicity(unittest.TestCase):
    def test_input_never_mutated(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 3}}
        original = copy.deepcopy(doc)
        apply_patch(doc, [{"op": "remove", "path": "/a/0"}, {"op": "add", "path": "/b/d", "value": 4}])
        self.assertEqual(doc, original)

    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaises(JsonPatchTestFailed) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, original)

    def test_rollback_after_failed_remove(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPointerError):
            apply_patch(doc, [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/a"}])
        self.assertEqual(doc, {"a": 1})


class TestEdgeErrors(unittest.TestCase):
    def assert_patch_error(self, doc: object, operation: dict) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [operation])

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        self.assert_patch_error(doc, {"op": "add", "path": "/a/3", "value": 0})
        self.assert_patch_error(doc, {"op": "add", "path": "/a/01", "value": 0})
        self.assert_patch_error(doc, {"op": "remove", "path": "/a/-"})
        self.assert_patch_error(doc, {"op": "replace", "path": "/a/2", "value": 0})

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {}}
        self.assert_patch_error(doc, {"op": "add", "path": "/missing/x", "value": 1})
        self.assert_patch_error(doc, {"op": "add", "path": "/a/b/c", "value": 1})
        self.assert_patch_error(doc, {"op": "remove", "path": "/a/b"})
        self.assert_patch_error(doc, {"op": "replace", "path": "/a/b", "value": 1})
        self.assert_patch_error(doc, {"op": "test", "path": "/a/b", "value": 1})
        self.assert_patch_error(doc, {"op": "copy", "from": "/nope", "path": "/c"})
        self.assert_patch_error(doc, {"op": "move", "from": "/nope", "path": "/c"})

    def test_add_into_scalar_parent(self) -> None:
        self.assert_patch_error({"a": 1}, {"op": "add", "path": "/a/b", "value": 1})

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_patch_error(doc, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assert_patch_error(doc, {"op": "move", "from": "", "path": "/a"})

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        doc = {"a": 1, "ab": {}}
        result = apply_patch(doc, [{"op": "move", "from": "/a", "path": "/ab/x"}])
        self.assertEqual(result, {"ab": {"x": 1}})

    def test_remove_root(self) -> None:
        self.assert_patch_error({"a": 1}, {"op": "remove", "path": ""})

    def test_malformed_operations(self) -> None:
        self.assert_patch_error({}, {"op": "frobnicate", "path": "/a"})
        self.assert_patch_error({}, {"path": "/a"})
        self.assert_patch_error({}, {"op": "add", "path": "/a"})
        self.assert_patch_error({}, {"op": "move", "path": "/a"})
        self.assert_patch_error({}, {"op": "add", "path": "a", "value": 1})
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["not an object"])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})


if __name__ == "__main__":
    unittest.main()
