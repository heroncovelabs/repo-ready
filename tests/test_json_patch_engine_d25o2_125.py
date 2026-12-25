import copy
import unittest

from repo_ready.json_patch_engine_d25o2_125 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    escape_token,
    parse_pointer,
    resolve_pointer,
)


class TestJsonPointer(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0/"), ["a", "0", ""])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])
        self.assertEqual(escape_token("~1/x"), "~01~1x")

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a/b", "/a~2", "/a~"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_resolves_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/1"), "baz")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_resolve_errors(self) -> None:
        doc = {"list": [1, 2], "scalar": 3}
        for pointer in ("/missing", "/list/2", "/list/01", "/list/-", "/list/x", "/scalar/a"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add_object_member_and_array_positions(self) -> None:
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
            [{"op": "replace", "path": "/a", "value": "x"}, {"op": "replace", "path": "/b/1", "value": 9}],
        )
        self.assertEqual(result, {"a": "x", "b": [1, 9]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
                {"op": "move", "from": "/a", "path": "/a"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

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
        doc = {"a": [1, {"b": "x"}], "flag": True, "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/flag", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/n", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": "y"}])

    def test_escaped_paths_in_operations(self) -> None:
        result = apply_patch(
            {"a/b": 1},
            [
                {"op": "move", "from": "/a~1b", "path": "/m~0n"},
                {"op": "test", "path": "/m~0n", "value": 1},
            ],
        )
        self.assertEqual(result, {"m~n": 1})


class TestAtomicity(unittest.TestCase):
    def test_caller_input_is_not_mutated(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        original = copy.deepcopy(doc)
        value = {"nested": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/b/d", "value": value}, {"op": "remove", "path": "/a/0"}])
        result["b"]["d"]["nested"].append(2)
        self.assertEqual(doc, original)
        self.assertEqual(value, {"nested": [1]})

    def test_rollback_after_failed_test_op(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2"):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_rollback_after_failed_later_operation(self) -> None:
        doc = {"a": {"b": 1}}
        original = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "add", "path": "/a/c", "value": 2}, {"op": "remove", "path": "/missing"}])
        self.assertEqual(doc, original)


class TestEdgeErrors(unittest.TestCase):
    def assert_patch_fails(self, doc: object, patch: list) -> None:
        original = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for path in ("/a/3", "/a/01", "/a/-1", "/a/x"):
            with self.subTest(path=path):
                self.assert_patch_fails(doc, [{"op": "add", "path": path, "value": 0}])
        for op in ("remove", "replace"):
            with self.subTest(op=op):
                self.assert_patch_fails(doc, [{"op": op, "path": "/a/-", "value": 0}])
                self.assert_patch_fails(doc, [{"op": op, "path": "/a/2", "value": 0}])

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": 1}
        self.assert_patch_fails(doc, [{"op": "add", "path": "/x/y", "value": 0}])
        self.assert_patch_fails(doc, [{"op": "add", "path": "/a/b", "value": 0}])
        self.assert_patch_fails(doc, [{"op": "replace", "path": "/b", "value": 0}])
        self.assert_patch_fails(doc, [{"op": "copy", "from": "/b", "path": "/c"}])
        self.assert_patch_fails(doc, [{"op": "move", "from": "/b", "path": "/c"}])
        self.assert_patch_fails(doc, [{"op": "remove", "path": ""}])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_patch_fails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assert_patch_fails(doc, [{"op": "move", "from": "", "path": "/a/x"}])

    def test_move_to_sibling_with_shared_name_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        self.assert_patch_fails(doc, [{"op": "frobnicate", "path": "/a"}])
        self.assert_patch_fails(doc, [{"op": "add", "value": 1}])
        self.assert_patch_fails(doc, [{"op": "add", "path": "/b"}])
        self.assert_patch_fails(doc, [{"op": "copy", "path": "/b"}])
        self.assert_patch_fails(doc, [{"op": "add", "path": 1, "value": 1}])
        self.assert_patch_fails(doc, [{"op": "add", "path": "b", "value": 1}])
        self.assert_patch_fails(doc, ["not an object"])
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, {"op": "add", "path": "/b", "value": 1})


if __name__ == "__main__":
    unittest.main()
