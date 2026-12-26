import copy
import unittest

from repo_ready.json_patch_engine_d25o6a_125 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_unescapes_tilde_and_slash_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_rejects_invalid_pointers(self) -> None:
        for pointer in ("a/b", "/a~", "/a~2", "/~x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)
        with self.assertRaises(JsonPatchError):
            parse_pointer(None)  # type: ignore[arg-type]


class TestResolvePointer(unittest.TestCase):
    DOC = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, "k": {"x": None}}

    def test_rfc6901_examples(self) -> None:
        self.assertEqual(resolve_pointer(self.DOC, ""), self.DOC)
        self.assertEqual(resolve_pointer(self.DOC, "/foo/1"), "baz")
        self.assertEqual(resolve_pointer(self.DOC, "/"), 0)
        self.assertEqual(resolve_pointer(self.DOC, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(self.DOC, "/m~0n"), 8)
        self.assertIsNone(resolve_pointer(self.DOC, "/k/x"))

    def test_rejects_bad_traversal(self) -> None:
        for pointer in ("/missing", "/foo/2", "/foo/01", "/foo/-", "/foo/-1", "/m~0n/x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(self.DOC, pointer)


class TestOperations(unittest.TestCase):
    def test_add_object_member_and_array_elements(self) -> None:
        doc = {"a": [1, 3]}
        patch = [
            {"op": "add", "path": "/b", "value": {"c": 1}},
            {"op": "add", "path": "/a/1", "value": 2},
            {"op": "add", "path": "/a/-", "value": 4},
            {"op": "add", "path": "/a/4", "value": 5},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": [1, 2, 3, 4, 5], "b": {"c": 1}})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_with_escaped_key(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}])
        self.assertEqual(result, {"a/b~c": 1})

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
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": 3}]), 3)

    def test_move(self) -> None:
        doc = {"a": {"b": 1}, "list": [1, 2, 3]}
        patch = [
            {"op": "move", "from": "/a/b", "path": "/c"},
            {"op": "move", "from": "/list/0", "path": "/list/-"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_path_is_noop(self) -> None:
        doc = {"a": {"b": 1}}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy_is_independent(self) -> None:
        doc = {"a": {"b": [1]}}
        patch = [
            {"op": "copy", "from": "/a", "path": "/c"},
            {"op": "add", "path": "/c/b/-", "value": 2},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": "x"}], "n": 1, "f": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/f", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": [0]}, [{"op": "test", "path": "/n", "value": [False]}])


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 3 failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_successful_patch_does_not_mutate_input(self) -> None:
        doc = {"a": {"b": [1]}}
        value = {"v": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/a/c", "value": value}])
        self.assertEqual(doc, {"a": {"b": [1]}})
        result["a"]["c"]["v"].append(2)
        self.assertEqual(value, {"v": [1]})


class TestEdgeErrors(unittest.TestCase):
    def assert_fails(self, doc: object, operation: dict) -> None:
        original = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [operation])
        self.assertEqual(doc, original)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        self.assert_fails(doc, {"op": "add", "path": "/a/3", "value": 0})
        self.assert_fails(doc, {"op": "add", "path": "/a/01", "value": 0})
        self.assert_fails(doc, {"op": "add", "path": "/a/-1", "value": 0})
        self.assert_fails(doc, {"op": "add", "path": "/a/x", "value": 0})
        self.assert_fails(doc, {"op": "remove", "path": "/a/2"})
        self.assert_fails(doc, {"op": "remove", "path": "/a/-"})
        self.assert_fails(doc, {"op": "replace", "path": "/a/-", "value": 0})

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {"b": 1}}
        self.assert_fails(doc, {"op": "add", "path": "/x/y", "value": 0})
        self.assert_fails(doc, {"op": "add", "path": "/a/b/c", "value": 0})
        self.assert_fails(doc, {"op": "remove", "path": "/a/c"})
        self.assert_fails(doc, {"op": "replace", "path": "/c", "value": 0})
        self.assert_fails(doc, {"op": "move", "from": "/c", "path": "/d"})
        self.assert_fails(doc, {"op": "copy", "from": "/c", "path": "/d"})
        self.assert_fails(doc, {"op": "test", "path": "/c", "value": 0})
        self.assert_fails(doc, {"op": "remove", "path": ""})

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_fails(doc, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assert_fails(doc, {"op": "move", "from": "", "path": "/a/x"})

    def test_move_to_sibling_with_shared_name_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        self.assert_fails(doc, {"op": "frobnicate", "path": "/a"})
        self.assert_fails(doc, {"path": "/a"})
        self.assert_fails(doc, {"op": "add", "value": 1})
        self.assert_fails(doc, {"op": "add", "path": "/b"})
        self.assert_fails(doc, {"op": "move", "path": "/b"})
        self.assert_fails(doc, {"op": "add", "path": 5, "value": 1})
        self.assert_fails(doc, {"op": "add", "path": "b", "value": 1})
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, ["not an operation"])  # type: ignore[list-item]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, {"op": "add"})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
