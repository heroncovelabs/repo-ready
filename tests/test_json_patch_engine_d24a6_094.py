import copy
import unittest

from repo_ready.json_patch_engine_d24a6_094 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class ParsePointerTest(unittest.TestCase):
    def test_root_pointer_is_empty(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_empty_tokens_are_preserved(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a//b"), ["a", "", "b"])

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_rejects_invalid_escapes(self) -> None:
        for pointer in ("/a~", "/a~2", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer(["a"])


class ResolvePointerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.doc = {"foo": ["bar", {"baz": 1}], "a/b": 2, "m~n": 3, "": 4}

    def test_traverses_dicts_and_lists(self) -> None:
        self.assertEqual(resolve_pointer(self.doc, "/foo/1/baz"), 1)
        self.assertEqual(resolve_pointer(self.doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(self.doc, ""), self.doc)

    def test_escaped_keys(self) -> None:
        self.assertEqual(resolve_pointer(self.doc, "/a~1b"), 2)
        self.assertEqual(resolve_pointer(self.doc, "/m~0n"), 3)
        self.assertEqual(resolve_pointer(self.doc, "/"), 4)

    def test_returns_copy_without_mutating_input(self) -> None:
        original = copy.deepcopy(self.doc)
        resolved = resolve_pointer(self.doc, "/foo")
        resolved.append("extra")
        self.assertEqual(self.doc, original)

    def test_invalid_traversals(self) -> None:
        for pointer in ("/missing", "/foo/2", "/foo/01", "/foo/-", "/foo/-1", "/foo/0/x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(self.doc, pointer)


class OperationsTest(unittest.TestCase):
    def test_add_object_member_and_array_elements(self) -> None:
        doc = {"list": [1, 3]}
        patch = [
            {"op": "add", "path": "/name", "value": "x"},
            {"op": "add", "path": "/list/1", "value": 2},
            {"op": "add", "path": "/list/-", "value": 4},
            {"op": "add", "path": "/list/4", "value": 5},
        ]
        self.assertEqual(apply_patch(doc, patch), {"list": [1, 2, 3, 4, 5], "name": "x"})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        doc = {"a": 1, "b": [1, 2, 3]}
        patch = [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}]
        self.assertEqual(apply_patch(doc, patch), {"b": [1, 3]})

    def test_replace(self) -> None:
        doc = {"a": 1, "b": [1, 2]}
        patch = [
            {"op": "replace", "path": "/a", "value": {"x": 1}},
            {"op": "replace", "path": "/b/0", "value": 9},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {"x": 1}, "b": [9, 2]})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_move(self) -> None:
        doc = {"a": {"b": 1}, "list": [1, 2, 3]}
        patch = [
            {"op": "move", "from": "/a/b", "path": "/c"},
            {"op": "move", "from": "/list/0", "path": "/list/-"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_onto_itself_is_noop(self) -> None:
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
        doc = {"a": [1, {"b": "c"}], "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "c"}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "test", "path": "/a", "value": {"0": 1}}])

    def test_does_not_mutate_inputs(self) -> None:
        doc = {"a": [1, 2]}
        value = {"nested": []}
        patch = [{"op": "add", "path": "/b", "value": value}]
        original_doc = copy.deepcopy(doc)
        result = apply_patch(doc, patch)
        result["b"]["nested"].append(1)
        result["a"].append(3)
        self.assertEqual(doc, original_doc)
        self.assertEqual(value, {"nested": []})


class AtomicityTest(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/list/-", "value": 2},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2: test failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_failure_midway_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": 1}}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "remove", "path": "/a/b"},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)


class EdgeErrorTest(unittest.TestCase):
    def assertPatchFails(self, doc, operation) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [operation])

    def test_invalid_array_indices(self) -> None:
        doc = {"list": [1, 2]}
        for operation in (
            {"op": "add", "path": "/list/3", "value": 0},
            {"op": "add", "path": "/list/01", "value": 0},
            {"op": "add", "path": "/list/-1", "value": 0},
            {"op": "add", "path": "/list/x", "value": 0},
            {"op": "remove", "path": "/list/2"},
            {"op": "remove", "path": "/list/-"},
            {"op": "replace", "path": "/list/-", "value": 0},
            {"op": "test", "path": "/list/5", "value": 0},
        ):
            with self.subTest(operation=operation):
                self.assertPatchFails(doc, operation)

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {"b": 1}, "s": "text"}
        for operation in (
            {"op": "add", "path": "/x/y", "value": 0},
            {"op": "add", "path": "/s/y", "value": 0},
            {"op": "remove", "path": "/a/c"},
            {"op": "replace", "path": "/a/c", "value": 0},
            {"op": "move", "from": "/a/c", "path": "/d"},
            {"op": "copy", "from": "/nope", "path": "/d"},
            {"op": "copy", "from": "/a", "path": "/x/y"},
        ):
            with self.subTest(operation=operation):
                self.assertPatchFails(doc, operation)

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assertPatchFails(doc, {"op": "move", "from": "", "path": "/a"})

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        doc = {"a": 1, "ab": {}}
        result = apply_patch(doc, [{"op": "move", "from": "/a", "path": "/ab/x"}])
        self.assertEqual(result, {"ab": {"x": 1}})

    def test_remove_root_rejected(self) -> None:
        self.assertPatchFails({"a": 1}, {"op": "remove", "path": ""})

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        for operation in (
            {"op": "frobnicate", "path": "/a"},
            {"path": "/a"},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/b"},
            {"op": "move", "path": "/b"},
            {"op": "add", "path": "b", "value": 1},
            "not an object",
        ):
            with self.subTest(operation=operation):
                self.assertPatchFails(doc, operation)

    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})


if __name__ == "__main__":
    unittest.main()
