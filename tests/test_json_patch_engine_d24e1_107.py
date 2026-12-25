import copy
import unittest

from repo_ready.json_patch_engine_d24e1_107 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class ParsePointerTestCase(unittest.TestCase):
    def test_root_pointer_has_no_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_empty_tokens_are_kept(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a//b"), ["a", "", "b"])

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_rejects_invalid_escape(self) -> None:
        for pointer in ("/a~2", "/a~", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer(0)


class ResolvePointerTestCase(unittest.TestCase):
    def setUp(self) -> None:
        # Examples from RFC 6901 section 5.
        self.doc = {
            "foo": ["bar", "baz"],
            "": 0,
            "a/b": 1,
            "m~n": 8,
            " ": 7,
        }

    def test_rfc_examples(self) -> None:
        self.assertEqual(resolve_pointer(self.doc, ""), self.doc)
        self.assertEqual(resolve_pointer(self.doc, "/foo"), ["bar", "baz"])
        self.assertEqual(resolve_pointer(self.doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(self.doc, "/"), 0)
        self.assertEqual(resolve_pointer(self.doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(self.doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(self.doc, "/ "), 7)

    def test_invalid_array_indices(self) -> None:
        for pointer in ("/foo/2", "/foo/-", "/foo/01", "/foo/-1", "/foo/x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(self.doc, pointer)

    def test_missing_member_and_scalar_traversal(self) -> None:
        with self.assertRaises(JsonPatchError):
            resolve_pointer(self.doc, "/missing")
        with self.assertRaises(JsonPatchError):
            resolve_pointer(self.doc, "/a~1b/x")


class OperationTestCase(unittest.TestCase):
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
        doc = {"a": {"b": 1}, "list": [1, 2, 3, 4]}
        patch = [
            {"op": "move", "from": "/a/b", "path": "/c"},
            {"op": "move", "from": "/list/0", "path": "/list/3"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {}, "c": 1, "list": [2, 3, 4, 1]})

    def test_move_to_same_path_is_noop(self) -> None:
        doc = {"a": {"b": 1}}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_copy_is_independent(self) -> None:
        doc = {"a": {"b": [1]}}
        patch = [
            {"op": "copy", "from": "/a", "path": "/c"},
            {"op": "add", "path": "/c/b/-", "value": 2},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_passes(self) -> None:
        doc = {"a": [1, {"b": None}], "n": 1, "f": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": None}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/f", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": [0]}, [{"op": "test", "path": "/n", "value": [False]}])


class AtomicityTestCase(unittest.TestCase):
    def test_failed_test_rolls_back_earlier_operations(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "replace", "path": "/a/0", "value": 0},
            {"op": "test", "path": "/a/0", "value": 1},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_success_does_not_mutate_input(self) -> None:
        doc = {"a": {"b": [1]}}
        snapshot = copy.deepcopy(doc)
        result = apply_patch(doc, [{"op": "add", "path": "/a/b/-", "value": 2}])
        self.assertEqual(doc, snapshot)
        self.assertIsNot(result["a"], doc["a"])

    def test_added_value_is_copied_from_patch(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class ErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, doc, patch) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for path in ("/a/3", "/a/01", "/a/-1", "/a/x"):
            with self.subTest(path=path):
                self.assertPatchFails(doc, [{"op": "add", "path": path, "value": 0}])
        for op in ("remove", "replace"):
            with self.subTest(op=op):
                self.assertPatchFails(doc, [{"op": op, "path": "/a/2", "value": 0}])
                self.assertPatchFails(doc, [{"op": op, "path": "/a/-", "value": 0}])

    def test_missing_parent(self) -> None:
        self.assertPatchFails({"a": {}}, [{"op": "add", "path": "/x/y", "value": 1}])
        self.assertPatchFails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_missing_targets(self) -> None:
        doc = {"a": 1}
        self.assertPatchFails(doc, [{"op": "remove", "path": "/b"}])
        self.assertPatchFails(doc, [{"op": "replace", "path": "/b", "value": 1}])
        self.assertPatchFails(doc, [{"op": "move", "from": "/b", "path": "/c"}])
        self.assertPatchFails(doc, [{"op": "copy", "from": "/b", "path": "/c"}])
        self.assertPatchFails(doc, [{"op": "test", "path": "/b", "value": 1}])

    def test_cannot_remove_root(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "", "path": "/a"}])

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        for patch in (
            {"op": "add"},
            ["add"],
            [{"path": "/a"}],
            [{"op": "frobnicate", "path": "/a"}],
            [{"op": "add", "value": 1}],
            [{"op": "add", "path": "/b"}],
            [{"op": "replace", "path": "/a"}],
            [{"op": "test", "path": "/a"}],
            [{"op": "move", "path": "/b"}],
            [{"op": "copy", "path": "/b"}],
            [{"op": "add", "path": "b", "value": 1}],
        ):
            with self.subTest(patch=patch):
                self.assertPatchFails(doc, patch)


if __name__ == "__main__":
    unittest.main()
