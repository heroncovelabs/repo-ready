import copy
import unittest

from repo_ready.json_patch_engine_d24a6_031 import (
    JsonPatchError,
    JsonPatchTestFailed,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class JsonPointerTestCase(unittest.TestCase):
    def test_parse_unescapes_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_parse_rejects_malformed_pointers(self) -> None:
        for pointer in ("a", "/bad~2", "/trailing~"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    parse_pointer(pointer)

    def test_resolve_traverses_dicts_and_lists(self) -> None:
        doc = {"foo": ["bar", {"a/b": 1, "m~n": 2}], "": 0}
        snapshot = copy.deepcopy(doc)
        self.assertEqual(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/foo/1/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/foo/1/m~0n"), 2)
        self.assertEqual(doc, snapshot)

    def test_resolve_errors(self) -> None:
        doc = {"list": [1, 2], "n": 3}
        for pointer in ("/missing", "/list/2", "/list/01", "/list/-", "/list/x", "/n/0"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    resolve_pointer(doc, pointer)


class ApplyPatchTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/b", "value": {"c": True}},
                {"op": "add", "path": "/a~1b", "value": "slash"},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4], "b": {"c": True}, "a/b": "slash"})
        self.assertEqual(doc, {"a": [1, 3]})

    def test_add_replaces_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2, 3]},
            [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/0"}],
        )
        self.assertEqual(result, {"b": [2, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2]},
            [
                {"op": "replace", "path": "/a", "value": "x"},
                {"op": "replace", "path": "/b/1", "value": 9},
            ],
        )
        self.assertEqual(result, {"a": "x", "b": [1, 9]})
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/missing", "value": 2}])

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

    def test_copy(self) -> None:
        doc = {"a": {"b": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        result["c"]["b"].append(2)
        self.assertEqual(result["a"], {"b": [1]})
        self.assertEqual(doc, {"a": {"b": [1]}})

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": None}], "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": None}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch(doc, [{"op": "test", "path": "/n", "value": True}])

    def test_atomic_rollback_after_failed_test(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_atomic_rollback_after_pointer_error(self) -> None:
        doc = {"a": {"b": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/c", "value": 2},
            {"op": "remove", "path": "/a/missing"},
        ]
        with self.assertRaises(JsonPointerError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_add_errors(self) -> None:
        doc = {"list": [1], "n": 1}
        for path in ("/list/2", "/list/01", "/list/-1", "/missing/child", "/n/x"):
            with self.subTest(path=path):
                with self.assertRaises(JsonPointerError):
                    apply_patch(doc, [{"op": "add", "path": path, "value": 0}])

    def test_remove_rejects_end_marker(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"list": [1]}, [{"op": "remove", "path": "/list/-"}])

    def test_move_into_own_descendant_is_rejected(self) -> None:
        doc = {"a": {"b": {}}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_move_to_sibling_with_shared_name_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_malformed_operations(self) -> None:
        bad_patches = [
            "not a list",
            ["not an object"],
            [{"op": "frobnicate", "path": "/a"}],
            [{"op": "add", "value": 1}],
            [{"op": "add", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            [{"op": "test", "path": "/a"}],
            [{"op": "remove", "path": "a"}],
        ]
        for patch in bad_patches:
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError):
                    apply_patch({"a": 1}, patch)


if __name__ == "__main__":
    unittest.main()
