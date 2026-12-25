import copy
import unittest

from repo_ready.json_patch_engine_d25o3_001 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0/"), ["a", "0", ""])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a", "/bad~2", "/trailing~"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)
        with self.assertRaises(JsonPointerError):
            parse_pointer(5)  # type: ignore[arg-type]


class TestResolvePointer(unittest.TestCase):
    DOC = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}

    def test_rfc6901_examples(self) -> None:
        self.assertEqual(resolve_pointer(self.DOC, ""), self.DOC)
        self.assertEqual(resolve_pointer(self.DOC, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(self.DOC, "/"), 0)
        self.assertEqual(resolve_pointer(self.DOC, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(self.DOC, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(self.DOC, "/ "), 7)

    def test_unresolvable_pointers(self) -> None:
        for pointer in ("/missing", "/foo/2", "/foo/-", "/foo/01", "/foo/-1", "/foo/0/x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(self.DOC, pointer)


class TestOperations(unittest.TestCase):
    def test_add_object_member_and_array_elements(self) -> None:
        doc = {"foo": ["a", "c"]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/bar", "value": 1},
                {"op": "add", "path": "/foo/1", "value": "b"},
                {"op": "add", "path": "/foo/-", "value": "d"},
                {"op": "add", "path": "/foo/4", "value": "e"},
            ],
        )
        self.assertEqual(result, {"foo": ["a", "b", "c", "d", "e"], "bar": 1})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_uses_escaped_keys(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": True}])
        self.assertEqual(result, {"a/b~c": True})

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2, 3]},
            [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}],
        )
        self.assertEqual(result, {"b": [1, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2]},
            [{"op": "replace", "path": "/a", "value": "x"}, {"op": "replace", "path": "/b/0", "value": 9}],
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

    def test_move_to_sibling_with_common_prefix_name(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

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
        doc = {"a": [1, {"b": "c"}], "n": 1, "flag": False}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "c"}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/flag", "value": False},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_keeps_booleans_distinct_from_numbers(self) -> None:
        for value in (True, 2, "1"):
            with self.subTest(value=value), self.assertRaises(JsonPatchError):
                apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": value}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": False}, [{"op": "test", "path": "/n", "value": 0}])


class TestAtomicity(unittest.TestCase):
    def test_input_is_never_mutated(self) -> None:
        doc = {"a": {"b": [1, 2]}}
        snapshot = copy.deepcopy(doc)
        value = {"nested": []}
        result = apply_patch(
            doc,
            [{"op": "add", "path": "/a/b/-", "value": value}, {"op": "remove", "path": "/a/b/0"}],
        )
        self.assertEqual(doc, snapshot)
        result["a"]["b"][-1]["nested"].append(1)
        self.assertEqual(value, {"nested": []})

    def test_rollback_after_failed_test_op(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2: test failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_rollback_after_unresolvable_path(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPointerError):
            apply_patch(doc, [{"op": "add", "path": "/b", "value": 2}, {"op": "remove", "path": "/zz"}])
        self.assertEqual(doc, {"a": 1})


class TestEdgeErrors(unittest.TestCase):
    def assert_patch_fails(self, doc: object, patch: list) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)

    def test_invalid_array_indices(self) -> None:
        for path in ("/a/3", "/a/01", "/a/-1", "/a/x", "/a/1.0"):
            with self.subTest(path=path):
                self.assert_patch_fails({"a": [1, 2]}, [{"op": "add", "path": path, "value": 0}])
        for op in ("remove", "replace"):
            with self.subTest(op=op):
                self.assert_patch_fails({"a": [1, 2]}, [{"op": op, "path": "/a/2", "value": 0}])
                self.assert_patch_fails({"a": [1, 2]}, [{"op": op, "path": "/a/-", "value": 0}])

    def test_missing_parents(self) -> None:
        self.assert_patch_fails({}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.assert_patch_fails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.assert_patch_fails({}, [{"op": "copy", "from": "/x", "path": "/y"}])
        self.assert_patch_fails({}, [{"op": "replace", "path": "/x", "value": 1}])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        with self.assertRaisesRegex(JsonPatchError, "descendant"):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertEqual(doc, {"a": {"b": {}}})
        self.assert_patch_fails(doc, [{"op": "move", "from": "", "path": "/a"}])

    def test_malformed_operations(self) -> None:
        bad_patches = [
            [{"op": "frobnicate", "path": "/a"}],
            [{"op": "add", "path": "/a"}],
            [{"op": "test", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            [{"op": "remove"}],
            [{"op": "add", "path": "a", "value": 1}],
            ["not an op"],
        ]
        for patch in bad_patches:
            with self.subTest(patch=patch):
                self.assert_patch_fails({"a": 1}, patch)

    def test_patch_must_be_a_sequence(self) -> None:
        for patch in ({"op": "remove", "path": "/a"}, "ops", None):
            with self.subTest(patch=patch):
                self.assert_patch_fails({"a": 1}, patch)  # type: ignore[arg-type]

    def test_cannot_remove_root(self) -> None:
        self.assert_patch_fails({"a": 1}, [{"op": "remove", "path": ""}])


if __name__ == "__main__":
    unittest.main()
