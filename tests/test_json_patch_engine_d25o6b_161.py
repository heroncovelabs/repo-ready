import copy
import unittest

from repo_ready.json_patch_engine_d25o6b_161 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])

    def test_decodes_tilde_one_after_tilde_zero(self) -> None:
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_empty_tokens_are_kept(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a//b"), ["a", "", "b"])

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_rejects_invalid_escapes(self) -> None:
        for pointer in ("/a~2", "/a~", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer(0)  # type: ignore[arg-type]


class TestResolvePointer(unittest.TestCase):
    DOC = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, "k\"l": 6}

    def test_rfc6901_examples(self) -> None:
        self.assertEqual(resolve_pointer(self.DOC, ""), self.DOC)
        self.assertEqual(resolve_pointer(self.DOC, "/foo"), ["bar", "baz"])
        self.assertEqual(resolve_pointer(self.DOC, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(self.DOC, "/"), 0)
        self.assertEqual(resolve_pointer(self.DOC, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(self.DOC, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(self.DOC, '/k"l'), 6)

    def test_rejects_bad_array_indices(self) -> None:
        for pointer in ("/foo/2", "/foo/-", "/foo/01", "/foo/-1", "/foo/x", "/foo/"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(self.DOC, pointer)

    def test_rejects_missing_member_and_scalar_traversal(self) -> None:
        with self.assertRaises(JsonPatchError):
            resolve_pointer(self.DOC, "/missing")
        with self.assertRaises(JsonPatchError):
            resolve_pointer(self.DOC, "/foo/0/x")


class TestOperations(unittest.TestCase):
    def test_add_object_member(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}])
        self.assertEqual(result, {"a": 1, "b": 2})

    def test_add_replaces_existing_member(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}])
        self.assertEqual(result, {"a": 2})

    def test_add_inserts_and_appends_to_array(self) -> None:
        patch = [
            {"op": "add", "path": "/xs/1", "value": "b"},
            {"op": "add", "path": "/xs/-", "value": "d"},
            {"op": "add", "path": "/xs/2", "value": "c"},
            {"op": "add", "path": "/xs/4", "value": "e"},
        ]
        self.assertEqual(apply_patch({"xs": ["a"]}, patch), {"xs": ["a", "b", "c", "d", "e"]})

    def test_add_at_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_with_escaped_key(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}])
        self.assertEqual(result, {"a/b~c": 1})

    def test_remove(self) -> None:
        patch = [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/xs/0"}]
        self.assertEqual(apply_patch({"a": 1, "xs": [1, 2]}, patch), {"xs": [2]})

    def test_replace(self) -> None:
        patch = [
            {"op": "replace", "path": "/a", "value": {"n": 1}},
            {"op": "replace", "path": "/xs/1", "value": 9},
        ]
        self.assertEqual(apply_patch({"a": 1, "xs": [1, 2]}, patch), {"a": {"n": 1}, "xs": [1, 9]})

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)

    def test_move(self) -> None:
        doc = {"a": {"b": 1}, "xs": [1, 2, 3]}
        patch = [
            {"op": "move", "from": "/a/b", "path": "/c"},
            {"op": "move", "from": "/xs/0", "path": "/xs/-"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {}, "c": 1, "xs": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        doc = {"a": {"b": 1}}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"b": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/c"},
                {"op": "add", "path": "/c/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_passes(self) -> None:
        doc = {"a": [1, {"b": "x"}], "n": 1.0}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/n", "value": 1},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_fails_on_mismatch(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [0]}, [{"op": "test", "path": "/a", "value": [False]}])


class TestAtomicity(unittest.TestCase):
    def test_input_is_never_mutated(self) -> None:
        doc = {"a": {"b": [1, 2]}}
        snapshot = copy.deepcopy(doc)
        value = {"v": [1]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/b/-", "value": value},
                {"op": "remove", "path": "/a/b/0"},
            ],
        )
        self.assertEqual(doc, snapshot)
        result["a"]["b"][-1]["v"].append(2)
        self.assertEqual(value, {"v": [1]})

    def test_rollback_after_failed_test_op(self) -> None:
        doc = {"a": 1, "xs": [1]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/xs/-", "value": 2},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_rollback_after_failed_remove(self) -> None:
        doc = {"a": 1}
        patch = [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/a"}]
        with self.assertRaisesRegex(JsonPatchError, "operation 1"):
            apply_patch(doc, patch)
        self.assertEqual(doc, {"a": 1})


class TestEdgeErrors(unittest.TestCase):
    def assert_fails(self, doc: object, operation: dict) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [operation])
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"xs": [1, 2]}
        for operation in (
            {"op": "add", "path": "/xs/3", "value": 0},
            {"op": "add", "path": "/xs/01", "value": 0},
            {"op": "add", "path": "/xs/-1", "value": 0},
            {"op": "remove", "path": "/xs/2"},
            {"op": "remove", "path": "/xs/-"},
            {"op": "replace", "path": "/xs/2", "value": 0},
            {"op": "replace", "path": "/xs/a", "value": 0},
        ):
            with self.subTest(operation=operation):
                self.assert_fails(doc, operation)

    def test_missing_parents(self) -> None:
        for operation in (
            {"op": "add", "path": "/missing/b", "value": 0},
            {"op": "copy", "from": "/a", "path": "/missing/b"},
            {"op": "move", "from": "/a", "path": "/missing/b"},
            {"op": "add", "path": "/a/b", "value": 0},
        ):
            with self.subTest(operation=operation):
                self.assert_fails({"a": 1}, operation)

    def test_missing_targets(self) -> None:
        for operation in (
            {"op": "remove", "path": "/b"},
            {"op": "replace", "path": "/b", "value": 0},
            {"op": "move", "from": "/b", "path": "/c"},
            {"op": "copy", "from": "/b", "path": "/c"},
            {"op": "test", "path": "/b", "value": 0},
        ):
            with self.subTest(operation=operation):
                self.assert_fails({"a": 1}, operation)

    def test_move_into_own_descendant(self) -> None:
        self.assert_fails({"a": {"b": {}}}, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assert_fails({"a": {}}, {"op": "move", "from": "", "path": "/a/x"})

    def test_move_to_sibling_with_shared_name_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1, "ab": {}}, [{"op": "move", "from": "/a", "path": "/ab/x"}])
        self.assertEqual(result, {"ab": {"x": 1}})

    def test_remove_root(self) -> None:
        self.assert_fails({"a": 1}, {"op": "remove", "path": ""})

    def test_malformed_operations(self) -> None:
        for operation in (
            {"op": "frobnicate", "path": "/a"},
            {"path": "/a", "value": 1},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/b"},
            {"op": "test", "path": "/a"},
            {"op": "move", "path": "/b"},
            {"op": "copy", "path": "/b"},
            {"op": "add", "path": "b", "value": 1},
        ):
            with self.subTest(operation=operation):
                self.assert_fails({"a": 1}, operation)

    def test_non_list_patch_and_non_object_operation(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})  # type: ignore[arg-type]
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
