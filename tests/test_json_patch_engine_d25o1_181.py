import copy
import unittest

from repo_ready.json_patch_engine_d25o1_181 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class ParsePointerTestCase(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_empty_token(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_rejects_invalid_escape(self) -> None:
        for pointer in ("/a~2", "/a~", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer(1)  # type: ignore[arg-type]


class ResolvePointerTestCase(unittest.TestCase):
    DOC = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, "k": {"x": [1, {"y": 2}]}}

    def test_rfc6901_examples(self) -> None:
        self.assertEqual(resolve_pointer(self.DOC, ""), self.DOC)
        self.assertEqual(resolve_pointer(self.DOC, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(self.DOC, "/"), 0)
        self.assertEqual(resolve_pointer(self.DOC, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(self.DOC, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(self.DOC, "/k/x/1/y"), 2)

    def test_errors(self) -> None:
        for pointer in ("/missing", "/foo/2", "/foo/01", "/foo/-", "/foo/-1", "/foo/0/deeper"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(self.DOC, pointer)


class OperationsTestCase(unittest.TestCase):
    def test_add_object_member_and_array_positions(self) -> None:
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
        doc = {"a": 1}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_move_to_sibling_with_shared_name_prefix(self) -> None:
        doc = {"a": 1}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/ab"}]), {"ab": 1})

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

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": "c"}], "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "c"}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_op_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": True}])

    def test_escaped_paths(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        patch = [
            {"op": "replace", "path": "/a~1b", "value": 10},
            {"op": "move", "from": "/m~0n", "path": "/~0~1"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a/b": 10, "~/": 2})


class AtomicityTestCase(unittest.TestCase):
    def test_input_document_is_not_mutated(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        original = copy.deepcopy(doc)
        apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 3}, {"op": "remove", "path": "/b/c"}])
        self.assertEqual(doc, original)

    def test_rollback_after_failed_test_op(self) -> None:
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

    def test_added_value_is_not_aliased(self) -> None:
        value = {"x": 1}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"] = 2
        self.assertEqual(value, {"x": 1})


class EdgeErrorTestCase(unittest.TestCase):
    def assertPatchError(self, doc: object, patch: list) -> None:
        original = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for index in ("3", "01", "-1", "x", "1.0"):
            with self.subTest(index=index):
                self.assertPatchError(doc, [{"op": "add", "path": f"/a/{index}", "value": 0}])
        self.assertPatchError(doc, [{"op": "remove", "path": "/a/2"}])
        self.assertPatchError(doc, [{"op": "replace", "path": "/a/-", "value": 0}])
        self.assertPatchError(doc, [{"op": "remove", "path": "/a/-"}])

    def test_missing_parent(self) -> None:
        self.assertPatchError({"a": {}}, [{"op": "add", "path": "/x/y", "value": 1}])
        self.assertPatchError({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_missing_target(self) -> None:
        self.assertPatchError({"a": 1}, [{"op": "remove", "path": "/b"}])
        self.assertPatchError({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])
        self.assertPatchError({"a": 1}, [{"op": "copy", "from": "/b", "path": "/c"}])
        self.assertPatchError({"a": 1}, [{"op": "move", "from": "/b", "path": "/c"}])
        self.assertPatchError({"a": 1}, [{"op": "test", "path": "/b", "value": 1}])

    def test_move_into_own_descendant(self) -> None:
        self.assertPatchError({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchError({"a": 1}, [{"op": "move", "from": "", "path": "/a"}])

    def test_remove_root(self) -> None:
        self.assertPatchError({"a": 1}, [{"op": "remove", "path": ""}])

    def test_malformed_operations(self) -> None:
        for patch in (
            [{"op": "frobnicate", "path": "/a"}],
            [{"path": "/a"}],
            [{"op": "add", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            [{"op": "remove"}],
            [{"op": "add", "path": "a", "value": 1}],
            ["not an object"],
        ):
            with self.subTest(patch=patch):
                self.assertPatchError({"a": 1}, patch)
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
