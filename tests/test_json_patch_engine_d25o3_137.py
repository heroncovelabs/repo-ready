import copy
import unittest

from repo_ready.json_patch_engine_d25o3_137 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0/"), ["a", "0", ""])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_rejects_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~2", "/a~", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolve_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        snapshot = copy.deepcopy(doc)
        self.assertEqual(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/1"), "baz")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)
        self.assertEqual(doc, snapshot)

    def test_resolve_errors(self) -> None:
        doc = {"foo": ["bar"], "n": 1}
        for pointer in ("/missing", "/foo/1", "/foo/01", "/foo/-", "/foo/x", "/n/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class OperationsTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"foo": [1, 2]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/bar", "value": {"x": 1}},
                {"op": "add", "path": "/foo/1", "value": 9},
                {"op": "add", "path": "/foo/-", "value": 3},
                {"op": "add", "path": "/foo/4", "value": 4},
            ],
        )
        self.assertEqual(result, {"foo": [1, 9, 2, 3, 4], "bar": {"x": 1}})
        self.assertEqual(doc, {"foo": [1, 2]})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_with_escaped_key(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}])
        self.assertEqual(result, {"a/b~c": 1})

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2, 3]},
            [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}],
        )
        self.assertEqual(result, {"b": [1, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2]},
            [{"op": "replace", "path": "/a", "value": "x"}, {"op": "replace", "path": "/b/0", "value": 0}],
        )
        self.assertEqual(result, {"a": "x", "b": [0, 2]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "c": [1, 2, 3]},
            [{"op": "move", "from": "/a/b", "path": "/d"}, {"op": "move", "from": "/c/0", "path": "/c/-"}],
        )
        self.assertEqual(result, {"a": {}, "d": 1, "c": [2, 3, 1]})

    def test_move_to_same_path_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_to_sibling_with_shared_prefix(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_copy_is_independent(self) -> None:
        doc = {"a": {"x": [1]}}
        result = apply_patch(
            doc,
            [{"op": "copy", "from": "/a", "path": "/b"}, {"op": "add", "path": "/b/x/-", "value": 2}],
        )
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1, 2]}})
        self.assertEqual(doc, {"a": {"x": [1]}})

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": None}], "t": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": None}]},
            {"op": "test", "path": "/t", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_op_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])

    def test_added_value_is_not_aliased(self) -> None:
        value = {"x": 1}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"] = 2
        self.assertEqual(value, {"x": 1})


class AtomicityAndErrorsTestCase(unittest.TestCase):
    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": 1, "b": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/c", "value": 3},
            {"op": "remove", "path": "/b/0"},
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 3"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_rollback_after_failed_move(self) -> None:
        doc = {"a": {"b": 1}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "remove", "path": "/a/b"}, {"op": "move", "from": "/a/b", "path": "/c"}])
        self.assertEqual(doc, snapshot)

    def test_move_into_own_descendant(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "descendant"):
            apply_patch({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_invalid_array_indices(self) -> None:
        doc = {"l": [1, 2]}
        for patch in (
            [{"op": "add", "path": "/l/3", "value": 0}],
            [{"op": "add", "path": "/l/01", "value": 0}],
            [{"op": "add", "path": "/l/-1", "value": 0}],
            [{"op": "remove", "path": "/l/2"}],
            [{"op": "remove", "path": "/l/-"}],
            [{"op": "replace", "path": "/l/x", "value": 0}],
        ):
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                apply_patch(doc, patch)

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": 1}
        for patch in (
            [{"op": "add", "path": "/x/y", "value": 0}],
            [{"op": "add", "path": "/a/b", "value": 0}],
            [{"op": "remove", "path": "/x"}],
            [{"op": "replace", "path": "/x", "value": 0}],
            [{"op": "copy", "from": "/x", "path": "/y"}],
            [{"op": "test", "path": "/x", "value": 0}],
            [{"op": "remove", "path": ""}],
        ):
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                apply_patch(doc, patch)

    def test_malformed_operations(self) -> None:
        for patch in (
            {"op": "add"},
            ["add"],
            [{"op": "frobnicate", "path": "/a"}],
            [{"op": "add", "value": 1}],
            [{"op": "add", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            [{"op": "add", "path": "a", "value": 1}],
            [{"op": "copy", "from": "/a~", "path": "/b"}],
        ):
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                apply_patch({"a": 1}, patch)


if __name__ == "__main__":
    unittest.main()
