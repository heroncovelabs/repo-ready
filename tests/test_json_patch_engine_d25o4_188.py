import copy
import unittest

from repo_ready.json_patch_engine_d25o4_188 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_root_and_unescaping(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])
        self.assertEqual(parse_pointer("/"), [""])

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a", "/a~2", "/a~", 5):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolves_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_rejects_invalid_array_indices(self) -> None:
        doc = {"foo": ["bar", "baz"]}
        for pointer in ("/foo/2", "/foo/01", "/foo/-1", "/foo/-", "/foo/x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)

    def test_rejects_traversal_into_scalar_and_missing_member(self) -> None:
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": 1}, "/a/b")
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": 1}, "/b")


class OperationTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"foo": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/foo/1", "value": 2},
                {"op": "add", "path": "/foo/-", "value": 4},
                {"op": "add", "path": "/foo/4", "value": 5},
                {"op": "add", "path": "/bar", "value": {"x": 1}},
                {"op": "add", "path": "/bar/x", "value": 2},
            ],
        )
        self.assertEqual(result, {"foo": [1, 2, 3, 4, 5], "bar": {"x": 2}})
        self.assertEqual(doc, {"foo": [1, 3]})

    def test_add_replaces_root(self) -> None:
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
            [
                {"op": "replace", "path": "/a", "value": "x"},
                {"op": "replace", "path": "/b/1", "value": 9},
            ],
        )
        self.assertEqual(result, {"a": "x", "b": [1, 9]})

    def test_replace_requires_existing_target(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 2}])
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 2}])

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "c": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/d"},
                {"op": "move", "from": "/c/0", "path": "/c/2"},
                {"op": "move", "from": "/a", "path": "/a"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": [2, 3, 1], "d": 1})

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
        doc = {"a": [1, {"b": "x"}], "t": True, "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/t", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        for path, value in (("/n", True), ("/t", 1), ("/a/1/b", "y"), ("/a", [1])):
            with self.subTest(path=path), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_escaped_keys(self) -> None:
        result = apply_patch(
            {"a/b": 1},
            [
                {"op": "move", "from": "/a~1b", "path": "/m~0n"},
                {"op": "test", "path": "/m~0n", "value": 1},
            ],
        )
        self.assertEqual(result, {"m~n": 1})

    def test_value_is_not_aliased(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class AtomicityAndErrorTestCase(unittest.TestCase):
    def test_rollback_after_failed_test_op(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        original = copy.deepcopy(doc)
        with self.assertRaisesRegex(JsonPatchError, "operation 2: test failed"):
            apply_patch(
                doc,
                [
                    {"op": "add", "path": "/a/-", "value": 3},
                    {"op": "remove", "path": "/b/c"},
                    {"op": "test", "path": "/a/0", "value": 99},
                ],
            )
        self.assertEqual(doc, original)

    def test_missing_parent(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_index_out_of_range(self) -> None:
        for path in ("/2", "/01", "/-1"):
            with self.subTest(path=path), self.assertRaises(JsonPatchError):
                apply_patch([0], [{"op": "add", "path": path, "value": 1}])

    def test_remove_missing_and_dash(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        with self.assertRaisesRegex(JsonPatchError, "descendant"):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_move_and_copy_missing_source(self) -> None:
        for op in ("move", "copy"):
            with self.subTest(op=op), self.assertRaises(JsonPatchError):
                apply_patch({}, [{"op": op, "from": "/x", "path": "/y"}])

    def test_malformed_operations(self) -> None:
        bad = (
            "add",
            {"path": "/a", "value": 1},
            {"op": "frobnicate", "path": "/a"},
            {"op": "add", "path": "/a"},
            {"op": "move", "path": "/a"},
            {"op": "remove", "path": "a"},
        )
        for operation in bad:
            with self.subTest(operation=operation), self.assertRaises(JsonPatchError):
                apply_patch({"a": 1}, [operation])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})


if __name__ == "__main__":
    unittest.main()
