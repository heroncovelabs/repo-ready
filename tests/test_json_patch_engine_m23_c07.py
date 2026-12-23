import copy
import unittest

from repo_ready.json_patch_engine_m23_c07 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0/"), ["a", "0", ""])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_rejects_invalid_pointers(self) -> None:
        for pointer in ("a", "/bad~2", "/trailing~"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)

    def test_resolves_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "a/b": 1, "m~n": 8, "": 0}
        self.assertEqual(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/1"), "baz")
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/"), 0)

    def test_resolve_rejects_bad_indices(self) -> None:
        doc = {"foo": ["bar"]}
        for pointer in ("/foo/01", "/foo/1", "/foo/-", "/foo/x", "/foo/0/z"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"foo": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/foo/1", "value": 2},
                {"op": "add", "path": "/foo/-", "value": 4},
                {"op": "add", "path": "/bar", "value": {"x": 1}},
            ],
        )
        self.assertEqual(result, {"foo": [1, 2, 3, 4], "bar": {"x": 1}})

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
                {"op": "replace", "path": "/b/0", "value": 9},
            ],
        )
        self.assertEqual(result, {"a": "x", "b": [9, 2]})

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_path_is_noop(self) -> None:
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

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": "c"}], "n": 1, "t": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "c"}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        for path, value in (("/n", True), ("/t", 1), ("/a", [{"b": "c"}, 1])):
            with self.subTest(path=path):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_escaped_paths(self) -> None:
        result = apply_patch(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "move", "from": "/m~0n", "path": "/x~1y"},
            ],
        )
        self.assertEqual(result, {"a/b": 10, "x/y": 2})


class TestAtomicity(unittest.TestCase):
    def test_input_not_mutated_on_success(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        snapshot = copy.deepcopy(doc)
        apply_patch(doc, [{"op": "add", "path": "/a/1/c", "value": 3}])
        self.assertEqual(doc, snapshot)

    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2: test failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_rollback_after_failed_later_operation(self) -> None:
        doc = {"a": {"b": 1}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [
                    {"op": "add", "path": "/a/c", "value": 2},
                    {"op": "remove", "path": "/missing"},
                ],
            )
        self.assertEqual(doc, snapshot)


class TestEdgeErrors(unittest.TestCase):
    def assert_fails(self, doc, patch) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)

    def test_invalid_array_indices(self) -> None:
        doc = {"list": [1, 2]}
        for path in ("/list/3", "/list/01", "/list/-1", "/list/x"):
            with self.subTest(path=path):
                self.assert_fails(doc, [{"op": "add", "path": path, "value": 0}])
        self.assert_fails(doc, [{"op": "remove", "path": "/list/2"}])
        self.assert_fails(doc, [{"op": "remove", "path": "/list/-"}])
        self.assert_fails(doc, [{"op": "replace", "path": "/list/-", "value": 0}])

    def test_missing_parents(self) -> None:
        doc = {"a": 1}
        self.assert_fails(doc, [{"op": "add", "path": "/x/y", "value": 0}])
        self.assert_fails(doc, [{"op": "add", "path": "/a/b", "value": 0}])
        self.assert_fails(doc, [{"op": "copy", "from": "/nope", "path": "/b"}])
        self.assert_fails(doc, [{"op": "move", "from": "/a", "path": "/x/y"}])

    def test_missing_targets(self) -> None:
        doc = {"a": 1}
        self.assert_fails(doc, [{"op": "remove", "path": "/b"}])
        self.assert_fails(doc, [{"op": "replace", "path": "/b", "value": 0}])
        self.assert_fails(doc, [{"op": "test", "path": "/b", "value": 0}])
        self.assert_fails(doc, [{"op": "remove", "path": ""}])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_fails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assert_fails(doc, [{"op": "move", "from": "", "path": "/a/x"}])

    def test_move_to_sibling_with_shared_prefix_text(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        self.assert_fails(doc, {"op": "add"})
        self.assert_fails(doc, ["not an object"])
        self.assert_fails(doc, [{"op": "bogus", "path": "/a"}])
        self.assert_fails(doc, [{"op": "add", "value": 1}])
        self.assert_fails(doc, [{"op": "add", "path": "/b"}])
        self.assert_fails(doc, [{"op": "move", "path": "/b"}])
        self.assert_fails(doc, [{"op": "add", "path": "b", "value": 1}])


if __name__ == "__main__":
    unittest.main()
