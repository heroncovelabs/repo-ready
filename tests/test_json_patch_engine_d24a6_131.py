import copy
import unittest

from repo_ready.json_patch_engine_d24a6_131 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_parse_unescapes_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_parse_rejects_malformed_pointers(self) -> None:
        for pointer in ("a", "/a~", "/a~2", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolve_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/1"), "baz")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_resolve_rejects_bad_traversal(self) -> None:
        doc = {"foo": ["bar"], "n": 1}
        for pointer in ("/missing", "/foo/1", "/foo/-", "/foo/01", "/foo/x", "/n/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"foo": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/bar", "value": {"x": 1}},
                {"op": "add", "path": "/foo/1", "value": 2},
                {"op": "add", "path": "/foo/-", "value": 4},
                {"op": "add", "path": "/foo/4", "value": 5},
                {"op": "add", "path": "/a~1b", "value": True},
            ],
        )
        self.assertEqual(result, {"foo": [1, 2, 3, 4, 5], "bar": {"x": 1}, "a/b": True})

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        doc = {"foo": [1, 2, 3], "m~n": 1, "keep": 0}
        result = apply_patch(
            doc,
            [{"op": "remove", "path": "/foo/1"}, {"op": "remove", "path": "/m~0n"}],
        )
        self.assertEqual(result, {"foo": [1, 3], "keep": 0})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2]},
            [
                {"op": "replace", "path": "/a", "value": "x"},
                {"op": "replace", "path": "/b/0", "value": None},
            ],
        )
        self.assertEqual(result, {"a": "x", "b": [None, 2]})
        self.assertEqual(apply_patch(1, [{"op": "replace", "path": "", "value": 2}]), 2)

    def test_move(self) -> None:
        doc = {"foo": {"bar": "baz", "waldo": "fred"}, "qux": {"corge": "grault"}}
        result = apply_patch(doc, [{"op": "move", "from": "/foo/waldo", "path": "/qux/thud"}])
        self.assertEqual(
            result,
            {"foo": {"bar": "baz"}, "qux": {"corge": "grault", "thud": "fred"}},
        )

    def test_move_within_array_and_to_same_path(self) -> None:
        result = apply_patch(
            {"foo": ["all", "grass", "cows", "eat"], "x": 1},
            [
                {"op": "move", "from": "/foo/1", "path": "/foo/3"},
                {"op": "move", "from": "/x", "path": "/x"},
            ],
        )
        self.assertEqual(result, {"foo": ["all", "cows", "eat", "grass"], "x": 1})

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
        doc = {"a": [1, {"b": 2.0}], "t": True, "s": "x"}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": 2}]},
            {"op": "test", "path": "/t", "value": True},
            {"op": "test", "path": "/s", "value": "x"},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"t": True}, [{"op": "test", "path": "/t", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": 0}, [{"op": "test", "path": "/n", "value": False}])


class AtomicityTestCase(unittest.TestCase):
    def test_failed_test_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, 3)
        self.assertEqual(doc, snapshot)

    def test_success_does_not_mutate_input_or_patch(self) -> None:
        doc = {"a": {"b": 1}}
        value = {"nested": []}
        patch = [{"op": "add", "path": "/a/c", "value": value}]
        patch_snapshot = copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        result["a"]["c"]["nested"].append(1)
        self.assertEqual(doc, {"a": {"b": 1}})
        self.assertEqual(patch, patch_snapshot)


class EdgeErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, doc, operation, index=0) -> None:
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, [operation])
        self.assertEqual(ctx.exception.index, index)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for path in ("/a/3", "/a/01", "/a/-1", "/a/x", "/a/1.0"):
            with self.subTest(path=path):
                self.assertPatchFails(doc, {"op": "add", "path": path, "value": 0})
        for op in ("remove", "replace"):
            for path in ("/a/2", "/a/-"):
                with self.subTest(op=op, path=path):
                    self.assertPatchFails(doc, {"op": op, "path": path, "value": 0})

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {"b": 1}}
        self.assertPatchFails(doc, {"op": "add", "path": "/x/y", "value": 1})
        self.assertPatchFails(doc, {"op": "add", "path": "/a/b/c", "value": 1})
        self.assertPatchFails(doc, {"op": "remove", "path": "/a/missing"})
        self.assertPatchFails(doc, {"op": "replace", "path": "/missing", "value": 1})
        self.assertPatchFails(doc, {"op": "test", "path": "/missing", "value": 1})
        self.assertPatchFails(doc, {"op": "copy", "from": "/missing", "path": "/c"})
        self.assertPatchFails(doc, {"op": "move", "from": "/missing", "path": "/c"})

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assertPatchFails(doc, {"op": "move", "from": "", "path": "/a/x"})
        result = apply_patch(doc, [{"op": "move", "from": "/a/b", "path": "/ab"}])
        self.assertEqual(result, {"a": {}, "ab": {}})

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        self.assertPatchFails(doc, "add")
        self.assertPatchFails(doc, {"op": "frobnicate", "path": "/a"})
        self.assertPatchFails(doc, {"op": "add", "value": 1})
        self.assertPatchFails(doc, {"op": "add", "path": "/b"})
        self.assertPatchFails(doc, {"op": "copy", "path": "/b"})
        self.assertPatchFails(doc, {"op": "remove", "path": "a"})
        self.assertPatchFails(doc, {"op": "remove", "path": ""})
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, {"op": "remove", "path": "/a"})


if __name__ == "__main__":
    unittest.main()
