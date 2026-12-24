import copy
import unittest

from repo_ready.json_patch_engine_d24e1_031 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_root_pointer_has_no_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])
        self.assertEqual(parse_pointer("/"), [""])

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a", "/a~2", "/a~", 5):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_resolves_rfc_6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_resolve_errors(self) -> None:
        doc = {"foo": ["bar"], "n": 1}
        for pointer in ("/missing", "/foo/1", "/foo/01", "/foo/-", "/foo/-1", "/n/x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/b", "value": 2}]), {"a": [1, 3], "b": 2})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/a/1", "value": 2}]), {"a": [1, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 4}]), {"a": [1, 3, 4]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/a/2", "value": 4}]), {"a": [1, 3, 4]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})

    def test_remove(self) -> None:
        doc = {"a": [1, 2, 3], "b": 0}
        self.assertEqual(apply_patch(doc, [{"op": "remove", "path": "/b"}]), {"a": [1, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "remove", "path": "/a/1"}]), {"a": [1, 3], "b": 0})

    def test_replace(self) -> None:
        doc = {"a": [1, 2], "b": 0}
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "/b", "value": "x"}]), {"a": [1, 2], "b": "x"})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "/a/0", "value": 5}]), {"a": [5, 2], "b": 0})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": None}]), None)

    def test_move(self) -> None:
        doc = {"a": {"x": 1}, "list": [1, 2, 3]}
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a/x", "path": "/y"}]),
            {"a": {}, "list": [1, 2, 3], "y": 1},
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/list/0", "path": "/list/2"}]),
            {"a": {"x": 1}, "list": [2, 3, 1]},
        )
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy(self) -> None:
        doc = {"a": {"x": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        self.assertIsNot(result["a"], result["b"])

    def test_test(self) -> None:
        doc = {"a": [1, {"b": "c"}], "n": 1, "f": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "c"}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/f", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        for path, value in (("/n", True), ("/f", 1), ("/a", [1]), ("/n", "1")):
            with self.subTest(path=path, value=value), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_escaped_paths(self) -> None:
        doc = {"a/b": {"m~n": 1}}
        result = apply_patch(doc, [{"op": "replace", "path": "/a~1b/m~0n", "value": 2}])
        self.assertEqual(result, {"a/b": {"m~n": 2}})


class AtomicityTestCase(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_success_does_not_mutate_input_or_alias_patch(self) -> None:
        doc = {"a": {"b": 1}}
        value = {"nested": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/a/c", "value": value}])
        self.assertEqual(doc, {"a": {"b": 1}})
        result["a"]["c"]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})


class EdgeErrorTestCase(unittest.TestCase):
    def assert_patch_error(self, doc, patch) -> None:
        original = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for path in ("/a/3", "/a/01", "/a/-1", "/a/x", "/a/1.0"):
            with self.subTest(path=path):
                self.assert_patch_error(doc, [{"op": "add", "path": path, "value": 0}])
        for op in ({"op": "remove", "path": "/a/2"}, {"op": "replace", "path": "/a/-", "value": 0}):
            with self.subTest(op=op):
                self.assert_patch_error(doc, [op])

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {"b": 1}}
        for op in (
            {"op": "add", "path": "/x/y", "value": 0},
            {"op": "add", "path": "/a/b/c", "value": 0},
            {"op": "remove", "path": "/a/missing"},
            {"op": "replace", "path": "/missing", "value": 0},
            {"op": "move", "from": "/missing", "path": "/z"},
            {"op": "copy", "from": "/missing", "path": "/z"},
            {"op": "test", "path": "/missing", "value": None},
            {"op": "remove", "path": ""},
        ):
            with self.subTest(op=op):
                self.assert_patch_error(doc, [op])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_patch_error(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assert_patch_error(doc, [{"op": "move", "from": "", "path": "/a/x"}])

    def test_move_to_sibling_with_shared_name_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        for patch in (
            {"op": "add"},
            ["add"],
            [{"op": "frobnicate", "path": "/a"}],
            [{"path": "/a"}],
            [{"op": "add", "path": "/b"}],
            [{"op": "move", "path": "/b"}],
            [{"op": "remove"}],
            [{"op": "remove", "path": "a"}],
            [{"op": "copy", "from": "/a~", "path": "/b"}],
        ):
            with self.subTest(patch=patch):
                self.assert_patch_error(doc, patch)


if __name__ == "__main__":
    unittest.main()
