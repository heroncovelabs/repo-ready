import copy
import unittest

from repo_ready.json_patch_engine_d25o5_037 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_parse_root_and_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_unescape_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a/b", "/a~", "/a~2", "/~x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    parse_pointer(pointer)

    def test_resolve_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertEqual(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_resolve_errors(self) -> None:
        doc = {"foo": ["bar"], "n": 1}
        for pointer in ("/missing", "/foo/1", "/foo/-", "/foo/01", "/foo/-1", "/n/x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"foo": [1, 3]}
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/foo/1", "value": 2}]), {"foo": [1, 2, 3]}
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/foo/-", "value": 4}]), {"foo": [1, 3, 4]}
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/bar", "value": {"x": 1}}]),
            {"foo": [1, 3], "bar": {"x": 1}},
        )
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "", "value": 5}]), 5)

    def test_add_escaped_key(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}])
        self.assertEqual(result, {"a/b~c": 1})

    def test_remove(self) -> None:
        doc = {"foo": [1, 2, 3], "bar": 1}
        self.assertEqual(
            apply_patch(doc, [{"op": "remove", "path": "/foo/1"}, {"op": "remove", "path": "/bar"}]),
            {"foo": [1, 3]},
        )

    def test_replace(self) -> None:
        doc = {"foo": [1, 2], "bar": "x"}
        result = apply_patch(
            doc,
            [{"op": "replace", "path": "/foo/0", "value": 9}, {"op": "replace", "path": "/bar", "value": None}],
        )
        self.assertEqual(result, {"foo": [9, 2], "bar": None})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": []}]), [])

    def test_move(self) -> None:
        doc = {"a": {"b": 1}, "list": [1, 2, 3]}
        result = apply_patch(
            doc,
            [{"op": "move", "from": "/a/b", "path": "/c"}, {"op": "move", "from": "/list/0", "path": "/list/-"}],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        doc = {"a": 1}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy_is_independent(self) -> None:
        doc = {"a": {"b": [1]}}
        result = apply_patch(
            doc,
            [{"op": "copy", "from": "/a", "path": "/c"}, {"op": "add", "path": "/c/b/-", "value": 2}],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": True}], "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": True}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/n", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/n", "value": "1"}])

    def test_input_not_mutated(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        value = {"nested": [1]}
        patch = [
            {"op": "add", "path": "/v", "value": value},
            {"op": "remove", "path": "/a/0"},
            {"op": "move", "from": "/b/c", "path": "/d"},
        ]
        doc_before, patch_before = copy.deepcopy(doc), copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        result["v"]["nested"].append(2)
        self.assertEqual(doc, doc_before)
        self.assertEqual(patch, patch_before)


class RollbackTestCase(unittest.TestCase):
    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2"):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_rollback_after_failed_pointer(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPointerError):
            apply_patch(doc, [{"op": "replace", "path": "/a", "value": 2}, {"op": "remove", "path": "/zz"}])
        self.assertEqual(doc, {"a": 1})


class EdgeErrorTestCase(unittest.TestCase):
    def assert_fails(self, doc: object, patch: list, error: type = JsonPatchError) -> None:
        with self.assertRaises(error):
            apply_patch(doc, patch)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        self.assert_fails(doc, [{"op": "add", "path": "/a/3", "value": 0}], JsonPointerError)
        self.assert_fails(doc, [{"op": "add", "path": "/a/01", "value": 0}], JsonPointerError)
        self.assert_fails(doc, [{"op": "add", "path": "/a/x", "value": 0}], JsonPointerError)
        self.assert_fails(doc, [{"op": "remove", "path": "/a/-"}], JsonPointerError)
        self.assert_fails(doc, [{"op": "replace", "path": "/a/2", "value": 0}], JsonPointerError)

    def test_missing_parent(self) -> None:
        self.assert_fails({}, [{"op": "add", "path": "/x/y", "value": 1}], JsonPointerError)
        self.assert_fails({"s": "str"}, [{"op": "add", "path": "/s/y", "value": 1}], JsonPointerError)
        self.assert_fails({}, [{"op": "copy", "from": "/x", "path": "/y"}], JsonPointerError)

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_fails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assert_fails(doc, [{"op": "move", "from": "", "path": "/a/x"}])

    def test_remove_root(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "remove", "path": ""}], JsonPointerError)

    def test_malformed_operations(self) -> None:
        self.assert_fails({}, {"op": "add"})
        self.assert_fails({}, ["add"])
        self.assert_fails({}, [{"op": "frobnicate", "path": "/a"}])
        self.assert_fails({}, [{"op": "add", "value": 1}])
        self.assert_fails({}, [{"op": "add", "path": "/a"}])
        self.assert_fails({}, [{"op": "move", "path": "/a"}])
        self.assert_fails({}, [{"op": "add", "path": 3, "value": 1}], JsonPointerError)


if __name__ == "__main__":
    unittest.main()
