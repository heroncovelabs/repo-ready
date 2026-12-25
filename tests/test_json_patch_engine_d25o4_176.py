import copy
import unittest

from repo_ready.json_patch_engine_d25o4_176 import (
    JsonPatchError,
    JsonPointerError,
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
        for pointer in ("a", "/a~", "/a~2", 5):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_resolve_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/1"), "baz")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_resolve_errors(self) -> None:
        doc = {"list": [1, 2], "n": 3}
        for pointer in ("/missing", "/list/2", "/list/01", "/list/-", "/list/x", "/n/0"):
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

    def test_add_escaped_key(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}])
        self.assertEqual(result, {"a/b~c": 1})

    def test_remove(self) -> None:
        doc = {"a": [1, 2, 3], "b": 1}
        self.assertEqual(apply_patch(doc, [{"op": "remove", "path": "/b"}]), {"a": [1, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "remove", "path": "/a/1"}]), {"a": [1, 3], "b": 1})

    def test_replace(self) -> None:
        doc = {"a": [1, 2], "b": 1}
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "/b", "value": 5}]), {"a": [1, 2], "b": 5})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "/a/0", "value": 0}]), {"a": [0, 2], "b": 1})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": None}]), None)

    def test_move(self) -> None:
        doc = {"a": {"x": 1}, "b": [1, 2, 3]}
        result = apply_patch(doc, [{"op": "move", "from": "/a/x", "path": "/c"}])
        self.assertEqual(result, {"a": {}, "b": [1, 2, 3], "c": 1})
        result = apply_patch(doc, [{"op": "move", "from": "/b/0", "path": "/b/2"}])
        self.assertEqual(result["b"], [2, 3, 1])
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy(self) -> None:
        doc = {"a": {"x": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        self.assertIsNot(result["a"], result["b"])
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})

    def test_test(self) -> None:
        doc = {"a": [1, {"b": "c"}], "n": 1, "t": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "c"}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/t", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        for path, value in (("/n", True), ("/t", 1), ("/a", [1]), ("/n", "1")):
            with self.subTest(path=path, value=value), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_input_and_patch_values_not_mutated(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        value = {"deep": [1]}
        snapshot = copy.deepcopy(doc)
        result = apply_patch(doc, [{"op": "add", "path": "/v", "value": value}, {"op": "remove", "path": "/a/0"}])
        self.assertEqual(doc, snapshot)
        result["v"]["deep"].append(2)
        self.assertEqual(value, {"deep": [1]})


class AtomicityTestCase(unittest.TestCase):
    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_rollback_after_failed_later_op(self) -> None:
        doc = {"a": {"b": 1}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPointerError):
            apply_patch(doc, [{"op": "remove", "path": "/a/b"}, {"op": "remove", "path": "/missing"}])
        self.assertEqual(doc, snapshot)


class EdgeErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, doc, patch, error=JsonPatchError) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(error):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for path in ("/a/3", "/a/01", "/a/-1", "/a/x"):
            with self.subTest(op="add", path=path):
                self.assertPatchFails(doc, [{"op": "add", "path": path, "value": 0}], JsonPointerError)
        for path in ("/a/2", "/a/-"):
            with self.subTest(op="remove", path=path):
                self.assertPatchFails(doc, [{"op": "remove", "path": path}], JsonPointerError)
            with self.subTest(op="replace", path=path):
                self.assertPatchFails(doc, [{"op": "replace", "path": path, "value": 0}], JsonPointerError)

    def test_missing_parent(self) -> None:
        doc = {"a": 1}
        self.assertPatchFails(doc, [{"op": "add", "path": "/x/y", "value": 0}], JsonPointerError)
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/y", "value": 0}], JsonPointerError)
        self.assertPatchFails(doc, [{"op": "copy", "from": "/a", "path": "/x/y"}], JsonPointerError)

    def test_missing_target(self) -> None:
        doc = {"a": 1}
        self.assertPatchFails(doc, [{"op": "remove", "path": "/b"}], JsonPointerError)
        self.assertPatchFails(doc, [{"op": "replace", "path": "/b", "value": 0}], JsonPointerError)
        self.assertPatchFails(doc, [{"op": "move", "from": "/b", "path": "/c"}], JsonPointerError)
        self.assertPatchFails(doc, [{"op": "move", "from": "/b", "path": "/b"}], JsonPointerError)
        self.assertPatchFails(doc, [{"op": "test", "path": "/b", "value": 1}], JsonPointerError)

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "", "path": "/a/x"}])

    def test_move_to_sibling_with_shared_name_prefix(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}]), {"ab": 1})

    def test_remove_root_rejected(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_malformed_operations(self) -> None:
        for patch in (
            {"op": "add"},
            ["add"],
            [{"op": "frobnicate", "path": "/a"}],
            [{"path": "/a"}],
            [{"op": "add", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            [{"op": "replace", "path": "a", "value": 1}],
        ):
            with self.subTest(patch=patch):
                self.assertPatchFails({"a": 1}, patch)


if __name__ == "__main__":
    unittest.main()
