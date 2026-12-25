import copy
import unittest

from repo_ready.json_patch_engine_d24e1_382 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0/"), ["a", "0", ""])

    def test_unescaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~", "/a~2", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolve_over_dicts_and_lists(self) -> None:
        doc = {"a/b": [10, {"m~n": "x"}], "": 1}
        snapshot = copy.deepcopy(doc)
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/m~0n"), "x")
        self.assertEqual(resolve_pointer(doc, "/"), 1)
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(doc, snapshot)

    def test_resolve_errors(self) -> None:
        doc = {"a": [1, 2], "s": "text"}
        for pointer in ("/missing", "/a/2", "/a/-", "/a/01", "/a/-1", "/s/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/a/4", "value": 5},
                {"op": "add", "path": "/b", "value": {"c": None}},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4, 5], "b": {"c": None}})
        self.assertEqual(doc, {"a": [1, 3]})

    def test_add_replaces_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": [1, 2, 3], "b": 1},
            [{"op": "remove", "path": "/a/0"}, {"op": "remove", "path": "/b"}],
        )
        self.assertEqual(result, {"a": [2, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": [1, 2], "b": 1},
            [{"op": "replace", "path": "/a/1", "value": 9}, {"op": "replace", "path": "/b", "value": "x"}],
        )
        self.assertEqual(result, {"a": [1, 9], "b": "x"})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 2}]), 2)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"x": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/x", "path": "/b"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
                {"op": "move", "from": "/b", "path": "/b"},
            ],
        )
        self.assertEqual(result, {"a": {}, "b": 1, "list": [2, 3, 1]})

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        self.assertIsNot(result["a"], result["b"])

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": 2.0}], "t": True}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": 2}]}]), doc)
        for value in (1, "true"):
            with self.subTest(value=value), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": "/t", "value": value}])

    def test_added_value_is_copied(self) -> None:
        value = {"x": 1}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"] = 2
        self.assertEqual(value, {"x": 1})


class AtomicityTestCase(unittest.TestCase):
    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2: test failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_rollback_after_failed_move(self) -> None:
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "add", "path": "/z", "value": 1}, {"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertEqual(doc, {"a": {"b": 1}})


class EdgeErrorTestCase(unittest.TestCase):
    def assert_fails(self, doc: object, operation: dict) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [operation])
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        self.assert_fails(doc, {"op": "add", "path": "/a/3", "value": 0})
        self.assert_fails(doc, {"op": "add", "path": "/a/01", "value": 0})
        self.assert_fails(doc, {"op": "add", "path": "/a/-1", "value": 0})
        self.assert_fails(doc, {"op": "remove", "path": "/a/2"})
        self.assert_fails(doc, {"op": "remove", "path": "/a/-"})
        self.assert_fails(doc, {"op": "replace", "path": "/a/2", "value": 0})

    def test_missing_parents(self) -> None:
        doc = {"a": {}, "s": 1}
        self.assert_fails(doc, {"op": "add", "path": "/missing/x", "value": 0})
        self.assert_fails(doc, {"op": "add", "path": "/s/x", "value": 0})
        self.assert_fails(doc, {"op": "remove", "path": "/a/x"})
        self.assert_fails(doc, {"op": "replace", "path": "/a/x", "value": 0})
        self.assert_fails(doc, {"op": "copy", "from": "/nope", "path": "/b"})
        self.assert_fails(doc, {"op": "move", "from": "/nope", "path": "/b"})

    def test_move_into_own_descendant(self) -> None:
        self.assert_fails({"a": {"b": {}}}, {"op": "move", "from": "/a", "path": "/a/b"})
        self.assert_fails({"a": {"b": {}}}, {"op": "move", "from": "", "path": "/a"})

    def test_remove_root(self) -> None:
        self.assert_fails({"a": 1}, {"op": "remove", "path": ""})

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        self.assert_fails(doc, {"op": "frobnicate", "path": "/a"})
        self.assert_fails(doc, {"path": "/a"})
        self.assert_fails(doc, {"op": "add", "value": 1})
        self.assert_fails(doc, {"op": "add", "path": "/b"})
        self.assert_fails(doc, {"op": "copy", "path": "/b"})
        self.assert_fails(doc, {"op": "add", "path": 5, "value": 1})
        self.assert_fails(doc, {"op": "add", "path": "b", "value": 1})
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [1])
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, {"op": "add"})


if __name__ == "__main__":
    unittest.main()
