import copy
import unittest

from repo_ready.json_patch_engine_d25o4_113 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0"), ["a", "0"])
        self.assertEqual(parse_pointer("/"), [""])

    def test_unescaping_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/bad~2", "/trailing~", 5):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolve_over_dicts_and_lists(self) -> None:
        doc = {"a/b": [10, {"m~n": "x"}], "": 1}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/m~0n"), "x")
        self.assertEqual(resolve_pointer(doc, "/"), 1)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_errors(self) -> None:
        doc = {"list": [1, 2], "n": 3}
        for pointer in ("/missing", "/list/2", "/list/01", "/list/-", "/list/x", "/n/0"):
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
                {"op": "add", "path": "/b", "value": {"c": 1}},
                {"op": "add", "path": "/b/c", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4, 5], "b": {"c": 2}})

    def test_add_root_replaces_document(self) -> None:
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
            [{"op": "replace", "path": "/a", "value": "x"}, {"op": "replace", "path": "/b/0", "value": 9}],
        )
        self.assertEqual(result, {"a": "x", "b": [9, 2]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 7}]), 7)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"b": [1]}}, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        self.assertIsNot(result["a"], result["c"])

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": None}], "n": 1, "f": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": None}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/f", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        for path, value in (("/n", True), ("/f", 1), ("/n", "1")):
            with self.subTest(path=path, value=value), self.assertRaises(JsonPatchError):
                apply_patch({"n": 1, "f": True}, [{"op": "test", "path": path, "value": value}])

    def test_escaped_paths(self) -> None:
        result = apply_patch(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "move", "from": "/m~0n", "path": "/x~1y~0z"},
            ],
        )
        self.assertEqual(result, {"a/b": 10, "x/y~z": 2})

    def test_input_and_patch_values_not_mutated(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        value = {"nested": [1]}
        snapshot = copy.deepcopy(doc)
        result = apply_patch(doc, [{"op": "add", "path": "/b/d", "value": value}, {"op": "remove", "path": "/a/0"}])
        self.assertEqual(doc, snapshot)
        result["b"]["d"]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})


class AtomicityTestCase(unittest.TestCase):
    def test_rollback_after_failed_test_op(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2: test failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_rollback_after_failed_remove(self) -> None:
        doc = {"a": {"b": 1}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "remove", "path": "/a/b"}, {"op": "remove", "path": "/a/b"}])
        self.assertEqual(doc, snapshot)


class EdgeErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, doc, patch, message: str) -> None:
        with self.assertRaisesRegex(JsonPatchError, message):
            apply_patch(doc, patch)

    def test_invalid_array_indices(self) -> None:
        doc = {"list": [1, 2]}
        self.assertPatchFails(doc, [{"op": "add", "path": "/list/3", "value": 0}], "out of range")
        self.assertPatchFails(doc, [{"op": "add", "path": "/list/01", "value": 0}], "invalid array index")
        self.assertPatchFails(doc, [{"op": "add", "path": "/list/-1", "value": 0}], "invalid array index")
        self.assertPatchFails(doc, [{"op": "remove", "path": "/list/2"}], "out of range")
        self.assertPatchFails(doc, [{"op": "remove", "path": "/list/-"}], "invalid array index")
        self.assertPatchFails(doc, [{"op": "replace", "path": "/list/2", "value": 0}], "out of range")

    def test_missing_parents(self) -> None:
        doc = {"a": {}, "n": 1}
        self.assertPatchFails(doc, [{"op": "add", "path": "/missing/b", "value": 0}], "not found")
        self.assertPatchFails(doc, [{"op": "add", "path": "/n/b", "value": 0}], "not a container")
        self.assertPatchFails(doc, [{"op": "copy", "from": "/a", "path": "/x/y"}], "not found")
        self.assertPatchFails(doc, [{"op": "replace", "path": "/a/b", "value": 0}], "not found")

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}], "own descendant")
        self.assertPatchFails(doc, [{"op": "move", "from": "", "path": "/a"}], "own descendant")

    def test_move_from_sibling_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1, "ab": {}}, [{"op": "move", "from": "/a", "path": "/ab/a"}])
        self.assertEqual(result, {"ab": {"a": 1}})

    def test_remove_root_rejected(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": ""}], "whole document")

    def test_malformed_operations(self) -> None:
        self.assertPatchFails({}, [{"op": "frobnicate", "path": "/a"}], "unknown operation")
        self.assertPatchFails({}, [{"path": "/a"}], "unknown operation")
        self.assertPatchFails({}, [{"op": "add", "path": "/a"}], "missing 'value'")
        self.assertPatchFails({}, [{"op": "move", "path": "/a"}], "missing 'from'")
        self.assertPatchFails({}, ["add"], "must be an object")
        self.assertPatchFails({}, [{"op": "add", "path": "a", "value": 1}], "must be empty or start")
        self.assertPatchFails({}, {"op": "add"}, "patch must be a list")


if __name__ == "__main__":
    unittest.main()
