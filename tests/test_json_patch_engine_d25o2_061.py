import copy
import unittest

from repo_ready.json_patch_engine_d25o2_061 import (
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
        # ~01 must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~", "/a~2", 5):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolve_dicts_and_lists_without_mutation(self) -> None:
        doc = {"a/b": [1, {"m~n": "x"}], "": 0}
        snapshot = copy.deepcopy(doc)
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/m~0n"), "x")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(doc, snapshot)

    def test_resolve_errors(self) -> None:
        doc = {"a": [1, 2], "s": "text"}
        for pointer in ("/missing", "/a/2", "/a/-", "/a/01", "/a/-1", "/a/x", "/s/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class OperationsTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        patch = [
            {"op": "add", "path": "/a/1", "value": 2},
            {"op": "add", "path": "/a/-", "value": 4},
            {"op": "add", "path": "/b", "value": {"c": None}},
            {"op": "add", "path": "/a~1b", "value": True},
        ]
        self.assertEqual(
            apply_patch(doc, patch), {"a": [1, 2, 3, 4], "b": {"c": None}, "a/b": True}
        )
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_value_is_copied(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})

    def test_remove(self) -> None:
        doc = {"a": [1, 2, 3], "b": 1}
        patch = [{"op": "remove", "path": "/a/1"}, {"op": "remove", "path": "/b"}]
        self.assertEqual(apply_patch(doc, patch), {"a": [1, 3]})

    def test_replace(self) -> None:
        doc = {"a": [1, 2], "b": 1}
        patch = [
            {"op": "replace", "path": "/a/0", "value": "x"},
            {"op": "replace", "path": "/b", "value": [None]},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": ["x", 2], "b": [None]})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": 7}]), 7)

    def test_move(self) -> None:
        doc = {"a": {"b": 1}, "list": [1, 2, 3]}
        patch = [
            {"op": "move", "from": "/a/b", "path": "/c"},
            {"op": "move", "from": "/list/0", "path": "/list/-"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        doc = {"a": {"b": 1}}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy(self) -> None:
        doc = {"a": {"b": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        result["c"]["b"].append(2)
        self.assertEqual(result["a"], {"b": [1]})

    def test_test(self) -> None:
        doc = {"a": [1, {"b": "c"}], "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "c"}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": [0]}, [{"op": "test", "path": "/n", "value": [False]}])


class AtomicityTestCase(unittest.TestCase):
    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2 \\(test\\) failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_successful_patch_does_not_mutate_input(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(doc, {"a": [1]})
        self.assertEqual(result, {"a": [1, 2]})


class ErrorsTestCase(unittest.TestCase):
    def assert_fails(self, doc, operation: dict) -> None:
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
        self.assert_fails(doc, {"op": "replace", "path": "/a/-", "value": 0})

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {}}
        self.assert_fails(doc, {"op": "add", "path": "/x/y", "value": 0})
        self.assert_fails(doc, {"op": "remove", "path": "/a/missing"})
        self.assert_fails(doc, {"op": "replace", "path": "/missing", "value": 0})
        self.assert_fails(doc, {"op": "copy", "from": "/missing", "path": "/b"})
        self.assert_fails(doc, {"op": "move", "from": "/missing", "path": "/b"})
        self.assert_fails(doc, {"op": "test", "path": "/missing", "value": None})

    def test_add_into_scalar_fails(self) -> None:
        self.assert_fails({"s": "text"}, {"op": "add", "path": "/s/0", "value": 0})

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_fails(doc, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assert_fails(doc, {"op": "move", "from": "/a", "path": "/a/b"})

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        doc = {"a": 1, "ab": {}}
        result = apply_patch(doc, [{"op": "move", "from": "/a", "path": "/ab/x"}])
        self.assertEqual(result, {"ab": {"x": 1}})

    def test_remove_root_fails(self) -> None:
        self.assert_fails({"a": 1}, {"op": "remove", "path": ""})

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        self.assert_fails(doc, {"op": "unknown", "path": "/a"})
        self.assert_fails(doc, {"path": "/a"})
        self.assert_fails(doc, {"op": "add", "path": "/b"})
        self.assert_fails(doc, {"op": "move", "path": "/b"})
        self.assert_fails(doc, {"op": "remove", "path": "a"})
        self.assert_fails(doc, {"op": "remove", "path": "/a~2"})
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, ["not an object"])
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, {"op": "remove", "path": "/a"})


if __name__ == "__main__":
    unittest.main()
