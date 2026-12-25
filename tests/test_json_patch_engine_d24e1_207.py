import copy
import unittest

from repo_ready.json_patch_engine_d24e1_207 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_root_pointer_has_no_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_empty_token_is_a_key(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(resolve_pointer({"": 7}, "/"), 7)

    def test_rejects_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~2", "/a~", 5):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_traverses_dicts_and_lists_without_mutation(self) -> None:
        doc = {"a/b": [{"m~n": 1}, {"x": [10, 20]}]}
        before = copy.deepcopy(doc)
        self.assertEqual(resolve_pointer(doc, "/a~1b/0/m~0n"), 1)
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/x/1"), 20)
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(doc, before)

    def test_resolve_errors(self) -> None:
        doc = {"a": [1, 2], "s": "text"}
        for pointer in ("/missing", "/a/2", "/a/-", "/a/01", "/a/x", "/s/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        patch = [
            {"op": "add", "path": "/a/1", "value": 2},
            {"op": "add", "path": "/a/-", "value": 4},
            {"op": "add", "path": "/a/4", "value": 5},
            {"op": "add", "path": "/b", "value": {"c": 1}},
            {"op": "add", "path": "/a~1b", "value": "slash"},
        ]
        result = apply_patch(doc, patch)
        self.assertEqual(result, {"a": [1, 2, 3, 4, 5], "b": {"c": 1}, "a/b": "slash"})
        self.assertEqual(doc, {"a": [1, 3]})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_value_is_copied(self) -> None:
        value = {"k": []}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["k"].append(1)
        self.assertEqual(value, {"k": []})

    def test_remove(self) -> None:
        doc = {"a": [1, 2, 3], "b": 1}
        patch = [{"op": "remove", "path": "/a/1"}, {"op": "remove", "path": "/b"}]
        self.assertEqual(apply_patch(doc, patch), {"a": [1, 3]})
        self.assertEqual(doc, {"a": [1, 2, 3], "b": 1})

    def test_replace(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        patch = [
            {"op": "replace", "path": "/a/0", "value": 9},
            {"op": "replace", "path": "/b/c", "value": None},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": [9, 2], "b": {"c": None}})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": 3}]), 3)

    def test_move(self) -> None:
        doc = {"a": {"x": 1}, "b": [1, 2, 3]}
        patch = [
            {"op": "move", "from": "/a/x", "path": "/y"},
            {"op": "move", "from": "/b/0", "path": "/b/-"},
            {"op": "move", "from": "/y", "path": "/y"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {}, "b": [2, 3, 1], "y": 1})
        self.assertEqual(doc, {"a": {"x": 1}, "b": [1, 2, 3]})

    def test_copy(self) -> None:
        doc = {"a": {"x": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": "c"}], "n": 1, "t": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "c"}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/t", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_op_distinguishes_bool_and_number(self) -> None:
        for path, value in (("/n", True), ("/t", 1), ("/l", [1])):
            with self.subTest(path=path), self.assertRaises(JsonPatchError):
                apply_patch({"n": 1, "t": True, "l": [True]}, [{"op": "test", "path": path, "value": value}])


class AtomicityTestCase(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "replace", "path": "/a/0", "value": 0},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 3"):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_failed_move_leaves_input_untouched(self) -> None:
        doc = {"a": {"x": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a/x", "path": "/missing/x"}])
        self.assertEqual(doc, {"a": {"x": 1}})


class EdgeErrorTestCase(unittest.TestCase):
    def assert_patch_fails(self, doc: object, operation: dict) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [operation])

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for operation in (
            {"op": "add", "path": "/a/3", "value": 0},
            {"op": "add", "path": "/a/01", "value": 0},
            {"op": "add", "path": "/a/-1", "value": 0},
            {"op": "remove", "path": "/a/2"},
            {"op": "remove", "path": "/a/-"},
            {"op": "replace", "path": "/a/x", "value": 0},
        ):
            with self.subTest(operation=operation):
                self.assert_patch_fails(doc, operation)

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {"b": 1}, "s": "text"}
        for operation in (
            {"op": "add", "path": "/x/y", "value": 0},
            {"op": "add", "path": "/s/0", "value": 0},
            {"op": "remove", "path": "/a/missing"},
            {"op": "replace", "path": "/missing", "value": 0},
            {"op": "copy", "from": "/missing", "path": "/c"},
            {"op": "test", "path": "/a/missing", "value": 1},
            {"op": "remove", "path": ""},
        ):
            with self.subTest(operation=operation):
                self.assert_patch_fails(doc, operation)

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_patch_fails(doc, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assert_patch_fails(doc, {"op": "move", "from": "", "path": "/a"})
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a/b", "path": "/ab"}]), {"a": {}, "ab": {}})

    def test_malformed_operations(self) -> None:
        for operation in (
            "add",
            {"path": "/a", "value": 1},
            {"op": "patch", "path": "/a"},
            {"op": "add", "path": "/a"},
            {"op": "move", "path": "/a"},
            {"op": "add", "path": "a", "value": 1},
        ):
            with self.subTest(operation=operation):
                self.assert_patch_fails({}, operation)
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})


if __name__ == "__main__":
    unittest.main()
