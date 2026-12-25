import copy
import unittest

from repo_ready.json_patch_engine_d24e1_294 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0/"), ["a", "0", ""])

    def test_unescaping_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~2", "/a~", "/~x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)

    def test_resolve_over_dicts_and_lists(self) -> None:
        doc = {"a/b": [{"m~n": 7}], "": 1}
        snapshot = copy.deepcopy(doc)
        self.assertEqual(resolve_pointer(doc, "/a~1b/0/m~0n"), 7)
        self.assertEqual(resolve_pointer(doc, "/"), 1)
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(doc, snapshot)

    def test_resolve_errors(self) -> None:
        doc = {"list": [1, 2], "n": 3}
        for pointer in ("/missing", "/list/2", "/list/-", "/list/01", "/list/x", "/n/0"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        patch = [
            {"op": "add", "path": "/a/1", "value": 2},
            {"op": "add", "path": "/a/-", "value": 4},
            {"op": "add", "path": "/b", "value": {"c": None}},
            {"op": "add", "path": "/a/4", "value": 5},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": [1, 2, 3, 4, 5], "b": {"c": None}})

    def test_add_replaces_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        doc = {"a": [1, 2, 3], "b": 1}
        patch = [{"op": "remove", "path": "/a/1"}, {"op": "remove", "path": "/b"}]
        self.assertEqual(apply_patch(doc, patch), {"a": [1, 3]})

    def test_replace(self) -> None:
        doc = {"a": [1, 2], "b": "x"}
        patch = [
            {"op": "replace", "path": "/a/0", "value": 9},
            {"op": "replace", "path": "/b", "value": "y"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": [9, 2], "b": "y"})

    def test_move(self) -> None:
        doc = {"a": {"b": 1}, "list": [1, 2, 3]}
        patch = [
            {"op": "move", "from": "/a/b", "path": "/c"},
            {"op": "move", "from": "/list/0", "path": "/list/-"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_path_is_noop(self) -> None:
        doc = {"a": 1}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy_is_independent(self) -> None:
        doc = {"a": {"b": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        self.assertIsNot(result["a"], result["c"])

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": 2.0}], "t": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": 2}]},
            {"op": "test", "path": "/t", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_op_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_escaped_keys(self) -> None:
        doc = {"a/b": 1, "c~d": 2}
        patch = [
            {"op": "replace", "path": "/a~1b", "value": 3},
            {"op": "remove", "path": "/c~0d"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a/b": 3})


class TestAtomicity(unittest.TestCase):
    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_success_does_not_mutate_inputs(self) -> None:
        doc = {"a": [1]}
        value = {"x": [1]}
        patch = [{"op": "add", "path": "/b", "value": value}]
        snapshot = copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        result["b"]["x"].append(2)
        self.assertEqual(doc, {"a": [1]})
        self.assertEqual(patch, snapshot)


class TestErrors(unittest.TestCase):
    def assert_fails(self, doc, patch) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for op in (
            {"op": "add", "path": "/a/3", "value": 0},
            {"op": "add", "path": "/a/01", "value": 0},
            {"op": "add", "path": "/a/-1", "value": 0},
            {"op": "remove", "path": "/a/2"},
            {"op": "remove", "path": "/a/-"},
            {"op": "replace", "path": "/a/x", "value": 0},
        ):
            with self.subTest(op=op):
                self.assert_fails(doc, [op])

    def test_missing_parents(self) -> None:
        doc = {"a": 1}
        for op in (
            {"op": "add", "path": "/x/y", "value": 0},
            {"op": "add", "path": "/a/b", "value": 0},
            {"op": "copy", "from": "/a", "path": "/x/y"},
        ):
            with self.subTest(op=op):
                self.assert_fails(doc, [op])

    def test_missing_targets(self) -> None:
        doc = {"a": 1}
        for op in (
            {"op": "remove", "path": "/b"},
            {"op": "replace", "path": "/b", "value": 0},
            {"op": "move", "from": "/b", "path": "/c"},
            {"op": "copy", "from": "/b", "path": "/c"},
            {"op": "test", "path": "/b", "value": 1},
            {"op": "remove", "path": ""},
        ):
            with self.subTest(op=op):
                self.assert_fails(doc, [op])

    def test_move_into_own_descendant(self) -> None:
        self.assert_fails({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        doc = {"a": 1}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/ab"}]), {"ab": 1})

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        for patch in (
            {"op": "add"},
            ["not an object"],
            [{"path": "/a"}],
            [{"op": "nope", "path": "/a"}],
            [{"op": "add", "path": "/b"}],
            [{"op": "move", "path": "/b"}],
            [{"op": "add", "path": 3, "value": 1}],
        ):
            with self.subTest(patch=patch):
                self.assert_fails(doc, patch)


if __name__ == "__main__":
    unittest.main()
