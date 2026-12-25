import copy
import unittest

from repo_ready.json_patch_engine_d25o5_101 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


def sample():
    return {"a": {"b": [1, 2, 3], "c": "x"}, "d": True}


class TestPointer(unittest.TestCase):
    def test_root_pointer_is_empty_token_list(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        doc = sample()
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])
        self.assertEqual(parse_pointer("/"), [""])

    def test_resolves_escaped_keys_and_array_items(self) -> None:
        doc = {"a/b": {"m~n": [10, 20]}, "": 0}
        self.assertEqual(resolve_pointer(doc, "/a~1b/m~0n/1"), 20)
        self.assertEqual(resolve_pointer(doc, "/"), 0)

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a/b", "/a~2", "/a~", 5):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)

    def test_resolve_errors(self) -> None:
        doc = sample()
        for pointer in ("/missing", "/a/b/3", "/a/b/-", "/a/b/01", "/a/c/x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add_object_member_and_array_items(self) -> None:
        result = apply_patch(
            sample(),
            [
                {"op": "add", "path": "/e", "value": {"f": 1}},
                {"op": "add", "path": "/a/b/0", "value": 0},
                {"op": "add", "path": "/a/b/-", "value": 4},
                {"op": "add", "path": "/a/b/5", "value": 5},
            ],
        )
        self.assertEqual(result["e"], {"f": 1})
        self.assertEqual(result["a"]["b"], [0, 1, 2, 3, 4, 5])

    def test_add_replaces_root(self) -> None:
        patch = [{"op": "add", "path": "", "value": [1]}]
        self.assertEqual(apply_patch(sample(), patch), [1])

    def test_remove(self) -> None:
        result = apply_patch(
            sample(),
            [
                {"op": "remove", "path": "/a/b/1"},
                {"op": "remove", "path": "/d"},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1, 3], "c": "x"}})

    def test_replace(self) -> None:
        result = apply_patch(
            sample(),
            [
                {"op": "replace", "path": "/a/c", "value": "y"},
                {"op": "replace", "path": "/a/b/2", "value": 30},
            ],
        )
        self.assertEqual(result["a"], {"b": [1, 2, 30], "c": "y"})
        patch = [{"op": "replace", "path": "", "value": 7}]
        self.assertEqual(apply_patch(sample(), patch), 7)

    def test_move(self) -> None:
        result = apply_patch(
            sample(),
            [
                {"op": "move", "from": "/a/c", "path": "/c"},
                {"op": "move", "from": "/a/b/0", "path": "/a/b/-"},
            ],
        )
        self.assertEqual(result, {"a": {"b": [2, 3, 1]}, "c": "x", "d": True})

    def test_move_to_same_path_is_noop(self) -> None:
        patch = [{"op": "move", "from": "/a", "path": "/a"}]
        self.assertEqual(apply_patch(sample(), patch), sample())

    def test_copy_is_independent(self) -> None:
        result = apply_patch(sample(), [{"op": "copy", "from": "/a/b", "path": "/z"}])
        self.assertEqual(result["z"], [1, 2, 3])
        result["z"].append(4)
        self.assertEqual(result["a"]["b"], [1, 2, 3])

    def test_test_operation(self) -> None:
        patch = [
            {"op": "test", "path": "/a/b", "value": [1, 2, 3]},
            {"op": "test", "path": "/d", "value": True},
            {"op": "test", "path": "/a/b/0", "value": 1.0},
        ]
        self.assertEqual(apply_patch(sample(), patch), sample())

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(sample(), [{"op": "test", "path": "/d", "value": 1}])

    def test_does_not_mutate_input_or_share_values(self) -> None:
        doc = sample()
        before = copy.deepcopy(doc)
        value = {"k": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/v", "value": value}])
        self.assertEqual(doc, before)
        result["v"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = sample()
        before = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/new", "value": 1},
            {"op": "remove", "path": "/a/b/0"},
            {"op": "test", "path": "/a/c", "value": "not-x"},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, before)

    def test_failure_midway_leaves_input_untouched(self) -> None:
        doc = sample()
        before = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a/c", "value": "y"},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)


class TestEdgeErrors(unittest.TestCase):
    def assert_fails(self, patch) -> None:
        doc = sample()
        before = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_invalid_array_indices(self) -> None:
        for path in ("/a/b/4", "/a/b/01", "/a/b/-1", "/a/b/x"):
            with self.subTest(path=path):
                self.assert_fails([{"op": "add", "path": path, "value": 0}])
        self.assert_fails([{"op": "remove", "path": "/a/b/3"}])
        self.assert_fails([{"op": "replace", "path": "/a/b/-", "value": 0}])

    def test_missing_parent(self) -> None:
        self.assert_fails([{"op": "add", "path": "/nope/child", "value": 1}])
        self.assert_fails([{"op": "add", "path": "/a/c/child", "value": 1}])
        self.assert_fails([{"op": "copy", "from": "/nope", "path": "/x"}])

    def test_move_into_own_descendant(self) -> None:
        self.assert_fails([{"op": "move", "from": "/a", "path": "/a/b/0"}])
        self.assert_fails([{"op": "move", "from": "", "path": "/x"}])

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        patch = [{"op": "move", "from": "/a", "path": "/ab"}]
        self.assertEqual(apply_patch({"a": 1}, patch), {"ab": 1})

    def test_malformed_operations(self) -> None:
        self.assert_fails([{"op": "jump", "path": "/a"}])
        self.assert_fails([{"op": "add", "path": "/x"}])
        self.assert_fails([{"op": "move", "path": "/x"}])
        self.assert_fails([{"op": "remove"}])
        self.assert_fails([["add", "/x", 1]])
        self.assert_fails([{"op": "remove", "path": ""}])
        with self.assertRaises(JsonPatchError):
            apply_patch(sample(), {"op": "add", "path": "/x", "value": 1})


if __name__ == "__main__":
    unittest.main()
