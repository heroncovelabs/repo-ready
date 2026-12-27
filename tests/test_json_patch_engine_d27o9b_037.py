import copy
import unittest

from repo_ready.json_patch_engine_d27o9b_037 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0"), ["a", "0"])
        self.assertEqual(parse_pointer("/"), [""])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        # ~01 must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a", "/a~", "/a~2", 5):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)


class TestOperations(unittest.TestCase):
    def test_add_object_member_and_array_positions(self) -> None:
        doc = {"a": [1, 3]}
        patch = [
            {"op": "add", "path": "/b", "value": {"c": 1}},
            {"op": "add", "path": "/a/1", "value": 2},
            {"op": "add", "path": "/a/-", "value": 4},
            {"op": "add", "path": "/a/4", "value": 5},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": [1, 2, 3, 4, 5], "b": {"c": 1}})

    def test_add_replaces_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        doc = {"a": 1, "b": [1, 2, 3]}
        patch = [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}]
        self.assertEqual(apply_patch(doc, patch), {"b": [1, 3]})

    def test_replace(self) -> None:
        doc = {"a": 1, "b": [1, 2]}
        patch = [
            {"op": "replace", "path": "/a", "value": "x"},
            {"op": "replace", "path": "/b/0", "value": None},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": "x", "b": [None, 2]})

    def test_move(self) -> None:
        doc = {"a": {"b": 1}, "list": [1, 2, 3]}
        patch = [
            {"op": "move", "from": "/a/b", "path": "/c"},
            {"op": "move", "from": "/list/0", "path": "/list/-"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        doc = {"a": 1}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy_is_independent(self) -> None:
        doc = {"a": {"b": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        result["c"]["b"].append(2)
        self.assertEqual(result["a"], {"b": [1]})

    def test_test_success_and_json_equality(self) -> None:
        doc = {"n": 1, "f": True, "o": {"x": [1.0]}}
        patch = [
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/f", "value": True},
            {"op": "test", "path": "/o", "value": {"x": [1]}},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_does_not_equate_booleans_and_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": True}])

    def test_escaped_paths(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        patch = [
            {"op": "test", "path": "/a~1b", "value": 1},
            {"op": "replace", "path": "/m~0n", "value": 3},
            {"op": "add", "path": "/~0~1", "value": 4},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a/b": 1, "m~n": 3, "~/": 4})


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "items": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/items/-", "value": 3},
            {"op": "remove", "path": "/items/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_success_does_not_mutate_input_or_alias_patch_values(self) -> None:
        doc = {"a": [1]}
        value = {"nested": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/b", "value": value}])
        self.assertEqual(doc, {"a": [1]})
        result["b"]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})


class TestEdgeErrors(unittest.TestCase):
    def assertPatchFails(self, doc, patch) -> None:
        original = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for path in ("/a/01", "/a/-1", "/a/x", "/a/3", "/a/1.0"):
            with self.subTest(path=path):
                self.assertPatchFails(doc, [{"op": "add", "path": path, "value": 0}])
        for op in ({"op": "remove", "path": "/a/2"}, {"op": "replace", "path": "/a/-", "value": 0}):
            with self.subTest(op=op):
                self.assertPatchFails(doc, [op])

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {}, "s": 1}
        for op in (
            {"op": "add", "path": "/missing/b", "value": 1},
            {"op": "add", "path": "/s/b", "value": 1},
            {"op": "remove", "path": "/a/b"},
            {"op": "replace", "path": "/a/b", "value": 1},
            {"op": "test", "path": "/a/b", "value": 1},
            {"op": "copy", "from": "/nope", "path": "/c"},
            {"op": "move", "from": "/nope", "path": "/c"},
            {"op": "move", "from": "/nope", "path": "/nope"},
        ):
            with self.subTest(op=op):
                self.assertPatchFails(doc, [op])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "", "path": "/a/x"}])

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        for patch in (
            {"op": "add"},
            ["not an op"],
            [{"path": "/a"}],
            [{"op": "frobnicate", "path": "/a"}],
            [{"op": "add", "value": 1}],
            [{"op": "add", "path": "/b"}],
            [{"op": "copy", "path": "/b"}],
            [{"op": "add", "path": "b", "value": 1}],
            [{"op": "remove", "path": ""}],
        ):
            with self.subTest(patch=patch):
                self.assertPatchFails(doc, patch)


if __name__ == "__main__":
    unittest.main()
