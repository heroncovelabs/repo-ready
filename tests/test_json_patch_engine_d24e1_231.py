import copy
import unittest

from repo_ready.json_patch_engine_d24e1_231 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class JsonPointerTestCase(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0/"), ["a", "0", ""])

    def test_unescapes_tilde_sequences(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_rejects_invalid_pointers(self) -> None:
        for pointer in ("a", "/bad~2", "/trailing~"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolves_through_dicts_and_lists_without_mutation(self) -> None:
        doc = {"a/b": [{"m~n": 1}], "": 2}
        snapshot = copy.deepcopy(doc)
        self.assertEqual(resolve_pointer(doc, "/a~1b/0/m~0n"), 1)
        self.assertEqual(resolve_pointer(doc, "/"), 2)
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(doc, snapshot)

    def test_resolve_errors(self) -> None:
        doc = {"a": [1, 2], "s": "x"}
        for pointer in ("/missing", "/a/2", "/a/01", "/a/-", "/a/-1", "/s/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class ApplyPatchTestCase(unittest.TestCase):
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
            [{"op": "remove", "path": "/a/1"}, {"op": "remove", "path": "/b"}],
        )
        self.assertEqual(result, {"a": [1, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": [1, 2], "b": 1},
            [{"op": "replace", "path": "/a/0", "value": 9}, {"op": "replace", "path": "/b", "value": "x"}],
        )
        self.assertEqual(result, {"a": [9, 2], "b": "x"})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "c": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/d"},
                {"op": "move", "from": "/c/0", "path": "/c/-"},
                {"op": "move", "from": "/a", "path": "/a"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": [2, 3, 1], "d": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"b": [1]}}, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        result["c"]["b"].append(2)
        self.assertEqual(result["a"], {"b": [1]})

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": "x"}], "t": True, "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/t", "value": True},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        for path, value in (("/n", True), ("/t", 1), ("/a", [1])):
            with self.subTest(path=path), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_escaped_paths(self) -> None:
        result = apply_patch(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "replace", "path": "/a~1b", "value": 3},
                {"op": "move", "from": "/m~0n", "path": "/x~1y~0z"},
            ],
        )
        self.assertEqual(result, {"a/b": 3, "x/y~z": 2})

    def test_failed_test_rolls_back_all_operations(self) -> None:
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

    def test_does_not_alias_patch_values(self) -> None:
        value = {"k": [1]}
        patch = [{"op": "add", "path": "/v", "value": value}]
        result = apply_patch({}, patch)
        result["v"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for op in (
            {"op": "add", "path": "/a/3", "value": 0},
            {"op": "add", "path": "/a/01", "value": 0},
            {"op": "add", "path": "/a/x", "value": 0},
            {"op": "remove", "path": "/a/2"},
            {"op": "remove", "path": "/a/-"},
            {"op": "replace", "path": "/a/-1", "value": 0},
        ):
            with self.subTest(op=op), self.assertRaises(JsonPatchError):
                apply_patch(doc, [op])

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {"b": 1}, "s": "text"}
        for op in (
            {"op": "add", "path": "/x/y", "value": 0},
            {"op": "add", "path": "/s/0", "value": 0},
            {"op": "remove", "path": "/a/z"},
            {"op": "replace", "path": "/z", "value": 0},
            {"op": "move", "from": "/z", "path": "/a/c"},
            {"op": "copy", "from": "/a", "path": "/x/y"},
            {"op": "test", "path": "/z", "value": None},
            {"op": "remove", "path": ""},
        ):
            with self.subTest(op=op), self.assertRaises(JsonPatchError):
                apply_patch(doc, [op])

    def test_move_into_own_descendant_is_rejected(self) -> None:
        doc = {"a": {"b": {}}}
        with self.assertRaisesRegex(JsonPatchError, "descendant"):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        with self.assertRaisesRegex(JsonPatchError, "descendant"):
            apply_patch(doc, [{"op": "move", "from": "", "path": "/a"}])
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_malformed_operations(self) -> None:
        for patch in (
            {"op": "add"},
            ["not an object"],
            [{"op": "nope", "path": "/a"}],
            [{"op": "add", "value": 1}],
            [{"op": "add", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            [{"op": "add", "path": 1, "value": 1}],
        ):
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                apply_patch({}, patch)


if __name__ == "__main__":
    unittest.main()
