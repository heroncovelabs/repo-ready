import copy
import unittest

from repo_ready.json_patch_engine_d27o10c_163 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class JsonPointerTestCase(unittest.TestCase):
    def test_parse_root_and_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        # ~01 must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a", "/a~", "/a~2", 5):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_resolve_dicts_and_lists_without_mutation(self) -> None:
        doc = {"a/b": [1, {"m~n": "x"}], "": 0}
        before = copy.deepcopy(doc)
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/m~0n"), "x")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(doc, before)

    def test_resolve_errors(self) -> None:
        doc = {"a": [1, 2], "s": "text"}
        for pointer in ("/missing", "/a/2", "/a/01", "/a/-", "/a/x", "/s/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(doc, pointer)


class ApplyPatchOperationsTestCase(unittest.TestCase):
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

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_value_is_copied(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})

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
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 2}]), 2)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_path_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy(self) -> None:
        result = apply_patch({"a": {"b": [1]}}, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        result["c"]["b"].append(2)
        self.assertEqual(result["a"], {"b": [1]})

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": "c"}], "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "c"}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_op_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_escaped_paths(self) -> None:
        result = apply_patch(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "move", "from": "/m~0n", "path": "/x~1y"},
            ],
        )
        self.assertEqual(result, {"a/b": 10, "x/y": 2})


class ApplyPatchAtomicityTestCase(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "replace", "path": "/a", "value": 5},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_failure_midway_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": [1]}}
        before = copy.deepcopy(doc)
        with self.assertRaises(JsonPointerError):
            apply_patch(doc, [{"op": "add", "path": "/a/b/-", "value": 2}, {"op": "remove", "path": "/zz"}])
        self.assertEqual(doc, before)


class ApplyPatchErrorsTestCase(unittest.TestCase):
    def assert_fails(self, doc, operation, error=JsonPatchError) -> None:
        with self.assertRaises(error):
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
                self.assert_fails(doc, operation, JsonPointerError)

    def test_missing_parents_and_members(self) -> None:
        doc = {"a": {"b": 1}}
        for operation in (
            {"op": "add", "path": "/x/y", "value": 0},
            {"op": "add", "path": "/a/b/c", "value": 0},
            {"op": "remove", "path": "/a/missing"},
            {"op": "replace", "path": "/missing", "value": 0},
            {"op": "test", "path": "/missing", "value": 0},
            {"op": "copy", "from": "/missing", "path": "/c"},
            {"op": "move", "from": "/missing", "path": "/c"},
            {"op": "move", "from": "/a/b", "path": "/nope/c"},
        ):
            with self.subTest(operation=operation):
                self.assert_fails(doc, operation, JsonPointerError)

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}, "ab": 1}
        self.assert_fails(doc, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assert_fails(doc, {"op": "move", "from": "", "path": "/x"})
        # A shared string prefix is not a pointer prefix.
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/ab"}]), {"ab": {"b": {}}})

    def test_remove_root_rejected(self) -> None:
        self.assert_fails({"a": 1}, {"op": "remove", "path": ""}, JsonPointerError)

    def test_malformed_patches(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})
        for operation in (
            "add",
            {"path": "/a"},
            {"op": "bogus", "path": "/a"},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "move", "path": "/a"},
            {"op": "add", "path": "a", "value": 1},
            {"op": "add", "path": "/a~2", "value": 1},
        ):
            with self.subTest(operation=operation):
                self.assert_fails({}, operation)


if __name__ == "__main__":
    unittest.main()
