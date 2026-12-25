import copy
import unittest

from repo_ready.json_patch_engine_d25o5_049 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_root_and_unescaping(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])
        self.assertEqual(parse_pointer("/"), [""])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a/b", "/a~2", "/a~", 5):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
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
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/b", "value": {"c": True}},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4], "b": {"c": True}})
        self.assertEqual(doc, {"a": [1, 3]})

    def test_add_replaces_root_and_existing_key(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})

    def test_add_value_is_copied(self) -> None:
        value = {"x": []}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(1)
        self.assertEqual(value, {"x": []})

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
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
                {"op": "move", "from": "/c", "path": "/c"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_copy(self) -> None:
        result = apply_patch({"a": {"b": [1]}}, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        result["c"]["b"].append(2)
        self.assertEqual(result["a"], {"b": [1]})

    def test_test(self) -> None:
        doc = {"a": [1, {"b": "x"}], "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        for value in (True, "1", 2):
            with self.subTest(value=value):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "test", "path": "/n", "value": value}])


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, before)

    def test_failure_midway_rolls_back(self) -> None:
        doc = {"a": {"b": 1}}
        before = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [{"op": "move", "from": "/a/b", "path": "/z"}, {"op": "remove", "path": "/nope"}],
            )
        self.assertEqual(doc, before)


class TestEdgeErrors(unittest.TestCase):
    def assert_fails(self, doc, operation) -> None:
        before = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [operation])
        self.assertEqual(doc, before)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        self.assert_fails(doc, {"op": "add", "path": "/a/3", "value": 0})
        self.assert_fails(doc, {"op": "add", "path": "/a/01", "value": 0})
        self.assert_fails(doc, {"op": "add", "path": "/a/-1", "value": 0})
        self.assert_fails(doc, {"op": "remove", "path": "/a/2"})
        self.assert_fails(doc, {"op": "remove", "path": "/a/-"})
        self.assert_fails(doc, {"op": "replace", "path": "/a/2", "value": 0})

    def test_missing_parents(self) -> None:
        doc = {"a": 1}
        self.assert_fails(doc, {"op": "add", "path": "/x/y", "value": 0})
        self.assert_fails(doc, {"op": "add", "path": "/a/y", "value": 0})
        self.assert_fails(doc, {"op": "copy", "from": "/a", "path": "/x/y"})
        self.assert_fails(doc, {"op": "replace", "path": "/b", "value": 0})
        self.assert_fails(doc, {"op": "remove", "path": "/b"})

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_fails(doc, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assert_fails(doc, {"op": "move", "from": "", "path": "/a/x"})

    def test_move_to_prefix_sibling_is_allowed(self) -> None:
        result = apply_patch({"a": 1, "ab": 2}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        self.assert_fails(doc, {"op": "nope", "path": "/a"})
        self.assert_fails(doc, {"path": "/a"})
        self.assert_fails(doc, {"op": "add", "path": "/b"})
        self.assert_fails(doc, {"op": "move", "path": "/b"})
        self.assert_fails(doc, {"op": "remove", "path": ""})
        self.assert_fails(doc, "not an operation")
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, {"op": "remove", "path": "/a"})


if __name__ == "__main__":
    unittest.main()
