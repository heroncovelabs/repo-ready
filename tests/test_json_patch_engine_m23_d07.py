import copy
import unittest

from repo_ready.json_patch_engine_m23_d07 import (
    JsonPatchError,
    JsonPatchTestFailed,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestJsonPointer(unittest.TestCase):
    def test_parse_root_and_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_unescapes_tilde_and_slash_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a/b", "/a~2", "/a~"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_resolves_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_resolve_errors(self) -> None:
        doc = {"list": [1, 2], "scalar": 3}
        for pointer in ("/missing", "/list/2", "/list/01", "/list/-", "/list/x", "/scalar/a"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(doc, pointer)

    def test_resolve_does_not_mutate(self) -> None:
        doc = {"a": [{"b": 1}]}
        snapshot = copy.deepcopy(doc)
        resolve_pointer(doc, "/a/0/b")
        self.assertEqual(doc, snapshot)


class TestOperations(unittest.TestCase):
    def test_add_object_member_and_array_positions(self) -> None:
        doc = {"list": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/name", "value": "x"},
                {"op": "add", "path": "/list/1", "value": 2},
                {"op": "add", "path": "/list/-", "value": 4},
                {"op": "add", "path": "/list/0", "value": 0},
            ],
        )
        self.assertEqual(result, {"list": [0, 1, 2, 3, 4], "name": "x"})
        self.assertEqual(doc, {"list": [1, 3]})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_with_escaped_key(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}])
        self.assertEqual(result, {"a/b~c": 1})

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2, 3]},
            [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}],
        )
        self.assertEqual(result, {"b": [1, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2]},
            [{"op": "replace", "path": "/a", "value": "x"}, {"op": "replace", "path": "/b/1", "value": 9}],
        )
        self.assertEqual(result, {"a": "x", "b": [1, 9]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [{"op": "move", "from": "/a/b", "path": "/c"}, {"op": "move", "from": "/list/0", "path": "/list/-"}],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"b": [1]}}, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        self.assertIsNot(result["a"], result["c"])

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": "x"}], "n": 1.0, "f": False}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/n", "value": 1},
            {"op": "test", "path": "/f", "value": False},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_added_value_is_not_shared_with_patch(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back(self) -> None:
        doc = {"a": 1, "list": [1]}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch(
                doc,
                [
                    {"op": "add", "path": "/b", "value": 2},
                    {"op": "remove", "path": "/list/0"},
                    {"op": "test", "path": "/a", "value": 99},
                ],
            )
        self.assertEqual(doc, snapshot)

    def test_failure_mid_patch_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": 1}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [{"op": "replace", "path": "/a/b", "value": 2}, {"op": "remove", "path": "/missing"}],
            )
        self.assertEqual(doc, snapshot)


class TestEdgeErrors(unittest.TestCase):
    def assert_fails(self, doc: object, operation: dict) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [operation])

    def test_invalid_array_indices(self) -> None:
        doc = {"list": [1, 2]}
        self.assert_fails(doc, {"op": "add", "path": "/list/3", "value": 0})
        self.assert_fails(doc, {"op": "add", "path": "/list/01", "value": 0})
        self.assert_fails(doc, {"op": "add", "path": "/list/-1", "value": 0})
        self.assert_fails(doc, {"op": "remove", "path": "/list/2"})
        self.assert_fails(doc, {"op": "remove", "path": "/list/-"})
        self.assert_fails(doc, {"op": "replace", "path": "/list/2", "value": 0})

    def test_missing_parents_and_targets(self) -> None:
        self.assert_fails({}, {"op": "add", "path": "/a/b", "value": 1})
        self.assert_fails({}, {"op": "remove", "path": "/a"})
        self.assert_fails({}, {"op": "replace", "path": "/a", "value": 1})
        self.assert_fails({}, {"op": "test", "path": "/a", "value": 1})
        self.assert_fails({}, {"op": "copy", "from": "/a", "path": "/b"})
        self.assert_fails({}, {"op": "move", "from": "/a", "path": "/b"})
        self.assert_fails({"a": 1}, {"op": "add", "path": "/a/b", "value": 1})

    def test_move_into_own_descendant(self) -> None:
        self.assert_fails({"a": {"b": {}}}, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assert_fails({"a": {}}, {"op": "move", "from": "", "path": "/a/x"})

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_malformed_operations(self) -> None:
        self.assert_fails({}, {"op": "bogus", "path": "/a"})
        self.assert_fails({}, {"path": "/a"})
        self.assert_fails({}, {"op": "add", "value": 1})
        self.assert_fails({}, {"op": "add", "path": "/a"})
        self.assert_fails({}, {"op": "copy", "path": "/a"})
        self.assert_fails({}, {"op": "add", "path": "a", "value": 1})
        self.assert_fails({}, {"op": "remove", "path": ""})
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})


if __name__ == "__main__":
    unittest.main()
