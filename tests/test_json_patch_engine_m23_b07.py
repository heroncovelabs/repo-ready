import copy
import unittest

from repo_ready.json_patch_engine_m23_b07 import (
    JsonPatchError,
    JsonPatchTestFailed,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestJsonPointer(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self) -> None:
        doc = {"a": 1}
        self.assertEqual(parse_pointer(""), [])
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_traversal_does_not_mutate(self) -> None:
        doc = {"a": [{"b": 1}]}
        snapshot = copy.deepcopy(doc)
        self.assertEqual(resolve_pointer(doc, "/a/0/b"), 1)
        self.assertEqual(doc, snapshot)

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a", "/a~2", "/a~", 3):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_rejects_bad_traversal(self) -> None:
        doc = {"a": [1, 2], "s": "text"}
        for pointer in ("/missing", "/a/2", "/a/-", "/a/01", "/a/x", "/a/-1", "/s/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add_object_member_and_array_elements(self) -> None:
        doc = {"foo": ["bar", "baz"]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/foo/1", "value": "qux"},
                {"op": "add", "path": "/foo/-", "value": "end"},
                {"op": "add", "path": "/foo/4", "value": "tail"},
                {"op": "add", "path": "/new", "value": {"x": 1}},
            ],
        )
        self.assertEqual(
            result, {"foo": ["bar", "qux", "baz", "end", "tail"], "new": {"x": 1}}
        )
        self.assertEqual(doc, {"foo": ["bar", "baz"]})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_value_is_copied_from_patch(self) -> None:
        value = {"inner": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["inner"].append(2)
        self.assertEqual(value, {"inner": [1]})

    def test_remove(self) -> None:
        doc = {"a": 1, "b": [1, 2, 3]}
        result = apply_patch(
            doc, [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}]
        )
        self.assertEqual(result, {"b": [1, 3]})
        self.assertEqual(doc, {"a": 1, "b": [1, 2, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2]},
            [
                {"op": "replace", "path": "/a", "value": "x"},
                {"op": "replace", "path": "/b/0", "value": 9},
            ],
        )
        self.assertEqual(result, {"a": "x", "b": [9, 2]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_move(self) -> None:
        result = apply_patch(
            {"foo": {"bar": "baz", "waldo": "fred"}, "qux": {"corge": "grault"}},
            [{"op": "move", "from": "/foo/waldo", "path": "/qux/thud"}],
        )
        self.assertEqual(
            result, {"foo": {"bar": "baz"}, "qux": {"corge": "grault", "thud": "fred"}}
        )

    def test_move_array_element_and_to_same_location(self) -> None:
        doc = {"foo": ["all", "grass", "cows", "eat"]}
        result = apply_patch(doc, [{"op": "move", "from": "/foo/1", "path": "/foo/3"}])
        self.assertEqual(result, {"foo": ["all", "cows", "eat", "grass"]})
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/foo", "path": "/foo"}]), doc)

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"b": [1]}}, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        result["c"]["b"].append(2)
        self.assertEqual(result["a"], {"b": [1]})

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": None}], "n": 1, "a/b": "slash", "m~n": "tilde"}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": None}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/a~1b", "value": "slash"},
            {"op": "test", "path": "/m~0n", "value": "tilde"},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": True}])
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"n": [0]}, [{"op": "test", "path": "/n", "value": [False]}])


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(JsonPatchTestFailed) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 3", str(ctx.exception))
        self.assertEqual(doc, snapshot)

    def test_failure_midway_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": 1}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [
                    {"op": "remove", "path": "/a/b"},
                    {"op": "replace", "path": "/missing", "value": 0},
                ],
            )
        self.assertEqual(doc, snapshot)


class TestEdgeErrors(unittest.TestCase):
    def assert_patch_error(self, doc: object, operation: dict) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [operation])

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for operation in (
            {"op": "add", "path": "/a/3", "value": 0},
            {"op": "add", "path": "/a/01", "value": 0},
            {"op": "add", "path": "/a/-1", "value": 0},
            {"op": "add", "path": "/a/x", "value": 0},
            {"op": "remove", "path": "/a/2"},
            {"op": "remove", "path": "/a/-"},
            {"op": "replace", "path": "/a/-", "value": 0},
            {"op": "replace", "path": "/a/2", "value": 0},
        ):
            with self.subTest(operation=operation):
                self.assert_patch_error(doc, operation)

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {"b": 1}, "s": "text"}
        for operation in (
            {"op": "add", "path": "/x/y", "value": 0},
            {"op": "add", "path": "/s/0", "value": 0},
            {"op": "remove", "path": "/a/missing"},
            {"op": "replace", "path": "/missing", "value": 0},
            {"op": "test", "path": "/missing", "value": 0},
            {"op": "move", "from": "/missing", "path": "/z"},
            {"op": "copy", "from": "/missing", "path": "/z"},
            {"op": "copy", "from": "/a", "path": "/x/y"},
        ):
            with self.subTest(operation=operation):
                self.assert_patch_error(doc, operation)

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_patch_error(doc, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assert_patch_error(doc, {"op": "move", "from": "", "path": "/a/x"})
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_move_to_sibling_with_shared_name_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_malformed_operations(self) -> None:
        for operation in (
            {"op": "frobnicate", "path": "/a"},
            {"path": "/a"},
            {"op": "add", "path": "/a"},
            {"op": "move", "path": "/a"},
            {"op": "remove"},
            {"op": "remove", "path": "a"},
            {"op": "remove", "path": ""},
            "not an object",
        ):
            with self.subTest(operation=operation):
                self.assert_patch_error({"a": 1}, operation)

    def test_patch_must_be_a_sequence(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, "[]")
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})


if __name__ == "__main__":
    unittest.main()
