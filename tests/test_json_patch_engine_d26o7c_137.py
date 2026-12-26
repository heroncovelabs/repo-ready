import copy
import unittest

from repo_ready.json_patch_engine_d26o7c_137 import (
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

    def test_empty_tokens_are_preserved(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("//x"), ["", "x"])

    def test_rejects_invalid_escape_and_missing_slash(self) -> None:
        for pointer in ("/a~2", "/a~", "a/b"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)

    def test_resolves_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertEqual(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/1"), "baz")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_resolve_rejects_bad_indices(self) -> None:
        doc = {"foo": ["bar"]}
        for pointer in ("/foo/01", "/foo/1", "/foo/-", "/foo/-1", "/foo/x", "/foo/0/x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def apply(self, doc: object, patch: list) -> object:
        original = copy.deepcopy(doc)
        result = apply_patch(doc, patch)
        self.assertEqual(doc, original, "input document was mutated")
        return result

    def test_add_object_member_and_array_elements(self) -> None:
        doc = {"foo": ["bar", "baz"]}
        result = self.apply(
            doc,
            [
                {"op": "add", "path": "/qux", "value": 1},
                {"op": "add", "path": "/foo/1", "value": "mid"},
                {"op": "add", "path": "/foo/-", "value": "end"},
                {"op": "add", "path": "/foo/4", "value": "tail"},
            ],
        )
        self.assertEqual(result, {"foo": ["bar", "mid", "baz", "end", "tail"], "qux": 1})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(self.apply({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(self.apply({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_added_value_is_not_shared_with_patch(self) -> None:
        value = {"nested": []}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["nested"].append(1)
        self.assertEqual(value, {"nested": []})

    def test_remove(self) -> None:
        doc = {"a": 1, "b": [1, 2, 3]}
        result = self.apply(
            doc, [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}]
        )
        self.assertEqual(result, {"b": [1, 3]})

    def test_replace(self) -> None:
        doc = {"a": 1, "b": [1, 2]}
        result = self.apply(
            doc,
            [
                {"op": "replace", "path": "/a", "value": "x"},
                {"op": "replace", "path": "/b/0", "value": 9},
            ],
        )
        self.assertEqual(result, {"a": "x", "b": [9, 2]})
        self.assertEqual(self.apply(doc, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_move(self) -> None:
        doc = {"foo": {"bar": "baz", "waldo": "fred"}, "qux": {"corge": "grault"}, "arr": [1, 2, 3, 4]}
        result = self.apply(
            doc,
            [
                {"op": "move", "from": "/foo/waldo", "path": "/qux/thud"},
                {"op": "move", "from": "/arr/1", "path": "/arr/3"},
            ],
        )
        self.assertEqual(
            result,
            {"foo": {"bar": "baz"}, "qux": {"corge": "grault", "thud": "fred"}, "arr": [1, 3, 4, 2]},
        )

    def test_move_to_same_location_is_noop(self) -> None:
        doc = {"a": {"b": 1}}
        self.assertEqual(self.apply(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy_is_independent(self) -> None:
        doc = {"a": {"b": [1]}}
        result = self.apply(
            doc,
            [
                {"op": "copy", "from": "/a", "path": "/c"},
                {"op": "add", "path": "/c/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_op_passes_on_equal_values(self) -> None:
        doc = {"a": {"x": [1, 2.0]}, "b": "s", "~/": True}
        patch = [
            {"op": "test", "path": "/a", "value": {"x": [1.0, 2]}},
            {"op": "test", "path": "/b", "value": "s"},
            {"op": "test", "path": "/~0~1", "value": True},
        ]
        self.assertEqual(self.apply(doc, patch), doc)

    def test_test_op_distinguishes_booleans_from_numbers(self) -> None:
        for actual, expected in ((1, True), (0, False), (True, 1), ([1], [True])):
            with self.subTest(actual=actual, expected=expected):
                with self.assertRaises(JsonPatchError):
                    apply_patch({"v": actual}, [{"op": "test", "path": "/v", "value": expected}])

    def test_escaped_paths_in_operations(self) -> None:
        result = self.apply(
            {},
            [
                {"op": "add", "path": "/a~1b", "value": 1},
                {"op": "add", "path": "/m~0n", "value": 2},
                {"op": "move", "from": "/a~1b", "path": "/c~0~1"},
            ],
        )
        self.assertEqual(result, {"m~n": 2, "c~/": 1})


class AtomicityTestCase(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "replace", "path": "/a", "value": 10},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 3 failed: test failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_failure_midway_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": [1]}}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/b/-", "value": 2},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)


class EdgeErrorTestCase(unittest.TestCase):
    def assert_fails(self, doc: object, operation: dict, message: str) -> None:
        with self.assertRaisesRegex(JsonPatchError, message):
            apply_patch(doc, [operation])

    def test_invalid_array_indices(self) -> None:
        doc = {"arr": [1, 2]}
        self.assert_fails(doc, {"op": "add", "path": "/arr/3", "value": 0}, "out of range")
        self.assert_fails(doc, {"op": "add", "path": "/arr/01", "value": 0}, "invalid array index")
        self.assert_fails(doc, {"op": "add", "path": "/arr/-1", "value": 0}, "invalid array index")
        self.assert_fails(doc, {"op": "remove", "path": "/arr/2"}, "out of range")
        self.assert_fails(doc, {"op": "remove", "path": "/arr/-"}, "'-'")
        self.assert_fails(doc, {"op": "replace", "path": "/arr/-", "value": 0}, "'-'")
        self.assert_fails(doc, {"op": "test", "path": "/arr/x", "value": 0}, "invalid array index")

    def test_missing_parents(self) -> None:
        doc = {"a": {"b": 1}}
        self.assert_fails(doc, {"op": "add", "path": "/x/y", "value": 0}, "missing parent")
        self.assert_fails(doc, {"op": "add", "path": "/a/b/c", "value": 0}, "not an object or array")
        self.assert_fails(doc, {"op": "copy", "from": "/a", "path": "/x/y"}, "missing parent")

    def test_missing_targets(self) -> None:
        doc = {"a": 1}
        self.assert_fails(doc, {"op": "remove", "path": "/b"}, "not found")
        self.assert_fails(doc, {"op": "replace", "path": "/b", "value": 0}, "not found")
        self.assert_fails(doc, {"op": "move", "from": "/b", "path": "/c"}, "not found")
        self.assert_fails(doc, {"op": "copy", "from": "/b", "path": "/c"}, "not found")
        self.assert_fails(doc, {"op": "test", "path": "/b", "value": 0}, "not found")

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_fails(doc, {"op": "move", "from": "/a", "path": "/a/b/c"}, "own descendant")
        self.assert_fails(doc, {"op": "move", "from": "", "path": "/a/x"}, "own descendant")

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_cannot_remove_root(self) -> None:
        self.assert_fails({"a": 1}, {"op": "remove", "path": ""}, "root")

    def test_malformed_operations(self) -> None:
        self.assert_fails({}, {"op": "frobnicate", "path": "/a"}, "unknown op")
        self.assert_fails({}, {"path": "/a"}, "unknown op")
        self.assert_fails({}, {"op": "add", "value": 1}, "missing 'path'")
        self.assert_fails({}, {"op": "add", "path": "/a"}, "missing 'value'")
        self.assert_fails({}, {"op": "move", "path": "/a"}, "missing 'from'")
        self.assert_fails({}, {"op": "add", "path": "a", "value": 1}, "must be empty or start with")
        self.assert_fails({}, {"op": "add", "path": "/a~2", "value": 1}, "invalid '~' escape")
        with self.assertRaisesRegex(JsonPatchError, "operation must be an object"):
            apply_patch({}, ["add"])
        with self.assertRaisesRegex(JsonPatchError, "patch must be a list"):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})


if __name__ == "__main__":
    unittest.main()
