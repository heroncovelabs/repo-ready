import copy
import unittest

from repo_ready.json_patch_engine_d26o7c_176 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_root_pointer_is_empty(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_rejects_invalid_escapes(self) -> None:
        for pointer in ("/a~2", "/a~", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_resolves_through_dicts_and_lists(self) -> None:
        doc = {"a/b": [{"m~n": 1}], "": 2}
        self.assertEqual(resolve_pointer(doc, "/a~1b/0/m~0n"), 1)
        self.assertEqual(resolve_pointer(doc, "/"), 2)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_rejects_bad_indices(self) -> None:
        doc = {"xs": [1, 2]}
        for pointer in ("/xs/2", "/xs/-", "/xs/01", "/xs/-1", "/xs/a", "/missing", "/xs/0/x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add_to_object_and_array(self) -> None:
        doc = {"xs": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/xs/1", "value": 2},
                {"op": "add", "path": "/xs/-", "value": 4},
                {"op": "add", "path": "/name", "value": "n"},
            ],
        )
        self.assertEqual(result, {"xs": [1, 2, 3, 4], "name": "n"})
        self.assertEqual(doc, {"xs": [1, 3]})

    def test_add_replaces_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_at_array_length_appends(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": 1, "xs": [1, 2, 3]},
            [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/xs/1"}],
        )
        self.assertEqual(result, {"xs": [1, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "xs": [1, 2]},
            [
                {"op": "replace", "path": "/a", "value": {"b": 2}},
                {"op": "replace", "path": "/xs/0", "value": 9},
            ],
        )
        self.assertEqual(result, {"a": {"b": 2}, "xs": [9, 2]})

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "xs": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/xs/0", "path": "/xs/-"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "xs": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"b": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/c"},
                {"op": "add", "path": "/c/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": None}], "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": None}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_op_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": True}])

    def test_added_value_is_not_aliased(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})

    def test_escaped_keys(self) -> None:
        result = apply_patch(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "replace", "path": "/a~1b", "value": 3},
                {"op": "remove", "path": "/m~0n"},
            ],
        )
        self.assertEqual(result, {"a/b": 3})


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back(self) -> None:
        doc = {"a": 1, "xs": [1]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/xs/0"},
            {"op": "test", "path": "/a", "value": 2},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failed_later_op_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": [1, 2]}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPointerError):
            apply_patch(
                doc,
                [
                    {"op": "move", "from": "/a/b/0", "path": "/c"},
                    {"op": "remove", "path": "/missing"},
                ],
            )
        self.assertEqual(doc, snapshot)


class TestErrors(unittest.TestCase):
    def assert_fails(self, doc: object, operation: dict, error: type = JsonPatchError) -> None:
        with self.assertRaises(error):
            apply_patch(doc, [operation])

    def test_invalid_array_indices(self) -> None:
        doc = {"xs": [1, 2]}
        self.assert_fails(doc, {"op": "add", "path": "/xs/3", "value": 0}, JsonPointerError)
        self.assert_fails(doc, {"op": "add", "path": "/xs/01", "value": 0}, JsonPointerError)
        self.assert_fails(doc, {"op": "add", "path": "/xs/-1", "value": 0}, JsonPointerError)
        self.assert_fails(doc, {"op": "remove", "path": "/xs/2"}, JsonPointerError)
        self.assert_fails(doc, {"op": "remove", "path": "/xs/-"}, JsonPointerError)
        self.assert_fails(doc, {"op": "replace", "path": "/xs/-", "value": 0}, JsonPointerError)

    def test_missing_parent(self) -> None:
        self.assert_fails({}, {"op": "add", "path": "/a/b", "value": 1}, JsonPointerError)
        self.assert_fails({"a": 1}, {"op": "add", "path": "/a/b", "value": 1}, JsonPointerError)
        self.assert_fails({}, {"op": "copy", "from": "/x", "path": "/y"}, JsonPointerError)

    def test_missing_targets(self) -> None:
        self.assert_fails({}, {"op": "remove", "path": "/a"}, JsonPointerError)
        self.assert_fails({}, {"op": "replace", "path": "/a", "value": 1}, JsonPointerError)
        self.assert_fails({}, {"op": "test", "path": "/a", "value": 1}, JsonPointerError)

    def test_move_into_own_descendant(self) -> None:
        self.assert_fails({"a": {"b": {}}}, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assert_fails({"a": {}}, {"op": "move", "from": "", "path": "/a/x"})

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_remove_root(self) -> None:
        self.assert_fails({"a": 1}, {"op": "remove", "path": ""})

    def test_malformed_operations(self) -> None:
        self.assert_fails({}, {"op": "frobnicate", "path": "/a"})
        self.assert_fails({}, {"path": "/a"})
        self.assert_fails({}, {"op": "add", "value": 1})
        self.assert_fails({}, {"op": "add", "path": "/a"})
        self.assert_fails({"a": 1}, {"op": "copy", "path": "/b"})
        self.assert_fails({}, {"op": "add", "path": "a", "value": 1}, JsonPointerError)
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["not an operation"])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})


if __name__ == "__main__":
    unittest.main()
