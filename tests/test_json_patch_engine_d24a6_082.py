import copy
import unittest

from repo_ready.json_patch_engine_d24a6_082 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_root_pointer_has_no_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_rejects_invalid_escape(self) -> None:
        for pointer in ("/a~2", "/a~"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_resolves_through_dicts_and_lists(self) -> None:
        doc = {"a/b": [{"m~n": 1}, {"": 2}]}
        self.assertEqual(resolve_pointer(doc, "/a~1b/0/m~0n"), 1)
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/"), 2)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_rejects_bad_array_indices(self) -> None:
        doc = {"xs": [1, 2]}
        for pointer in ("/xs/01", "/xs/-", "/xs/2", "/xs/-1", "/xs/a"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(doc, pointer)

    def test_rejects_traversal_into_scalar(self) -> None:
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/a/b")


class TestOperations(unittest.TestCase):
    def test_add_object_member_and_array_positions(self) -> None:
        doc = {"xs": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/name", "value": "x"},
                {"op": "add", "path": "/xs/1", "value": 2},
                {"op": "add", "path": "/xs/-", "value": 4},
                {"op": "add", "path": "/xs/4", "value": 5},
            ],
        )
        self.assertEqual(result, {"xs": [1, 2, 3, 4, 5], "name": "x"})
        self.assertEqual(doc, {"xs": [1, 3]})

    def test_add_replaces_whole_document_at_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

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
        self.assertEqual(apply_patch({}, [{"op": "replace", "path": "", "value": 3}]), 3)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "xs": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/xs/0", "path": "/xs/2"},
                {"op": "move", "from": "/c", "path": "/c"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "xs": [2, 3, 1]})

    def test_copy_is_independent_of_source(self) -> None:
        result = apply_patch(
            {"a": {"b": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/c"},
                {"op": "add", "path": "/c/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_op_passes_and_distinguishes_bool_from_int(self) -> None:
        doc = {"a~b": [1, {"c": True}]}
        self.assertEqual(
            apply_patch(doc, [{"op": "test", "path": "/a~0b", "value": [1, {"c": True}]}]),
            doc,
        )
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/a~0b/1/c", "value": 1}])

    def test_added_value_is_copied_from_patch(self) -> None:
        value = {"nested": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "xs": [1, 2]}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [
                    {"op": "add", "path": "/b", "value": 2},
                    {"op": "remove", "path": "/xs/0"},
                    {"op": "test", "path": "/a", "value": 99},
                ],
            )
        self.assertEqual(doc, snapshot)

    def test_failure_mid_patch_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": 1}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPointerError):
            apply_patch(
                doc,
                [
                    {"op": "replace", "path": "/a/b", "value": 2},
                    {"op": "remove", "path": "/missing"},
                ],
            )
        self.assertEqual(doc, snapshot)


class TestErrors(unittest.TestCase):
    def assert_patch_fails(self, doc, patch, error=JsonPatchError) -> None:
        with self.assertRaises(error):
            apply_patch(doc, patch)

    def test_add_with_missing_parent(self) -> None:
        self.assert_patch_fails({}, [{"op": "add", "path": "/a/b", "value": 1}], JsonPointerError)

    def test_add_past_end_of_array(self) -> None:
        self.assert_patch_fails({"xs": [1]}, [{"op": "add", "path": "/xs/2", "value": 1}], JsonPointerError)

    def test_add_with_leading_zero_index(self) -> None:
        self.assert_patch_fails({"xs": [1]}, [{"op": "add", "path": "/xs/00", "value": 1}], JsonPointerError)

    def test_add_into_scalar_parent(self) -> None:
        self.assert_patch_fails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}], JsonPointerError)

    def test_remove_end_marker_and_missing_member(self) -> None:
        self.assert_patch_fails({"xs": [1]}, [{"op": "remove", "path": "/xs/-"}], JsonPointerError)
        self.assert_patch_fails({}, [{"op": "remove", "path": "/a"}], JsonPointerError)

    def test_remove_root(self) -> None:
        self.assert_patch_fails({}, [{"op": "remove", "path": ""}])

    def test_replace_missing_target(self) -> None:
        self.assert_patch_fails({"xs": []}, [{"op": "replace", "path": "/xs/0", "value": 1}], JsonPointerError)

    def test_move_into_own_descendant(self) -> None:
        self.assert_patch_fails({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assert_patch_fails({"a": {}}, [{"op": "move", "from": "", "path": "/a/x"}])

    def test_move_and_copy_from_missing_source(self) -> None:
        for op in ("move", "copy"):
            with self.subTest(op=op):
                self.assert_patch_fails({}, [{"op": op, "from": "/x", "path": "/y"}], JsonPointerError)

    def test_malformed_operations(self) -> None:
        for operation in (
            {"op": "frobnicate", "path": "/a"},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "move", "path": "/a"},
            {"op": "test", "path": "/a"},
            "not an object",
        ):
            with self.subTest(operation=operation):
                self.assert_patch_fails({"a": 1}, [operation])

    def test_patch_must_be_a_list(self) -> None:
        self.assert_patch_fails({}, {"op": "add", "path": "/a", "value": 1})


if __name__ == "__main__":
    unittest.main()
