import copy
import unittest

from repo_ready.json_patch_engine_d27o9b_161 import (
    JsonPatchError,
    JsonPatchTestFailed,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestJsonPointer(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), ())
        self.assertEqual(resolve_pointer({"a": 1}, ""), {"a": 1})

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ("a/b", "m~n", "~1"))
        document = {"a/b": {"m~n": 7}}
        self.assertEqual(resolve_pointer(document, "/a~1b/m~0n"), 7)

    def test_traverses_dicts_and_lists(self) -> None:
        document = {"foo": [{"bar": "x"}, {"bar": "y"}], "": 0}
        self.assertEqual(resolve_pointer(document, "/foo/1/bar"), "y")
        self.assertEqual(resolve_pointer(document, "/"), 0)

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a", "/a~2", "/a~"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_rejects_bad_array_indices(self) -> None:
        document = {"list": [1, 2]}
        for pointer in ("/list/2", "/list/-", "/list/01", "/list/-1", "/list/x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(document, pointer)

    def test_rejects_traversal_into_scalar(self) -> None:
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/a/b")


class TestOperations(unittest.TestCase):
    def test_add_object_member_and_array_element(self) -> None:
        result = apply_patch(
            {"a": [1, 3]},
            [
                {"op": "add", "path": "/b", "value": None},
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/a/4", "value": 5},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4, 5], "b": None})

    def test_add_replaces_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2, 3]},
            [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/0"}],
        )
        self.assertEqual(result, {"b": [2, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2]},
            [
                {"op": "replace", "path": "/a", "value": {"x": 1}},
                {"op": "replace", "path": "/b/1", "value": 9},
            ],
        )
        self.assertEqual(result, {"a": {"x": 1}, "b": [1, 9]})

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        document = {"a": {"b": 1}}
        self.assertEqual(apply_patch(document, [{"op": "move", "from": "/a", "path": "/a"}]), document)

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"b": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/c"},
                {"op": "add", "path": "/c/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_passes_and_fails(self) -> None:
        document = {"a": [1, {"b": "c"}], "n": 1}
        ops = [
            {"op": "test", "path": "/a", "value": [1, {"b": "c"}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(document, ops), document)
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch(document, [{"op": "test", "path": "/a/0", "value": 2}])

    def test_test_does_not_treat_bool_as_number(self) -> None:
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": True}])

    def test_escaped_paths_in_operations(self) -> None:
        result = apply_patch(
            {"a/b": 1},
            [
                {"op": "move", "from": "/a~1b", "path": "/c~0d"},
                {"op": "test", "path": "/c~0d", "value": 1},
            ],
        )
        self.assertEqual(result, {"c~d": 1})


class TestAtomicityAndErrors(unittest.TestCase):
    def test_input_document_and_values_are_not_mutated(self) -> None:
        document = {"a": [1, 2], "b": {"c": 1}}
        value = {"nested": [1]}
        snapshot = copy.deepcopy(document)
        result = apply_patch(
            document,
            [
                {"op": "add", "path": "/a/-", "value": value},
                {"op": "remove", "path": "/b/c"},
            ],
        )
        self.assertEqual(document, snapshot)
        result["a"][2]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})

    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        document = {"a": 1, "list": [1]}
        snapshot = copy.deepcopy(document)
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch(
                document,
                [
                    {"op": "replace", "path": "/a", "value": 2},
                    {"op": "add", "path": "/list/-", "value": 2},
                    {"op": "test", "path": "/a", "value": 1},
                ],
            )
        self.assertEqual(document, snapshot)

    def test_failure_mid_patch_rolls_back(self) -> None:
        document = {"a": 1}
        with self.assertRaises(JsonPointerError):
            apply_patch(
                document,
                [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/missing"}],
            )
        self.assertEqual(document, {"a": 1})

    def test_missing_parent(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_invalid_array_indices_for_operations(self) -> None:
        cases = [
            {"op": "add", "path": "/list/3", "value": 0},
            {"op": "add", "path": "/list/01", "value": 0},
            {"op": "remove", "path": "/list/-"},
            {"op": "replace", "path": "/list/2", "value": 0},
        ]
        for op in cases:
            with self.subTest(op=op), self.assertRaises(JsonPointerError):
                apply_patch({"list": [1, 2]}, [op])

    def test_replace_or_remove_missing_member(self) -> None:
        for op in ({"op": "replace", "path": "/x", "value": 1}, {"op": "remove", "path": "/x"}):
            with self.subTest(op=op), self.assertRaises(JsonPointerError):
                apply_patch({}, [op])

    def test_move_into_own_descendant_is_rejected(self) -> None:
        document = {"a": {"b": {}}}
        for source in ("/a", ""):
            with self.subTest(source=source), self.assertRaises(JsonPatchError):
                apply_patch(document, [{"op": "move", "from": source, "path": "/a/b/c"}])
        self.assertEqual(document, {"a": {"b": {}}})

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_remove_root_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": ""}])

    def test_malformed_operations(self) -> None:
        cases = [
            "not an object",
            {"op": "frobnicate", "path": "/a"},
            {"op": "add", "path": "/a"},
            {"op": "move", "path": "/a"},
            {"op": "remove"},
            {"op": "remove", "path": 3},
        ]
        for op in cases:
            with self.subTest(op=op), self.assertRaises(JsonPatchError):
                apply_patch({"a": 1}, [op])

    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "remove", "path": "/a"})


if __name__ == "__main__":
    unittest.main()
