"""Tests for repo_ready.json_patch_engine_d27o10c_126."""

from __future__ import annotations

import copy
import unittest

from repo_ready.json_patch_engine_d27o10c_126 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_one_before_tilde_zero(self) -> None:
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_resolves_nested_dicts_and_lists(self) -> None:
        doc = {"a": [{"b/c": 7}], "d~e": 1}
        self.assertEqual(resolve_pointer(doc, "/a/0/b~1c"), 7)
        self.assertEqual(resolve_pointer(doc, "/d~0e"), 1)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_rejects_malformed_pointers(self) -> None:
        for bad in ("a", "/a~", "/a~2", "/~"):
            with self.subTest(pointer=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)
        with self.assertRaises(JsonPatchError):
            parse_pointer(None)  # type: ignore[arg-type]

    def test_resolve_errors(self) -> None:
        doc = {"a": [1, 2], "s": 5}
        with self.assertRaises(JsonPatchError):
            resolve_pointer(doc, "/missing")
        with self.assertRaises(JsonPatchError):
            resolve_pointer(doc, "/a/2")
        with self.assertRaises(JsonPatchError):
            resolve_pointer(doc, "/a/-")
        with self.assertRaises(JsonPatchError):
            resolve_pointer(doc, "/a/01")
        with self.assertRaises(JsonPatchError):
            resolve_pointer(doc, "/s/x")


class TestOperations(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_list_insert_and_append(self) -> None:
        doc = {"l": [1, 3]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/1", "value": 2}]), {"l": [1, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/-", "value": 4}]), {"l": [1, 3, 4]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/2", "value": 4}]), {"l": [1, 3, 4]})

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove_member_and_element(self) -> None:
        doc = {"a": 1, "l": [1, 2, 3]}
        self.assertEqual(apply_patch(doc, [{"op": "remove", "path": "/a"}]), {"l": [1, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "remove", "path": "/l/0"}]), {"a": 1, "l": [2, 3]})

    def test_replace_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 9}]), {"a": 9})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_move(self) -> None:
        doc = {"a": {"x": 1}, "b": []}
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a/x", "path": "/b/-"}]),
            {"a": {}, "b": [1]},
        )

    def test_move_to_same_location_is_noop(self) -> None:
        doc = {"a": 1}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_is_deep(self) -> None:
        doc = {"a": {"x": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})

    def test_test_op_success(self) -> None:
        doc = {"a": [1, {"b": None}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a/1", "value": {"b": None}}]), doc)

    def test_test_distinguishes_bool_and_int(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})


class TestAtomicity(unittest.TestCase):
    def test_input_is_not_mutated_on_success(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        snapshot = copy.deepcopy(doc)
        value = {"new": [1]}
        result = apply_patch(doc, [
            {"op": "add", "path": "/a/-", "value": value},
            {"op": "replace", "path": "/a/1/b", "value": 5},
            {"op": "remove", "path": "/a/0"},
        ])
        self.assertEqual(doc, snapshot)
        self.assertEqual(result, {"a": [{"b": 5}, {"new": [1]}]})
        result["a"][1]["new"].append(2)
        self.assertEqual(value, {"new": [1]})

    def test_failed_test_op_rolls_back_earlier_ops(self) -> None:
        doc = {"a": 1, "l": [1]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/l/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failure_mid_patch_returns_nothing_and_keeps_input(self) -> None:
        doc = {"a": [1]}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "replace", "path": "/a/0", "value": 2},
                {"op": "remove", "path": "/nope"},
            ])
        self.assertEqual(doc, {"a": [1]})


class TestEdgeErrors(unittest.TestCase):
    def test_invalid_array_indices(self) -> None:
        doc = {"l": [1, 2]}
        bad_paths = ["/l/5", "/l/-", "/l/-1", "/l/x", "/l/01", "/l/ 1"]
        for path in bad_paths:
            for op in ({"op": "remove", "path": path},
                       {"op": "replace", "path": path, "value": 0}):
                with self.subTest(op=op), self.assertRaises(JsonPatchError):
                    apply_patch(doc, [op])
        with self.subTest(op="add"), self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "add", "path": "/l/3", "value": 0}])
        with self.subTest(op="add-neg"), self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "add", "path": "/l/-1", "value": 0}])

    def test_missing_parent_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_missing_target_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])

    def test_cannot_remove_root(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_move_into_own_descendant_rejected(self) -> None:
        doc = {"a": {"b": {}}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "", "path": "/x"}])

    def test_move_from_missing_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/z", "path": "/b"}])

    def test_unknown_operation_and_bad_patch_shape(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})  # type: ignore[arg-type]
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])  # type: ignore[list-item]

    def test_missing_required_members(self) -> None:
        cases = [
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "copy", "path": "/a"},
            {"op": "move", "path": "/a"},
            {"op": "remove"},
        ]
        for op in cases:
            with self.subTest(op=op), self.assertRaises(JsonPatchError):
                apply_patch({"a": 1}, [op])

    def test_traversing_scalar_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a/b", "value": 1}])

    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
