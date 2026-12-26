import copy
import unittest

from repo_ready.json_patch_engine_d26o8a_188 import (
    PatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_tokens_are_unescaped(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/c~0d/"), ["a/b", "c~d", ""])

    def test_tilde_order_is_respected(self) -> None:
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_missing_leading_slash_rejected(self) -> None:
        with self.assertRaises(PatchError):
            parse_pointer("a/b")

    def test_invalid_escape_rejected(self) -> None:
        for bad in ("/a~", "/a~2", "/~"):
            with self.assertRaises(PatchError):
                parse_pointer(bad)

    def test_non_string_pointer_rejected(self) -> None:
        with self.assertRaises(PatchError):
            parse_pointer(None)

    def test_resolve_through_dict_and_list(self) -> None:
        doc = {"a/b": [10, {"c": "x"}]}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/c"), "x")
        self.assertEqual(resolve_pointer(doc, ""), doc)

    def test_resolve_missing_member(self) -> None:
        with self.assertRaises(PatchError):
            resolve_pointer({"a": 1}, "/b")

    def test_resolve_array_index_errors(self) -> None:
        doc = {"l": [1, 2]}
        for bad in ("/l/2", "/l/-", "/l/01", "/l/-1", "/l/x", "/l/"):
            with self.assertRaises(PatchError, msg=bad):
                resolve_pointer(doc, bad)

    def test_resolve_into_scalar_rejected(self) -> None:
        with self.assertRaises(PatchError):
            resolve_pointer({"a": 1}, "/a/b")


class TestOperations(unittest.TestCase):
    def test_add_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 5}]), {"a": 5})

    def test_add_array_insert_middle_and_end(self) -> None:
        doc = {"l": [1, 2, 3]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/1", "value": 9}]), {"l": [1, 9, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/-", "value": 9}]), {"l": [1, 2, 3, 9]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/3", "value": 9}]), {"l": [1, 2, 3, 9]})

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_out_of_range_index_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/2", "value": 0}])

    def test_add_invalid_index_token_rejected(self) -> None:
        for bad in ("-1", "01", "x", "1.0"):
            with self.assertRaises(PatchError, msg=bad):
                apply_patch({"l": [1]}, [{"op": "add", "path": "/l/" + bad, "value": 0}])

    def test_add_missing_parent_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 0}])

    def test_remove_member_and_element(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/0"}]), {"l": [2, 3]})

    def test_remove_missing_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])
        with self.assertRaises(PatchError):
            apply_patch({"l": []}, [{"op": "remove", "path": "/l/0"}])

    def test_remove_root_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_replace_member_and_element(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"})
        self.assertEqual(apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/1", "value": 7}]), {"l": [1, 7]})

    def test_replace_missing_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])
        with self.assertRaises(PatchError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/1", "value": 1}])

    def test_move_member(self) -> None:
        doc = {"a": {"x": 1}, "b": {}}
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a/x", "path": "/b/y"}]),
            {"a": {}, "b": {"y": 1}},
        )

    def test_move_within_array(self) -> None:
        self.assertEqual(
            apply_patch({"l": [1, 2, 3]}, [{"op": "move", "from": "/l/0", "path": "/l/-"}]),
            {"l": [2, 3, 1]},
        )

    def test_move_into_own_descendant_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_duplicates_value_independently(self) -> None:
        result = apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})

    def test_copy_missing_source_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])

    def test_test_operation_passes_and_fails(self) -> None:
        doc = {"a": 1, "b": [True]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": 1}]), doc)
        with self.assertRaises(PatchError):
            apply_patch(doc, [{"op": "test", "path": "/a", "value": "1"}])

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_test_compares_nested_structures(self) -> None:
        doc = {"a": [1, {"b": None}]}
        apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": None}]}])
        with self.assertRaises(PatchError):
            apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": None, "c": 1}]}])


class TestAtomicityAndInput(unittest.TestCase):
    def test_caller_document_not_mutated(self) -> None:
        doc = {"a": {"x": [1]}, "b": 2}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/x/-", "value": {"new": True}},
            {"op": "move", "from": "/b", "path": "/c"},
        ]
        result = apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)
        self.assertEqual(result, {"a": {"x": [1, {"new": True}]}, "c": 2})

    def test_added_value_is_copied_from_patch(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})

    def test_failed_test_op_rolls_back_earlier_ops(self) -> None:
        doc = {"a": 1, "l": [1]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/l/-", "value": 2},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(PatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, snapshot)

    def test_failure_mid_patch_raises_without_result(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(PatchError):
            apply_patch(doc, [{"op": "add", "path": "/b", "value": 1}, {"op": "remove", "path": "/zz"}])
        self.assertEqual(doc, {"a": 1})

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)

    def test_operations_apply_in_order(self) -> None:
        result = apply_patch(
            {},
            [
                {"op": "add", "path": "/a", "value": []},
                {"op": "add", "path": "/a/-", "value": 1},
                {"op": "copy", "from": "/a/0", "path": "/b"},
            ],
        )
        self.assertEqual(result, {"a": [1], "b": 1})


class TestMalformedPatch(unittest.TestCase):
    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, {"op": "add"})

    def test_operation_must_be_object(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, ["add"])

    def test_unknown_op_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "merge", "path": "/a", "value": 1}])

    def test_missing_path_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "remove"}])

    def test_missing_value_rejected(self) -> None:
        for op in ("add", "replace", "test"):
            with self.assertRaises(PatchError, msg=op):
                apply_patch({"a": 1}, [{"op": op, "path": "/a"}])

    def test_missing_from_rejected(self) -> None:
        for op in ("move", "copy"):
            with self.assertRaises(PatchError, msg=op):
                apply_patch({"a": 1}, [{"op": op, "path": "/b"}])

    def test_empty_patch_on_scalar_document(self) -> None:
        self.assertEqual(apply_patch(5, []), 5)


if __name__ == "__main__":
    unittest.main()
