import unittest

from repo_ready.json_patch_engine_d25o6b_025 import (
    PatchError,
    PointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_tokens_are_unescaped_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_missing_leading_slash_rejected(self) -> None:
        with self.assertRaises(PointerError):
            parse_pointer("a/b")

    def test_invalid_escape_rejected(self) -> None:
        for bad in ("/a~2", "/a~", "/~"):
            with self.assertRaises(PointerError):
                parse_pointer(bad)

    def test_non_string_pointer_rejected(self) -> None:
        with self.assertRaises(PointerError):
            parse_pointer(None)

    def test_resolve_through_dict_and_list(self) -> None:
        doc = {"a/b": [10, {"c": "x"}]}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/c"), "x")
        self.assertEqual(resolve_pointer(doc, ""), doc)

    def test_resolve_missing_member_rejected(self) -> None:
        with self.assertRaises(PatchError):
            resolve_pointer({"a": 1}, "/b")

    def test_resolve_bad_index_rejected(self) -> None:
        for bad in ("/5", "/-", "/01", "/+1", "/x"):
            with self.assertRaises(PatchError):
                resolve_pointer({"a": [1, 2]}, "/a" + bad)


class TestOperations(unittest.TestCase):
    def test_add_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 5}]), {"a": 5})

    def test_add_inserts_into_list(self) -> None:
        doc = {"l": [1, 3]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/1", "value": 2}]), {"l": [1, 2, 3]})

    def test_add_dash_appends(self) -> None:
        self.assertEqual(apply_patch({"l": [1]}, [{"op": "add", "path": "/l/-", "value": 2}]), {"l": [1, 2]})

    def test_add_empty_path_replaces_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove_member_and_element(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/0"}]), {"l": [2, 3]})

    def test_remove_root_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_remove_missing_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_replace_member_and_element(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 9}]), {"a": 9})
        self.assertEqual(apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/1", "value": 7}]), {"l": [1, 7]})

    def test_replace_requires_existing_target(self) -> None:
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

    def test_move_into_own_descendant_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_from_missing_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/z", "path": "/b"}])

    def test_copy_is_deep(self) -> None:
        doc = {"a": {"x": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})

    def test_copy_missing_source_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/z", "path": "/b"}])

    def test_test_passes_and_fails(self) -> None:
        doc = {"a": [1, {"b": None}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": None}]}]), doc)
        with self.assertRaises(PatchError):
            apply_patch(doc, [{"op": "test", "path": "/a/0", "value": 2}])

    def test_test_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
        with self.assertRaises(PatchError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_multiple_operations_apply_in_order(self) -> None:
        result = apply_patch(
            {"a": 1},
            [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "move", "from": "/a", "path": "/c"},
                {"op": "test", "path": "/c", "value": 1},
            ],
        )
        self.assertEqual(result, {"b": 2, "c": 1})


class TestEscapingAndInputs(unittest.TestCase):
    def test_escaped_keys_are_addressed(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1}, {"op": "add", "path": "/m~0n", "value": 2}])
        self.assertEqual(result, {"a/b": 1, "m~n": 2})

    def test_input_document_and_patch_not_mutated(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        patch = [{"op": "add", "path": "/a/-", "value": {"c": 3}}, {"op": "copy", "from": "/a/1", "path": "/d"}]
        doc_before = repr(doc)
        patch_before = repr(patch)
        apply_patch(doc, patch)
        self.assertEqual(repr(doc), doc_before)
        self.assertEqual(repr(patch), patch_before)

    def test_added_value_is_copied_from_patch(self) -> None:
        value = {"x": 1}
        patch = [{"op": "add", "path": "/a", "value": value}]
        result = apply_patch({}, patch)
        result["a"]["x"] = 2
        self.assertEqual(value, {"x": 1})


class TestAtomicRollback(unittest.TestCase):
    def test_failed_test_op_leaves_input_unchanged(self) -> None:
        doc = {"a": 1, "l": [1, 2]}
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/l/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(PatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, {"a": 1, "l": [1, 2]})

    def test_failure_in_middle_discards_earlier_changes(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 2}, {"op": "remove", "path": "/zz"}])


class TestEdgeErrors(unittest.TestCase):
    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, {"op": "add"})

    def test_operation_must_be_object(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, ["add"])

    def test_missing_fields_rejected(self) -> None:
        cases = [
            {"path": "/a", "value": 1},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "copy", "path": "/a"},
            {"op": "move", "path": "/a"},
        ]
        for entry in cases:
            with self.assertRaises(PatchError, msg=str(entry)):
                apply_patch({}, [entry])

    def test_unknown_operation_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "increment", "path": "/a", "value": 1}])

    def test_array_index_validation(self) -> None:
        for bad in ("/l/01", "/l/-1", "/l/+0", "/l/9", "/l/x"):
            with self.assertRaises(PatchError, msg=bad):
                apply_patch({"l": [1, 2]}, [{"op": "add", "path": bad, "value": 0}])

    def test_add_under_missing_parent_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_descend_into_scalar_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_root_cannot_move_into_descendant(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "", "path": "/a/b"}])

    def test_missing_parent_rejected_for_remove_replace_move_copy(self) -> None:
        doc = {"a": 1}
        cases = [
            {"op": "remove", "path": "/x/y"},
            {"op": "replace", "path": "/x/y", "value": 1},
            {"op": "move", "from": "/a", "path": "/x/y"},
            {"op": "copy", "from": "/a", "path": "/x/y"},
        ]
        for entry in cases:
            with self.assertRaises(PatchError, msg=str(entry)):
                apply_patch(doc, [entry])


if __name__ == "__main__":
    unittest.main()
