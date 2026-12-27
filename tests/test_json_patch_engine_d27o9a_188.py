import unittest

from repo_ready.json_patch_engine_d27o9a_188 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class ParsePointerTest(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_one_and_tilde_zero_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/c~0d"), ["a/b", "c~d"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_rejects_invalid_escape(self) -> None:
        for bad in ("/a~", "/a~2", "/~"):
            with self.subTest(pointer=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer(None)  # type: ignore[arg-type]

    def test_resolve_traverses_dicts_and_lists(self) -> None:
        doc = {"a": [{"b": 1}, {"c/d": [5, 6]}]}
        self.assertEqual(resolve_pointer(doc, "/a/0/b"), 1)
        self.assertEqual(resolve_pointer(doc, "/a/1/c~1d/1"), 6)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_errors(self) -> None:
        doc = {"a": [1, 2], "s": "x"}
        for pointer in ("/missing", "/a/2", "/a/-", "/a/01", "/s/0", "/a/x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class ApplyPatchOperationsTest(unittest.TestCase):
    def test_add_object_member_and_array_insert(self) -> None:
        doc = {"a": 1, "list": [1, 3]}
        result = apply_patch(doc, [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "add", "path": "/list/1", "value": 2},
            {"op": "add", "path": "/list/-", "value": 4},
        ])
        self.assertEqual(result, {"a": 1, "b": 2, "list": [1, 2, 3, 4]})

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove_member_and_element(self) -> None:
        result = apply_patch({"a": 1, "b": [1, 2, 3]}, [
            {"op": "remove", "path": "/a"},
            {"op": "remove", "path": "/b/0"},
        ])
        self.assertEqual(result, {"b": [2, 3]})

    def test_replace_member_and_element_and_root(self) -> None:
        result = apply_patch({"a": 1, "b": [1, 2]}, [
            {"op": "replace", "path": "/a", "value": "x"},
            {"op": "replace", "path": "/b/1", "value": 7},
        ])
        self.assertEqual(result, {"a": "x", "b": [1, 7]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_move_member_and_element(self) -> None:
        result = apply_patch({"a": {"x": [1, 2]}, "b": {}}, [
            {"op": "move", "from": "/a/x/0", "path": "/b/y"},
        ])
        self.assertEqual(result, {"a": {"x": [2]}, "b": {"y": 1}})

    def test_copy_is_independent_of_source(self) -> None:
        result = apply_patch({"a": [1], "b": None}, [
            {"op": "copy", "from": "/a", "path": "/b"},
            {"op": "add", "path": "/b/-", "value": 2},
        ])
        self.assertEqual(result, {"a": [1], "b": [1, 2]})

    def test_test_op_passes_on_equal_value(self) -> None:
        doc = {"a": [1, {"b": "c"}], "n": None}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "c"}]}]), doc)

    def test_test_op_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])

    def test_numeric_equality_int_and_float(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})


class AtomicRollbackTest(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, {"a": 1, "list": [1, 2]})

    def test_failure_leaves_input_and_patch_unmutated(self) -> None:
        doc = {"a": {"b": [1]}}
        patch = [
            {"op": "add", "path": "/a/b/-", "value": {"new": [1]}},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, {"a": {"b": [1]}})
        self.assertEqual(patch[0]["value"], {"new": [1]})

    def test_success_does_not_mutate_input(self) -> None:
        doc = {"a": [1, 2]}
        result = apply_patch(doc, [{"op": "remove", "path": "/a/0"}])
        self.assertEqual(result, {"a": [2]})
        self.assertEqual(doc, {"a": [1, 2]})

    def test_value_in_patch_is_copied(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/x", "value": value}])
        result["x"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class MoveCopyConstraintsTest(unittest.TestCase):
    def test_move_into_own_descendant_is_rejected(self) -> None:
        doc = {"a": {"b": {}}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_move_onto_itself_is_allowed(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_sibling_with_shared_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})


class EdgeErrorsTest(unittest.TestCase):
    def assertPatchError(self, doc, patch) -> None:  # noqa: N802
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)

    def test_array_index_errors(self) -> None:
        doc = {"list": [1, 2]}
        for path in ("/list/3", "/list/-1", "/list/01", "/list/x", "/list/-", "/list/ 0"):
            with self.subTest(path=path):
                self.assertPatchError(doc, [{"op": "remove", "path": path}])
                self.assertPatchError(doc, [{"op": "replace", "path": path, "value": 0}])
        self.assertPatchError(doc, [{"op": "add", "path": "/list/3", "value": 0}])
        self.assertPatchError(doc, [{"op": "add", "path": "/list/-1", "value": 0}])

    def test_add_at_end_index_is_allowed(self) -> None:
        self.assertEqual(apply_patch({"l": [1]}, [{"op": "add", "path": "/l/1", "value": 2}]), {"l": [1, 2]})

    def test_missing_parent_is_rejected(self) -> None:
        self.assertPatchError({}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.assertPatchError({}, [{"op": "copy", "from": "/x", "path": "/a/b"}])

    def test_scalar_parent_is_rejected(self) -> None:
        self.assertPatchError({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.assertPatchError({"a": 1}, [{"op": "remove", "path": "/a/b"}])

    def test_missing_source_and_target(self) -> None:
        self.assertPatchError({"a": 1}, [{"op": "remove", "path": "/b"}])
        self.assertPatchError({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])
        self.assertPatchError({"a": 1}, [{"op": "move", "from": "/b", "path": "/c"}])
        self.assertPatchError({"a": 1}, [{"op": "copy", "from": "/b", "path": "/c"}])
        self.assertPatchError({"a": 1}, [{"op": "test", "path": "/b", "value": 1}])

    def test_remove_root_is_rejected(self) -> None:
        self.assertPatchError({"a": 1}, [{"op": "remove", "path": ""}])

    def test_unknown_op_and_malformed_operations(self) -> None:
        self.assertPatchError({}, [{"op": "merge", "path": "/a"}])
        self.assertPatchError({}, [{"path": "/a", "value": 1}])
        self.assertPatchError({}, ["add"])
        self.assertPatchError({}, [{"op": "add", "path": "/a"}])
        self.assertPatchError({}, [{"op": "move", "path": "/a"}])
        self.assertPatchError({}, [{"op": "copy", "path": "/a"}])
        self.assertPatchError({}, [{"op": "remove"}])

    def test_patch_must_be_a_list(self) -> None:
        self.assertPatchError({}, {"op": "add", "path": "/a", "value": 1})
        self.assertPatchError({}, None)

    def test_error_names_failing_operation(self) -> None:
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1}, {"op": "remove", "path": "/zz"}])
        self.assertIn("operation 1", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
