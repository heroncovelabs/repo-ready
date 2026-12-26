import copy
import unittest

from repo_ready.json_patch_engine_d26o8b_101 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class ParsePointerTest(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_sequences(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/c~0d"), ["a/b", "c~d"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_empty_token_is_allowed(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_rejects_invalid_escape(self) -> None:
        for bad in ("/a~", "/a~2", "/~"):
            with self.subTest(pointer=bad), self.assertRaises(JsonPointerError):
                parse_pointer(bad)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer(None)  # type: ignore[arg-type]


class ResolvePointerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.doc = {"a/b": {"c~d": [10, {"x": 1}]}, "n": None}

    def test_traverses_dicts_and_lists(self) -> None:
        self.assertEqual(resolve_pointer(self.doc, "/a~1b/c~0d/0"), 10)
        self.assertEqual(resolve_pointer(self.doc, "/a~1b/c~0d/1/x"), 1)
        self.assertEqual(resolve_pointer(self.doc, ""), self.doc)

    def test_missing_member_errors(self) -> None:
        with self.assertRaises(JsonPointerError):
            resolve_pointer(self.doc, "/missing")

    def test_bad_index_errors(self) -> None:
        for bad in ("/a~1b/c~0d/2", "/a~1b/c~0d/-", "/a~1b/c~0d/01", "/a~1b/c~0d/x"):
            with self.subTest(pointer=bad), self.assertRaises(JsonPointerError):
                resolve_pointer(self.doc, bad)

    def test_traversing_scalar_errors(self) -> None:
        with self.assertRaises(JsonPointerError):
            resolve_pointer(self.doc, "/n/deeper")


class ApplyPatchOperationsTest(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_overwrites_existing_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 5}]), {"a": 5})

    def test_add_list_insert_and_append(self) -> None:
        doc = {"l": [1, 2]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/1", "value": 9}]), {"l": [1, 9, 2]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/-", "value": 9}]), {"l": [1, 2, 9]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/2", "value": 9}]), {"l": [1, 2, 9]})

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_rejects_bad_index(self) -> None:
        for bad in ("3", "-1", "01", "+1", "x", ""):
            with self.subTest(index=bad), self.assertRaises(JsonPointerError):
                apply_patch({"l": [1, 2]}, [{"op": "add", "path": f"/l/{bad}", "value": 0}])

    def test_add_missing_parent_errors(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_remove_object_and_list_members(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/0"}]), {"l": [2, 3]})

    def test_remove_missing_errors(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/1"}])

    def test_remove_root_errors(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_replace_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 7}]), 7)

    def test_replace_requires_existing_target(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": []}, [{"op": "replace", "path": "/l/0", "value": 1}])

    def test_move_between_members(self) -> None:
        doc = {"a": {"x": 1}, "b": {}}
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a/x", "path": "/b/y"}]),
            {"a": {}, "b": {"y": 1}},
        )

    def test_move_within_list(self) -> None:
        self.assertEqual(
            apply_patch({"l": [1, 2, 3]}, [{"op": "move", "from": "/l/0", "path": "/l/2"}]),
            {"l": [2, 3, 1]},
        )

    def test_move_into_own_descendant_errors(self) -> None:
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_missing_source_errors(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])

    def test_copy_duplicates_value(self) -> None:
        doc = {"a": {"x": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})

    def test_copy_missing_source_errors(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])

    def test_test_op_passes_on_equal_value(self) -> None:
        doc = {"a": [1, {"b": "c"}], "n": None, "f": 1.0}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "c"}]},
            {"op": "test", "path": "/n", "value": None},
            {"op": "test", "path": "/f", "value": 1},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_op_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])


class AtomicityTest(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_changes(self) -> None:
        doc = {"a": 1, "l": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/l/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_failure_in_later_op_leaves_input_untouched(self) -> None:
        doc = {"a": {"x": 1}}
        original = copy.deepcopy(doc)
        with self.assertRaises(JsonPointerError):
            apply_patch(doc, [{"op": "move", "from": "/a/x", "path": "/c"}, {"op": "remove", "path": "/zzz"}])
        self.assertEqual(doc, original)

    def test_input_not_mutated_on_success(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        original = copy.deepcopy(doc)
        patch = [{"op": "add", "path": "/a/1/c", "value": {"d": [3]}}]
        result = apply_patch(doc, patch)
        self.assertEqual(result, {"a": [1, {"b": 2, "c": {"d": [3]}}]})
        self.assertEqual(doc, original)

    def test_patch_value_is_copied(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class PatchValidationTest(unittest.TestCase):
    def test_patch_must_be_list(self) -> None:
        for bad in ({"op": "add"}, None, "x"):
            with self.subTest(patch=bad), self.assertRaises(JsonPatchError):
                apply_patch({}, bad)  # type: ignore[arg-type]

    def test_operation_must_be_object(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_unknown_or_missing_op_errors(self) -> None:
        for bad in ({"path": "/a"}, {"op": "merge", "path": "/a"}):
            with self.subTest(op=bad), self.assertRaises(JsonPatchError):
                apply_patch({}, [bad])

    def test_missing_or_non_string_path_errors(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove"}])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": 3}])

    def test_missing_value_errors(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op), self.assertRaises(JsonPatchError):
                apply_patch({"a": 1}, [{"op": op, "path": "/a"}])

    def test_missing_or_non_string_from_errors(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "copy", "path": "/b"}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": 1, "path": "/b"}])

    def test_error_types_share_base(self) -> None:
        self.assertTrue(issubclass(JsonPointerError, JsonPatchError))
        self.assertTrue(issubclass(JsonPatchError, ValueError))


if __name__ == "__main__":
    unittest.main()
