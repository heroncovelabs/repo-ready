import unittest

from repo_ready.json_patch_engine_d25o6a_061 import PatchError, apply_patch, parse_pointer


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_tokens_are_split(self) -> None:
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_escapes_are_decoded(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/c~0d"), ["a/b", "c~d"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])
        self.assertEqual(parse_pointer("/~10"), ["/0"])

    def test_missing_leading_slash_rejected(self) -> None:
        with self.assertRaises(PatchError):
            parse_pointer("a/b")

    def test_bad_tilde_escape_rejected(self) -> None:
        for pointer in ("/a~", "/a~2", "/~"):
            with self.assertRaises(PatchError):
                parse_pointer(pointer)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_pointer(None)


class TestAdd(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_overwrites_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 5}]), {"a": 5})

    def test_add_array_element_at_index(self) -> None:
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])

    def test_add_array_end_with_dash_and_past_end_index(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_index_beyond_end_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])

    def test_add_leading_zero_index_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1, 2], [{"op": "add", "path": "/01", "value": 0}])

    def test_add_non_numeric_index_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "add", "path": "/x", "value": 0}])

    def test_add_missing_parent_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_into_scalar_parent_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])


class TestRemove(unittest.TestCase):
    def test_remove_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_member_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_array_out_of_range_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_remove_root_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class TestReplace(unittest.TestCase):
    def test_replace_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"})

    def test_replace_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 9}]), [9, 2])

    def test_replace_missing_member_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_replace_array_end_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 1}])


class TestMoveCopy(unittest.TestCase):
    def test_move_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": {"x": 1}}, [{"op": "move", "from": "/a/x", "path": "/b"}]),
            {"a": {}, "b": 1},
        )

    def test_move_into_own_descendant_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_missing_source_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])

    def test_copy_member_is_deep(self) -> None:
        result = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": [1], "b": [1]})
        result["b"].append(2)
        self.assertEqual(result["a"], [1])

    def test_copy_missing_source_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])


class TestTest(unittest.TestCase):
    def test_test_passes_on_equal_value(self) -> None:
        doc = {"a": [1, {"b": None}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": None}]}]), doc)

    def test_test_booleans_are_not_numbers(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_missing_path_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_requires_value(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a"}])


class TestAtomicity(unittest.TestCase):
    def test_failed_test_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 2},
        ]
        with self.assertRaises(PatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, {"a": 1, "list": [1, 2]})

    def test_input_document_is_not_mutated_on_success(self) -> None:
        doc = {"a": {"b": [1]}}
        result = apply_patch(doc, [{"op": "add", "path": "/a/b/-", "value": 2}])
        self.assertEqual(result, {"a": {"b": [1, 2]}})
        self.assertEqual(doc, {"a": {"b": [1]}})

    def test_patch_value_is_not_aliased(self) -> None:
        value = {"x": 1}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["x"] = 2
        self.assertEqual(value, {"x": 1})


class TestEdgeErrors(unittest.TestCase):
    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, {"op": "add"})

    def test_operation_must_be_object(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, ["add"])

    def test_unknown_operation_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "merge", "path": "/a"}])

    def test_path_must_be_string(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "remove", "path": None}])

    def test_from_required_for_move(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "move", "path": "/a"}])

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)


if __name__ == "__main__":
    unittest.main()
