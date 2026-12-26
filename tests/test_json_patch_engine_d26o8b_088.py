import copy
import unittest

from repo_ready.json_patch_engine_d26o8b_088 import JsonPatchError, apply_patch, parse_pointer


class TestPointer(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_tokens_split_on_slash(self) -> None:
        self.assertEqual(parse_pointer("/a/b/0"), ["a", "b", "0"])

    def test_escapes_decode(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])

    def test_escape_order_is_correct(self) -> None:
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_empty_token_is_allowed(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])

    def test_pointer_without_leading_slash_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_invalid_tilde_escape_rejected(self) -> None:
        for bad in ("/a~", "/a~2", "/~"):
            with self.assertRaises(JsonPatchError):
                parse_pointer(bad)

    def test_non_string_pointer_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer(None)


class TestInvalidArrayIndex(unittest.TestCase):
    def test_malformed_index_rejected_by_every_op(self) -> None:
        for bad in ("-1", "01", "+1", "1.0", "a", " 1"):
            ops = (
                {"op": "add", "path": f"/{bad}", "value": 0},
                {"op": "remove", "path": f"/{bad}"},
                {"op": "replace", "path": f"/{bad}", "value": 0},
                {"op": "test", "path": f"/{bad}", "value": 1},
            )
            for op in ops:
                with self.subTest(index=bad, op=op["op"]):
                    with self.assertRaises(JsonPatchError):
                        apply_patch([1, 2], [op])

    def test_malformed_index_in_middle_of_pointer_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [{"a": 1}]}, [{"op": "replace", "path": "/l/x/a", "value": 2}])

    def test_index_zero_is_valid(self) -> None:
        self.assertEqual(apply_patch([[5]], [{"op": "replace", "path": "/0/0", "value": 6}]), [[6]])


class TestAdd(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 5}]), {"a": 5})

    def test_add_array_element_at_index(self) -> None:
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])

    def test_add_array_append_with_dash(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])

    def test_add_array_at_length_appends(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [7]}]), [7])

    def test_add_index_beyond_length_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])

    def test_add_missing_parent_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_into_scalar_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])


class TestRemove(unittest.TestCase):
    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element_shifts(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_member_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_array_index_out_of_range_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_remove_dash_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_remove_root_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class TestReplace(unittest.TestCase):
    def test_replace_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"})

    def test_replace_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 9}]), [9, 2])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)

    def test_replace_missing_member_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_replace_missing_array_index_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 1}])


class TestMoveCopy(unittest.TestCase):
    def test_move_object_member(self) -> None:
        result = apply_patch({"a": {"x": 1}}, [{"op": "move", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"b": {"x": 1}})

    def test_move_array_element(self) -> None:
        result = apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/2"}])
        self.assertEqual(result, [2, 3, 1])

    def test_move_into_own_descendant_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/c"}])

    def test_move_missing_source_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])

    def test_copy_duplicates_value(self) -> None:
        result = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": [1], "b": [1]})

    def test_copy_is_deep(self) -> None:
        source = {"a": {"x": 1}}
        result = apply_patch(source, [{"op": "copy", "from": "/a", "path": "/b"}])
        result["b"]["x"] = 2
        self.assertEqual(result["a"]["x"], 1)

    def test_copy_missing_source_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])


class TestTest(unittest.TestCase):
    def test_test_passes_returns_document(self) -> None:
        doc = {"a": [1, 2]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, 2]}]), doc)

    def test_test_mismatch_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_bool_is_not_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_test_missing_path_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self) -> None:
        doc = {"a": 1, "list": [1]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, original)

    def test_failure_mid_patch_leaves_input_untouched(self) -> None:
        doc = {"a": [1, 2]}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "remove", "path": "/a/0"}, {"op": "remove", "path": "/zz"}])
        self.assertEqual(doc, {"a": [1, 2]})

    def test_input_patch_not_mutated(self) -> None:
        patch = [{"op": "add", "path": "/x", "value": {"k": [1]}}]
        snapshot = copy.deepcopy(patch)
        apply_patch({}, patch)
        self.assertEqual(patch, snapshot)

    def test_added_value_is_copied(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/x", "value": value}])
        result["x"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class TestEscapingInPatches(unittest.TestCase):
    def test_slash_and_tilde_keys(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1}, {"op": "add", "path": "/m~0n", "value": 2}])
        self.assertEqual(result, {"a/b": 1, "m~n": 2})

    def test_escaped_key_is_found_by_test(self) -> None:
        result = apply_patch({"a/b": 1}, [{"op": "test", "path": "/a~1b", "value": 1}])
        self.assertEqual(result, {"a/b": 1})


class TestMalformedPatch(unittest.TestCase):
    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})

    def test_operation_must_be_object(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_unknown_op_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "frobnicate", "path": ""}])

    def test_unhashable_op_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": ["add"], "path": ""}])

    def test_missing_path_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove"}])

    def test_missing_value_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "path": "/a"}])

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)


if __name__ == "__main__":
    unittest.main()
