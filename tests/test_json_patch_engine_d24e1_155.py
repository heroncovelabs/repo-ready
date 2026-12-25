import copy
import unittest

from repo_ready.json_patch_engine_d24e1_155 import PatchError, PointerError, apply_patch, parse_pointer


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_escapes_are_decoded_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/c~0d/~01"), ["a/b", "c~d", "~1"])

    def test_empty_token_is_allowed(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])

    def test_pointer_must_start_with_slash(self) -> None:
        with self.assertRaises(PointerError):
            parse_pointer("a/b")

    def test_invalid_tilde_escape(self) -> None:
        for pointer in ("/a~2", "/a~", "/~"):
            with self.subTest(pointer=pointer), self.assertRaises(PointerError):
                parse_pointer(pointer)

    def test_non_string_pointer(self) -> None:
        with self.assertRaises(PointerError):
            parse_pointer(None)  # type: ignore[arg-type]


class TestAddRemoveReplace(unittest.TestCase):
    def test_add_object_member(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}])
        self.assertEqual(result, {"a": 1, "b": 2})

    def test_add_replaces_existing_object_member(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}])
        self.assertEqual(result, {"a": 9})

    def test_add_array_element_inserts_before_index(self) -> None:
        result = apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}])
        self.assertEqual(result, [1, 2, 3])

    def test_add_array_end_with_dash_and_index_length(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [0]}]), [0])

    def test_remove_object_member_and_array_element(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_root_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_replace_member_and_element(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 7}]), [7, 2])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_replace_missing_target_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 2}])


class TestMoveCopyTest(unittest.TestCase):
    def test_move_member(self) -> None:
        result = apply_patch({"a": {"x": 1}}, [{"op": "move", "from": "/a/x", "path": "/b"}])
        self.assertEqual(result, {"a": {}, "b": 1})

    def test_move_array_element(self) -> None:
        result = apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/2"}])
        self.assertEqual(result, [2, 3, 1])

    def test_move_into_own_descendant_is_rejected(self) -> None:
        document = {"a": {"b": 1}}
        with self.assertRaises(PatchError):
            apply_patch(document, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertEqual(document, {"a": {"b": 1}})

    def test_copy_keeps_source_and_deep_copies(self) -> None:
        result = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": [1], "b": [1]})
        result["b"].append(2)
        self.assertEqual(result["a"], [1])

    def test_copy_missing_source_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "copy", "from": "/x", "path": "/y"}])

    def test_test_op_passes_on_equal_value(self) -> None:
        document = {"a": [1, {"b": None}]}
        self.assertEqual(apply_patch(document, [{"op": "test", "path": "/a", "value": [1, {"b": None}]}]), document)

    def test_test_op_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_test_op_distinguishes_string_from_number(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": "1"}])


class TestAtomicRollback(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        document = {"a": 1, "list": [1, 2]}
        original = copy.deepcopy(document)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(PatchError) as ctx:
            apply_patch(document, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(document, original)

    def test_failure_on_later_op_keeps_input_unchanged(self) -> None:
        document = [1, [2]]
        with self.assertRaises(PatchError):
            apply_patch(document, [{"op": "replace", "path": "/1/0", "value": 5}, {"op": "remove", "path": "/9"}])
        self.assertEqual(document, [1, [2]])

    def test_input_patch_is_not_mutated(self) -> None:
        patch = [{"op": "add", "path": "/a", "value": {"x": [1]}}]
        snapshot = copy.deepcopy(patch)
        result = apply_patch({}, patch)
        result["a"]["x"].append(2)
        self.assertEqual(patch, snapshot)

    def test_empty_patch_returns_equal_copy(self) -> None:
        document = {"a": [1]}
        result = apply_patch(document, [])
        self.assertEqual(result, document)
        self.assertIsNot(result, document)


class TestEdgeErrors(unittest.TestCase):
    def test_invalid_array_indices(self) -> None:
        for token in ("01", "-1", "x", "1.0", "", " 1"):
            with self.subTest(token=token), self.assertRaises(PatchError):
                apply_patch([1, 2], [{"op": "add", "path": "/" + token, "value": 0}])

    def test_array_index_out_of_range(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1, 2], [{"op": "add", "path": "/3", "value": 0}])
        with self.assertRaises(PatchError):
            apply_patch([1, 2], [{"op": "remove", "path": "/2"}])
        with self.assertRaises(PatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/2", "value": 0}])

    def test_missing_parent_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_traversal_into_scalar_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a/b", "value": 1}])

    def test_escaped_member_names_round_trip(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1}, {"op": "add", "path": "/m~0n", "value": 2}])
        self.assertEqual(result, {"a/b": 1, "m~n": 2})

    def test_malformed_operations(self) -> None:
        bad_patches = [
            "not a list",
            [None],
            [{"op": "frob", "path": "/a"}],
            [{"op": "add", "path": "/a"}],
            [{"op": "replace", "path": "/a"}],
            [{"op": "test", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            [{"op": "copy", "path": "/a", "from": 3}],
            [{"op": "add", "value": 1}],
            [{"op": "add", "path": "a", "value": 1}],
        ]
        for patch in bad_patches:
            with self.subTest(patch=patch), self.assertRaises(PatchError):
                apply_patch({}, patch)

    def test_patch_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PatchError, ValueError))
        self.assertTrue(issubclass(PointerError, PatchError))


if __name__ == "__main__":
    unittest.main()
