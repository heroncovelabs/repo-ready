import copy
import unittest

from repo_ready.json_patch_engine_d24a6_067 import PatchError, PointerError, apply_patch, parse_pointer


class TestPointer(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_tokens_and_escapes(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/0"), ["a/b", "m~n", "0"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_pointers(self) -> None:
        for bad in ("a", "/a~2", "/a~", 5, None):
            with self.assertRaises(PointerError):
                parse_pointer(bad)


class TestAddRemoveReplace(unittest.TestCase):
    def test_add_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_array_insert_shifts(self) -> None:
        result = apply_patch({"l": [1, 3]}, [{"op": "add", "path": "/l/1", "value": 2}])
        self.assertEqual(result, {"l": [1, 2, 3]})

    def test_add_array_end_with_dash(self) -> None:
        result = apply_patch({"l": [1]}, [{"op": "add", "path": "/l/-", "value": 2}])
        self.assertEqual(result, {"l": [1, 2]})

    def test_add_replaces_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_index_past_end_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/2", "value": 0}])

    def test_add_missing_parent_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "add", "path": "/x/y", "value": 0}])

    def test_remove_member_and_element(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/0"}]), {"l": [2, 3]})

    def test_remove_missing_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_root_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_replace_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"})

    def test_replace_missing_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])


class TestMoveCopyTest(unittest.TestCase):
    def test_move_member(self) -> None:
        result = apply_patch({"a": {"x": 1}}, [{"op": "move", "from": "/a/x", "path": "/b"}])
        self.assertEqual(result, {"a": {}, "b": 1})

    def test_move_into_own_descendant_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_missing_source_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "move", "from": "/x", "path": "/y"}])

    def test_copy_is_deep(self) -> None:
        result = apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})

    def test_copy_missing_source_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "copy", "from": "/x", "path": "/y"}])

    def test_test_passes_and_fails(self) -> None:
        doc = {"a": [1, {"b": None}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": None}]), doc)
        with self.assertRaises(PatchError):
            apply_patch(doc, [{"op": "test", "path": "/a/0", "value": 2}])

    def test_test_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_numeric_equality(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})


class TestAtomicityAndInputs(unittest.TestCase):
    def test_failed_test_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "l": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 99},
            {"op": "add", "path": "/l/-", "value": 3},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaises(PatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_input_document_and_patch_not_mutated(self) -> None:
        doc = {"a": {"b": [1]}}
        patch = [{"op": "add", "path": "/a/c", "value": {"d": 2}}, {"op": "move", "from": "/a/b", "path": "/e"}]
        doc_copy = copy.deepcopy(doc)
        patch_copy = copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        self.assertEqual(result, {"a": {"c": {"d": 2}}, "e": [1]})
        self.assertEqual(doc, doc_copy)
        self.assertEqual(patch, patch_copy)

    def test_added_value_is_copied_from_patch(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/x", "value": value}])
        result["x"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class TestEscapingAndEdgeErrors(unittest.TestCase):
    def test_escaped_keys_address_members(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        result = apply_patch(doc, [{"op": "replace", "path": "/a~1b", "value": 10}, {"op": "replace", "path": "/m~0n", "value": 20}])
        self.assertEqual(result, {"a/b": 10, "m~n": 20})

    def test_invalid_escape_fails(self) -> None:
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a~2", "value": 1}])

    def test_leading_zero_index_fails(self) -> None:
        with self.assertRaises(PointerError):
            apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/01", "value": 0}])

    def test_negative_and_non_numeric_index_fails(self) -> None:
        for bad in ("-1", "x", "1.0", ""):
            with self.assertRaises(PointerError):
                apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/" + bad, "value": 0}])

    def test_dash_is_only_valid_for_add(self) -> None:
        with self.assertRaises(PointerError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/-", "value": 0}])

    def test_index_out_of_range_fails(self) -> None:
        with self.assertRaises(PointerError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/1"}])

    def test_traverse_scalar_fails(self) -> None:
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a/b", "value": 1}])

    def test_malformed_patch_fails(self) -> None:
        bad_patches = [
            {"op": "add", "path": "/a", "value": 1},
            [{"op": "frob", "path": "/a"}],
            [{"op": "add", "value": 1}],
            [{"op": "add", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            [{"op": "add", "path": 3, "value": 1}],
            ["not an object"],
        ]
        for patch in bad_patches:
            with self.assertRaises(PatchError):
                apply_patch({}, patch)

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)


class TestMissingParentsAndDescendants(unittest.TestCase):
    def test_move_to_missing_parent_fails_and_keeps_source(self) -> None:
        doc = {"a": {"x": 1}}
        with self.assertRaises(PatchError):
            apply_patch(doc, [{"op": "move", "from": "/a/x", "path": "/missing/y"}])
        self.assertEqual(doc, {"a": {"x": 1}})

    def test_copy_to_missing_parent_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/x/y"}])

    def test_test_on_missing_path_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/b", "value": 1}])

    def test_move_into_descendant_through_escaped_key_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a/b": {"c": 1}}, [{"op": "move", "from": "/a~1b", "path": "/a~1b/c/d"}])

    def test_move_into_descendant_through_list_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"l": [{"k": 1}]}, [{"op": "move", "from": "/l", "path": "/l/0/z"}])


if __name__ == "__main__":
    unittest.main()
