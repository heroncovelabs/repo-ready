import copy
import unittest

from repo_ready.json_patch_engine_d25o5_176 import (
    JsonPatchError,
    apply_patch,
    escape_token,
    parse_pointer,
    unescape_token,
)


class TestPointer(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_tokens_are_split_and_unescaped(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/0"), ["a/b", "m~n", "0"])

    def test_escape_order_is_tilde_then_slash(self) -> None:
        self.assertEqual(unescape_token("~01"), "~1")
        self.assertEqual(unescape_token("~1"), "/")
        self.assertEqual(escape_token("a/b~c"), "a~1b~0c")

    def test_pointer_must_start_with_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_invalid_escape_is_rejected(self) -> None:
        for bad in ("/a~2", "/a~", "/~"):
            with self.assertRaises(JsonPatchError):
                parse_pointer(bad)

    def test_non_string_pointer_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_pointer(None)
        with self.assertRaises(TypeError):
            escape_token(1)


class TestAddRemoveReplace(unittest.TestCase):
    def test_add_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_overwrites_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 5}]), {"a": 5})

    def test_add_list_element_at_index_and_end(self) -> None:
        doc = {"l": [1, 2, 3]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/0", "value": 0}]), {"l": [0, 1, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/3", "value": 4}]), {"l": [1, 2, 3, 4]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/-", "value": 4}]), {"l": [1, 2, 3, 4]})

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_with_missing_parent_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/x/y", "value": 1}])

    def test_add_index_out_of_range_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/2", "value": 1}])

    def test_remove_member_and_element(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/1"}]), {"l": [1, 3]})

    def test_remove_missing_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_dash_and_whole_document_fail(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/-"}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_replace_member_and_element(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"})
        self.assertEqual(apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/1", "value": 7}]), {"l": [1, 7]})

    def test_replace_missing_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/1", "value": 1}])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)


class TestMoveCopyTest(unittest.TestCase):
    def test_move_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": {"x": 1}, "b": {}}, [{"op": "move", "from": "/a/x", "path": "/b/y"}]),
            {"a": {}, "b": {"y": 1}},
        )

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_into_own_child_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_missing_source_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])

    def test_copy_duplicates_value(self) -> None:
        doc = {"a": [1, {"k": 2}]}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": [1, {"k": 2}], "b": [1, {"k": 2}]})
        result["b"][1]["k"] = 99
        self.assertEqual(result["a"][1]["k"], 2)

    def test_copy_missing_source_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])

    def test_test_passes_on_equal_value(self) -> None:
        doc = {"a": [1, 2.0, {"x": None}], "t": True}
        self.assertEqual(
            apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, 2, {"x": None}]}]),
            doc,
        )

    def test_test_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_test_missing_path_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])


class TestAtomicityAndInputs(unittest.TestCase):
    def test_failed_test_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, {"a": 1, "list": [1, 2]})

    def test_input_document_and_patch_are_not_mutated(self) -> None:
        doc = {"a": {"b": [1]}}
        patch = [
            {"op": "add", "path": "/a/b/-", "value": {"c": 2}},
            {"op": "move", "from": "/a/b/0", "path": "/d"},
        ]
        doc_before = copy.deepcopy(doc)
        patch_before = copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        self.assertEqual(result, {"a": {"b": [{"c": 2}]}, "d": 1})
        self.assertEqual(doc, doc_before)
        self.assertEqual(patch, patch_before)

    def test_added_value_is_copied(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})

    def test_escaped_pointer_addresses_member(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}])
        self.assertEqual(result, {"a/b~c": 1})

    def test_malformed_operations_fail(self) -> None:
        bad_patches = [
            "not a list",
            [["add"]],
            [{"op": "frob", "path": "/a"}],
            [{"path": "/a", "value": 1}],
            [{"op": "add", "path": "/a"}],
            [{"op": "add", "value": 1}],
            [{"op": "add", "path": 5, "value": 1}],
            [{"op": "copy", "path": "/a"}],
            [{"op": "copy", "from": 1, "path": "/a"}],
        ]
        for patch in bad_patches:
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError):
                    apply_patch({}, patch)

    def test_leading_zero_and_non_numeric_index_fail(self) -> None:
        for path in ("/l/01", "/l/x", "/l/-1"):
            with self.subTest(path=path):
                with self.assertRaises(JsonPatchError):
                    apply_patch({"l": [1, 2]}, [{"op": "replace", "path": path, "value": 0}])

    def test_traversing_scalar_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)


if __name__ == "__main__":
    unittest.main()
