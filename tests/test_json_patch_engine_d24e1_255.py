import unittest

from repo_ready.json_patch_engine_d24e1_255 import (
    JsonPatchError,
    JsonPointerError,
    PatchTestError,
    apply_patch,
    is_valid_pointer,
    parse_pointer,
    unescape_token,
)


class TestPointer(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescape_tilde_one_and_tilde_zero(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/c~0d"), ["a/b", "c~d"])
        self.assertEqual(unescape_token("~01"), "~1")

    def test_invalid_pointers(self) -> None:
        for bad in ["a", "/a~2", "/a~", "~0", None, 3]:
            with self.subTest(pointer=bad):
                with self.assertRaises(JsonPointerError):
                    parse_pointer(bad)
                self.assertFalse(is_valid_pointer(bad))
        self.assertTrue(is_valid_pointer("/a/b"))

    def test_unescape_rejects_non_string(self) -> None:
        with self.assertRaises(JsonPointerError):
            unescape_token(None)  # type: ignore[arg-type]


class TestOperations(unittest.TestCase):
    def test_add_object_member_and_list_insert(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(doc, [
            {"op": "add", "path": "/b", "value": True},
            {"op": "add", "path": "/a/1", "value": 2},
            {"op": "add", "path": "/a/-", "value": 4},
        ])
        self.assertEqual(result, {"a": [1, 2, 3, 4], "b": True})

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"x": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        result = apply_patch({"a": {"b": 1, "c": 2}, "l": [1, 2]}, [
            {"op": "remove", "path": "/a/b"},
            {"op": "remove", "path": "/l/0"},
        ])
        self.assertEqual(result, {"a": {"c": 2}, "l": [2]})

    def test_replace(self) -> None:
        result = apply_patch({"a": 1, "l": [1, 2]}, [
            {"op": "replace", "path": "/a", "value": "x"},
            {"op": "replace", "path": "/l/1", "value": 9},
        ])
        self.assertEqual(result, {"a": "x", "l": [1, 9]})

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_move(self) -> None:
        result = apply_patch({"a": {"b": [1, 2]}, "c": 0}, [
            {"op": "move", "from": "/a/b/0", "path": "/c"},
        ])
        self.assertEqual(result, {"a": {"b": [2]}, "c": 1})

    def test_move_onto_itself_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_into_descendant_rejected(self) -> None:
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "", "path": "/x"}])

    def test_copy_is_deep(self) -> None:
        doc = {"a": {"b": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        result["c"]["b"].append(2)
        self.assertEqual(result["a"]["b"], [1])

    def test_test_op_success(self) -> None:
        doc = {"a": [1, {"b": None}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": None}]}]), doc)

    def test_test_op_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(PatchTestError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchTestError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_numeric_equality_int_float(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self) -> None:
        doc = {"a": 1, "l": [1]}
        snapshot = {"a": 1, "l": [1]}
        with self.assertRaises(PatchTestError):
            apply_patch(doc, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "replace", "path": "/l/0", "value": 5},
                {"op": "test", "path": "/a", "value": 99},
            ])
        self.assertEqual(doc, snapshot)

    def test_input_not_mutated_on_success(self) -> None:
        doc = {"a": [1]}
        value = {"z": 1}
        result = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": value}])
        self.assertEqual(doc, {"a": [1]})
        result["a"][1]["z"] = 2
        self.assertEqual(value, {"z": 1})

    def test_patch_value_not_aliased(self) -> None:
        patch = [{"op": "add", "path": "/x", "value": [1]}]
        result = apply_patch({}, patch)
        result["x"].append(2)
        self.assertEqual(patch[0]["value"], [1])


class TestErrors(unittest.TestCase):
    def assertFails(self, doc, patch, exc=JsonPatchError) -> None:
        with self.assertRaises(exc):
            apply_patch(doc, patch)

    def test_patch_must_be_list(self) -> None:
        self.assertFails({}, {"op": "add"})
        self.assertFails({}, None)

    def test_operation_must_be_object(self) -> None:
        self.assertFails({}, ["add"])

    def test_unknown_operation(self) -> None:
        self.assertFails({}, [{"op": "frob", "path": ""}])
        self.assertFails({}, [{"path": ""}])

    def test_missing_members(self) -> None:
        self.assertFails({}, [{"op": "add", "path": "/a"}])
        self.assertFails({}, [{"op": "test", "path": "/a"}])
        self.assertFails({}, [{"op": "replace", "path": "/a"}])
        self.assertFails({}, [{"op": "remove"}])
        self.assertFails({}, [{"op": "copy", "path": "/a"}])
        self.assertFails({}, [{"op": "move", "path": "/a"}])
        self.assertFails({}, [{"op": "copy", "from": "/a", "path": "/b"}], JsonPointerError)

    def test_missing_parent(self) -> None:
        self.assertFails({}, [{"op": "add", "path": "/a/b", "value": 1}], JsonPointerError)

    def test_invalid_array_indices(self) -> None:
        doc = {"l": [1, 2]}
        for path in ["/l/2", "/l/-", "/l/01", "/l/-1", "/l/x", "/l/ 1", "/l/+1"]:
            with self.subTest(path=path):
                self.assertFails(doc, [{"op": "replace", "path": path, "value": 0}], JsonPointerError)
        self.assertFails(doc, [{"op": "add", "path": "/l/3", "value": 0}], JsonPointerError)
        self.assertFails(doc, [{"op": "add", "path": "/l/01", "value": 0}], JsonPointerError)
        self.assertFails(doc, [{"op": "remove", "path": "/l/2"}], JsonPointerError)
        self.assertFails(doc, [{"op": "remove", "path": "/l/-"}], JsonPointerError)

    def test_missing_target(self) -> None:
        self.assertFails({"a": 1}, [{"op": "remove", "path": "/b"}], JsonPointerError)
        self.assertFails({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}], JsonPointerError)
        self.assertFails({"a": 1}, [{"op": "copy", "from": "/b", "path": "/c"}], JsonPointerError)
        self.assertFails({"a": 1}, [{"op": "move", "from": "/b", "path": "/c"}], JsonPointerError)

    def test_traverse_into_scalar(self) -> None:
        self.assertFails({"a": 1}, [{"op": "test", "path": "/a/b", "value": 1}], JsonPointerError)

    def test_cannot_remove_root(self) -> None:
        self.assertFails({}, [{"op": "remove", "path": ""}], JsonPointerError)

    def test_invalid_escape_in_patch_path(self) -> None:
        self.assertFails({"a": 1}, [{"op": "remove", "path": "/a~2"}], JsonPointerError)

    def test_escaped_keys_in_operations(self) -> None:
        result = apply_patch({}, [
            {"op": "add", "path": "/a~1b", "value": 1},
            {"op": "add", "path": "/m~0n", "value": 2},
        ])
        self.assertEqual(result, {"a/b": 1, "m~n": 2})


if __name__ == "__main__":
    unittest.main()
