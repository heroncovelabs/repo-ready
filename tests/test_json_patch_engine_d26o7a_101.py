import copy
import unittest

from repo_ready.json_patch_engine_d26o7a_101 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    get_pointer,
    parse_pointer,
)


class ParsePointerTests(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/b"), ["a", "b"])
        self.assertEqual(parse_pointer("/"), [""])

    def test_unescapes_tilde_one_and_tilde_zero(self) -> None:
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])
        self.assertEqual(parse_pointer("/~10"), ["/0"])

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

    def test_get_pointer_traverses_dicts_and_lists(self) -> None:
        doc = {"a": [{"b/c": 1}, {"d~e": [10, 20]}]}
        self.assertEqual(get_pointer(doc, "/a/0/b~1c"), 1)
        self.assertEqual(get_pointer(doc, "/a/1/d~0e/1"), 20)
        self.assertIs(get_pointer(doc, ""), doc)

    def test_get_pointer_errors(self) -> None:
        doc = {"a": [1, 2], "s": "x"}
        for bad in ("/missing", "/a/2", "/a/-", "/a/01", "/a/+1", "/s/0", "/a/0/x"):
            with self.subTest(pointer=bad), self.assertRaises(JsonPointerError):
                get_pointer(doc, bad)


class OperationTests(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_overwrites_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 5}]), {"a": 5})

    def test_add_list_index_and_append(self) -> None:
        doc = {"l": [1, 3]}
        result = apply_patch(doc, [
            {"op": "add", "path": "/l/1", "value": 2},
            {"op": "add", "path": "/l/-", "value": 4},
            {"op": "add", "path": "/l/0", "value": 0},
        ])
        self.assertEqual(result, {"l": [0, 1, 2, 3, 4]})

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove_member_and_element(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/1"}]), {"l": [1, 3]})

    def test_remove_root_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_replace_member_and_element(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 9}]), {"a": 9})
        self.assertEqual(apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/0", "value": 7}]), {"l": [7, 2]})

    def test_replace_requires_existing_target(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 9}])
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/1", "value": 9}])

    def test_move_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": {"x": 1}, "b": {}}, [{"op": "move", "from": "/a/x", "path": "/b/y"}]),
            {"a": {}, "b": {"y": 1}},
        )

    def test_move_list_element(self) -> None:
        self.assertEqual(
            apply_patch({"l": [1, 2, 3]}, [{"op": "move", "from": "/l/0", "path": "/l/-"}]),
            {"l": [2, 3, 1]},
        )

    def test_move_onto_same_path_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_into_own_descendant_is_error(self) -> None:
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "", "path": "/x"}])

    def test_move_missing_source_is_error(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/zz", "path": "/b"}])

    def test_copy_member_is_deep(self) -> None:
        doc = {"a": {"x": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})
        self.assertEqual(doc, {"a": {"x": [1]}})

    def test_copy_missing_source_is_error(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/nope", "path": "/b"}])

    def test_test_op_passes_and_fails(self) -> None:
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": "x"}]), doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": "y"}])

    def test_test_op_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": 0}])
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}])

    def test_test_op_compares_nested_containers(self) -> None:
        apply_patch({"a": {"k": [1, 2]}}, [{"op": "test", "path": "/a", "value": {"k": [1, 2]}}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {"k": [1, 2]}}, [{"op": "test", "path": "/a", "value": {"k": [1]}}])


class AtomicityAndInputTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self) -> None:
        doc = {"a": 1, "l": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/l/0"},
            {"op": "test", "path": "/a", "value": 999},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, snapshot)

    def test_failed_later_op_leaves_input_untouched(self) -> None:
        doc = {"l": [1]}
        with self.assertRaises(JsonPointerError):
            apply_patch(doc, [{"op": "add", "path": "/l/-", "value": 2}, {"op": "remove", "path": "/x"}])
        self.assertEqual(doc, {"l": [1]})

    def test_input_and_patch_values_not_mutated(self) -> None:
        doc = {"a": {"x": 1}}
        value = {"v": [1]}
        patch = [
            {"op": "add", "path": "/b", "value": value},
            {"op": "add", "path": "/b/v/-", "value": 2},
        ]
        result = apply_patch(doc, patch)
        self.assertEqual(result["b"], {"v": [1, 2]})
        self.assertEqual(value, {"v": [1]})
        self.assertEqual(patch[0]["value"], {"v": [1]})
        self.assertEqual(doc, {"a": {"x": 1}})

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)


class EdgeErrorTests(unittest.TestCase):
    def test_invalid_array_indices(self) -> None:
        doc = {"l": [1, 2]}
        for index in ("-1", "01", "x", "", "+0", " 0"):
            with self.subTest(index=index), self.assertRaises(JsonPointerError):
                apply_patch(doc, [{"op": "add", "path": f"/l/{index}", "value": 0}])
        with self.assertRaises(JsonPointerError):
            apply_patch(doc, [{"op": "add", "path": "/l/3", "value": 0}])

    def test_remove_and_replace_reject_dash(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/-"}])
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/-", "value": 0}])

    def test_missing_parent_is_error(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "remove", "path": "/a/b"}])

    def test_scalar_parent_is_error(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_unknown_operation(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])

    def test_malformed_operations(self) -> None:
        bad_ops = [
            "not-an-object",
            {"path": "/a", "value": 1},
            {"op": "add", "value": 1},
            {"op": "add", "path": 3, "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "move", "path": "/a"},
            {"op": "copy", "from": 1, "path": "/a"},
        ]
        for op in bad_ops:
            with self.subTest(op=op), self.assertRaises(JsonPatchError):
                apply_patch({"a": 1}, [op])

    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})  # type: ignore[arg-type]

    def test_error_names_failing_operation_and_keeps_type(self) -> None:
        with self.assertRaises(JsonPointerError) as ctx:
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1}, {"op": "remove", "path": "/zz"}])
        self.assertIn("operation 1", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
