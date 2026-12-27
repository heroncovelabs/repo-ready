import copy
import unittest

from repo_ready.json_patch_engine_d27n2_011 import (
    JsonPatchError,
    PatchTestFailedError,
    apply_patch,
    escape_token,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class TestPointerEscaping(unittest.TestCase):
    def test_unescape_tilde_one_and_tilde_zero(self) -> None:
        self.assertEqual(unescape_token("a~1b"), "a/b")
        self.assertEqual(unescape_token("m~0n"), "m~n")
        self.assertEqual(unescape_token("~01"), "~1")
        self.assertEqual(unescape_token("~10"), "/0")

    def test_bad_escape_is_rejected(self) -> None:
        for bad in ("~", "~2", "a~b", "x~"):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                unescape_token(bad)

    def test_escape_token_is_inverse(self) -> None:
        self.assertEqual(escape_token("a/b~c"), "a~1b~0c")
        self.assertEqual(unescape_token(escape_token("a/b~c")), "a/b~c")

    def test_parse_pointer(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b/c"), ["a/b", "c"])

    def test_pointer_must_start_with_slash(self) -> None:
        for bad in ("a", "a/b", " /a"):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)

    def test_pointer_must_be_string(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer(None)  # type: ignore[arg-type]

    def test_resolve_pointer_over_dicts_and_lists(self) -> None:
        doc = {"a/b": {"m~n": [10, {"x": 3}]}}
        self.assertEqual(resolve_pointer(doc, "/a~1b/m~0n/0"), 10)
        self.assertEqual(resolve_pointer(doc, "/a~1b/m~0n/1/x"), 3)
        self.assertEqual(resolve_pointer(doc, ""), doc)

    def test_resolve_pointer_errors(self) -> None:
        doc = {"a": [1, 2]}
        for bad in ("/missing", "/a/5", "/a/-", "/a/01", "/a/x", "/a/0/b"):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, bad)


class TestOperations(unittest.TestCase):
    def test_add_member_and_array_insert(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
            {"a": 1, "b": 2},
        )
        self.assertEqual(
            apply_patch({"l": [1, 3]}, [{"op": "add", "path": "/l/1", "value": 2}]),
            {"l": [1, 2, 3]},
        )

    def test_add_append_with_dash_and_end_index(self) -> None:
        self.assertEqual(
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/-", "value": 2}]),
            {"l": [1, 2]},
        )
        self.assertEqual(
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/1", "value": 2}]),
            {"l": [1, 2]},
        )

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_value_is_copied(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})

    def test_remove_member_and_element(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2}
        )
        self.assertEqual(
            apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/0"}]),
            {"l": [2, 3]},
        )

    def test_replace_member_and_element(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]),
            {"a": "x"},
        )
        self.assertEqual(
            apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/1", "value": 5}]),
            {"l": [1, 5]},
        )

    def test_move_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": {"x": 1}, "b": {}}, [{"op": "move", "from": "/a/x", "path": "/b/y"}]),
            {"a": {}, "b": {"y": 1}},
        )

    def test_move_array_element(self) -> None:
        self.assertEqual(
            apply_patch({"l": [1, 2, 3]}, [{"op": "move", "from": "/l/0", "path": "/l/-"}]),
            {"l": [2, 3, 1]},
        )

    def test_move_onto_same_path_is_noop(self) -> None:
        doc = {"a": 1}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_into_own_descendant_is_rejected(self) -> None:
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_copy_member_is_deep(self) -> None:
        result = apply_patch(
            {"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}]
        )
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})

    def test_copy_array_element(self) -> None:
        self.assertEqual(
            apply_patch({"l": [1]}, [{"op": "copy", "from": "/l/0", "path": "/l/-"}]),
            {"l": [1, 1]},
        )

    def test_test_op_passes_and_returns_document(self) -> None:
        self.assertEqual(
            apply_patch({"a": [1, {"b": True}]}, [{"op": "test", "path": "/a", "value": [1, {"b": True}]}]),
            {"a": [1, {"b": True}]},
        )

    def test_test_op_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(PatchTestFailedError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchTestFailedError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_sequential_operations(self) -> None:
        result = apply_patch(
            {"a": [1]},
            [
                {"op": "add", "path": "/a/-", "value": 2},
                {"op": "replace", "path": "/a/0", "value": 0},
                {"op": "remove", "path": "/a/1"},
            ],
        )
        self.assertEqual(result, {"a": [0]})


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 99},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaises(PatchTestFailedError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failed_later_operation_leaves_input_unchanged(self) -> None:
        doc = {"a": {"b": 1}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [
                    {"op": "remove", "path": "/a/b"},
                    {"op": "remove", "path": "/missing"},
                ],
            )
        self.assertEqual(doc, snapshot)

    def test_patch_list_is_not_mutated(self) -> None:
        patch = [{"op": "add", "path": "/x", "value": {"y": 1}}]
        snapshot = copy.deepcopy(patch)
        apply_patch({}, patch)
        self.assertEqual(patch, snapshot)

    def test_success_returns_new_object(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(doc, {"a": [1]})
        self.assertEqual(result, {"a": [1, 2]})


class TestErrors(unittest.TestCase):
    def assertPatchError(self, document, patch) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(document, patch)

    def test_missing_parent(self) -> None:
        self.assertPatchError({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_missing_member_for_remove_replace_move_copy(self) -> None:
        self.assertPatchError({}, [{"op": "remove", "path": "/a"}])
        self.assertPatchError({}, [{"op": "replace", "path": "/a", "value": 1}])
        self.assertPatchError({}, [{"op": "move", "from": "/a", "path": "/b"}])
        self.assertPatchError({}, [{"op": "copy", "from": "/a", "path": "/b"}])

    def test_invalid_array_indices(self) -> None:
        bad_paths = ["/l/3", "/l/-1", "/l/01", "/l/x", "/l/1.0", "/l/ 0"]
        for path in bad_paths:
            with self.subTest(path=path):
                self.assertPatchError({"l": [1, 2]}, [{"op": "add", "path": path, "value": 0}])
        self.assertPatchError({"l": [1, 2]}, [{"op": "remove", "path": "/l/2"}])
        self.assertPatchError({"l": [1, 2]}, [{"op": "replace", "path": "/l/-", "value": 0}])
        self.assertPatchError({"l": []}, [{"op": "remove", "path": "/l/0"}])

    def test_add_index_beyond_end_rejected(self) -> None:
        self.assertPatchError({"l": [1]}, [{"op": "add", "path": "/l/2", "value": 0}])

    def test_cannot_remove_root(self) -> None:
        self.assertPatchError({"a": 1}, [{"op": "remove", "path": ""}])

    def test_scalar_containers_rejected(self) -> None:
        self.assertPatchError({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.assertPatchError({"a": "s"}, [{"op": "remove", "path": "/a/0"}])
        self.assertPatchError({"a": 1}, [{"op": "replace", "path": "/a/b", "value": 1}])

    def test_unknown_operation(self) -> None:
        self.assertPatchError({}, [{"op": "frobnicate", "path": "/a"}])
        self.assertPatchError({}, [{"path": "/a", "value": 1}])

    def test_operation_must_be_object(self) -> None:
        self.assertPatchError({}, ["add"])

    def test_missing_or_non_string_path(self) -> None:
        self.assertPatchError({}, [{"op": "remove"}])
        self.assertPatchError({}, [{"op": "remove", "path": 3}])

    def test_missing_value_for_add_replace_test(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op):
                self.assertPatchError({"a": 1}, [{"op": op, "path": "/a"}])

    def test_missing_from_for_move_and_copy(self) -> None:
        self.assertPatchError({"a": 1}, [{"op": "move", "path": "/b"}])
        self.assertPatchError({"a": 1}, [{"op": "copy", "path": "/b", "from": 1}])

    def test_patch_must_be_list(self) -> None:
        for bad in ({"op": "add"}, "add", None):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                apply_patch({}, bad)  # type: ignore[arg-type]

    def test_invalid_pointer_in_operation(self) -> None:
        self.assertPatchError({"a": 1}, [{"op": "remove", "path": "a"}])
        self.assertPatchError({"a": 1}, [{"op": "remove", "path": "/a~2"}])

    def test_test_failure_is_a_json_patch_error(self) -> None:
        self.assertTrue(issubclass(PatchTestFailedError, JsonPatchError))

    def test_slash_pointer_addresses_empty_string_key(self) -> None:
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/", "value": 1}]), {"": 1}
        )

    def test_move_last_array_element_to_front(self) -> None:
        self.assertEqual(
            apply_patch({"l": [1, 2, 3]}, [{"op": "move", "from": "/l/2", "path": "/l/0"}]),
            {"l": [3, 1, 2]},
        )

    def test_test_op_on_root_pointer(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "test", "path": "", "value": {"a": 1}}]),
            {"a": 1},
        )
        with self.assertRaises(PatchTestFailedError):
            apply_patch({"a": 1}, [{"op": "test", "path": "", "value": {"a": 2}}])

    def test_copy_overwrites_existing_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1, "b": 2}, [{"op": "copy", "from": "/a", "path": "/b"}]),
            {"a": 1, "b": 1},
        )

    def test_error_message_names_operation_index(self) -> None:
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch({}, [{"op": "remove", "path": "/x"}])
        self.assertIn("operation 0", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
