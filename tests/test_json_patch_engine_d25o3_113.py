import unittest

from repo_ready.json_patch_engine_d25o3_113 import (
    JsonPatchError,
    PatchError,
    PointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class TestPointer(unittest.TestCase):
    def test_unescape_tilde_one_and_tilde_zero(self) -> None:
        self.assertEqual(unescape_token("a~1b"), "a/b")
        self.assertEqual(unescape_token("m~0n"), "m~n")
        self.assertEqual(unescape_token("~01"), "~1")

    def test_invalid_escape_is_rejected(self) -> None:
        for token in ("a~", "~2", "x~"):
            with self.assertRaises(PointerError):
                unescape_token(token)

    def test_parse_pointer_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b/c~0d/0"), ["a/b", "c~d", "0"])

    def test_pointer_must_start_with_slash(self) -> None:
        with self.assertRaises(PointerError):
            parse_pointer("a/b")

    def test_pointer_wrong_type(self) -> None:
        with self.assertRaises(PointerError):
            parse_pointer(None)  # type: ignore[arg-type]

    def test_resolve_dict_and_list(self) -> None:
        doc = {"a/b": {"c~d": [10, {"x": True}]}}
        self.assertEqual(resolve_pointer(doc, "/a~1b/c~0d/0"), 10)
        self.assertEqual(resolve_pointer(doc, "/a~1b/c~0d/1/x"), True)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_rejects_bad_indices(self) -> None:
        doc = {"l": [1, 2]}
        for pointer in ("/l/2", "/l/-", "/l/01", "/l/x", "/l/-1"):
            with self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)

    def test_resolve_missing_member_and_scalar_parent(self) -> None:
        with self.assertRaises(PatchError):
            resolve_pointer({"a": 1}, "/b")
        with self.assertRaises(PatchError):
            resolve_pointer({"a": 1}, "/a/b")


class TestOperations(unittest.TestCase):
    def test_add_member_and_array_insert(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
            {"a": 1, "b": 2},
        )
        self.assertEqual(
            apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]),
            [1, 2, 3],
        )

    def test_add_append_with_dash(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])

    def test_add_at_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_out_of_range_index_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "add", "path": "/3", "value": 2}])

    def test_add_missing_parent_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 2}])

    def test_remove_member_and_element(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_replace_member_and_element(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]),
            {"a": "x"},
        )
        self.assertEqual(
            apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 5}]),
            [5, 2],
        )

    def test_replace_missing_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_move_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": {"x": 1}, "b": 2}, [{"op": "move", "from": "/a/x", "path": "/b"}]),
            {"a": {}, "b": 1},
        )

    def test_move_into_descendant_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_copy_member(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": [1], "b": [1]})
        result["b"].append(2)
        self.assertEqual(result["a"], [1])

    def test_copy_missing_source_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])

    def test_test_success_returns_document(self) -> None:
        self.assertEqual(
            apply_patch({"a": [1, {"b": None}]}, [{"op": "test", "path": "/a", "value": [1, {"b": None}]}]),
            {"a": [1, {"b": None}]},
        )

    def test_test_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_unknown_operation_and_missing_fields(self) -> None:
        for op in (
            {"op": "frob", "path": "/a"},
            {"path": "/a"},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "move", "path": "/a"},
            {"op": "copy", "from": "/a", "path": 3},
            "not-an-object",
        ):
            with self.assertRaises(PatchError):
                apply_patch({}, [op])

    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, {"op": "add"})

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)

    def test_malformed_pointer_in_operation(self) -> None:
        with self.assertRaises(PointerError):
            apply_patch({}, [{"op": "add", "path": "a", "value": 1}])


class TestAtomicityAndPurity(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(PatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, {"a": 1, "list": [1, 2]})

    def test_input_patch_values_are_not_aliased(self) -> None:
        value = {"x": [1]}
        patch = [{"op": "add", "path": "/a", "value": value}]
        result = apply_patch({}, patch)
        result["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})
        self.assertEqual(patch[0]["value"], {"x": [1]})


if __name__ == "__main__":
    unittest.main()
