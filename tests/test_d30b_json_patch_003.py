import copy
import dataclasses
import math
import unittest

from repo_ready.d30b_json_patch_003 import (
    MAX_DEPTH,
    MISSING,
    InvalidPatchError,
    JsonPatchError,
    PatchApplyError,
    PatchOperation,
    PatchTestError,
    apply_patch,
    parse_patch,
    parse_pointer,
    validate_json_value,
)


class TestApplyHappyPaths(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_overwrites_existing_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_array_insert_middle(self) -> None:
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])

    def test_add_array_append_with_dash(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])

    def test_add_array_at_end_index(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_remove_object_member_and_array_item(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/0"}]), [2, 3])

    def test_replace_member_and_item(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"})
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 5}]), [1, 5])

    def test_test_passes_and_leaves_document(self) -> None:
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "test", "path": "/a/0", "value": 1}]), {"a": [1]})

    def test_root_replace_and_root_test(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": [1]}]), [1])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": None}]), None)
        self.assertEqual(apply_patch([1], [{"op": "test", "path": "", "value": [1]}]), [1])

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])

    def test_operations_apply_in_order(self) -> None:
        patch = [
            {"op": "add", "path": "/list", "value": []},
            {"op": "add", "path": "/list/-", "value": "x"},
            {"op": "replace", "path": "/list/0", "value": "y"},
        ]
        self.assertEqual(apply_patch({}, patch), {"list": ["y"]})

    def test_tuple_patch_accepted(self) -> None:
        self.assertEqual(apply_patch({}, ({"op": "add", "path": "/a", "value": 1},)), {"a": 1})

    def test_patch_operation_instances_accepted(self) -> None:
        op = PatchOperation(op="add", path="/a", value=1)
        self.assertEqual(apply_patch({}, [op]), {"a": 1})

    def test_test_numeric_equality_and_bool_distinction(self) -> None:
        self.assertEqual(apply_patch([1.0], [{"op": "test", "path": "/0", "value": 1}]), [1.0])
        with self.assertRaises(PatchTestError):
            apply_patch([True], [{"op": "test", "path": "/0", "value": 1}])
        with self.assertRaises(PatchTestError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_test_deep_equality_is_key_order_independent(self) -> None:
        apply_patch({"a": {"x": 1, "y": [2]}}, [{"op": "test", "path": "/a", "value": {"y": [2], "x": 1}}])
        with self.assertRaises(PatchTestError):
            apply_patch({"a": {"x": 1}}, [{"op": "test", "path": "/a", "value": {"x": 1, "y": 2}}])

    def test_large_integers_and_escaped_keys(self) -> None:
        big = 10**30
        doc = {"a/b": {"m~n": big}}
        result = apply_patch(doc, [{"op": "replace", "path": "/a~1b/m~0n", "value": big + 1}])
        self.assertEqual(result, {"a/b": {"m~n": big + 1}})

    def test_empty_string_key(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/", "value": 1}]), {"": 1})


class TestAtomicity(unittest.TestCase):
    def test_input_never_mutated_on_success(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        before = copy.deepcopy(doc)
        apply_patch(doc, [{"op": "add", "path": "/a/-", "value": {"c": 3}}, {"op": "remove", "path": "/a/0"}])
        self.assertEqual(doc, before)

    def test_failure_rolls_back_everything(self) -> None:
        doc = {"a": [1]}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/a/0"},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(PatchApplyError):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_failed_test_rolls_back(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(PatchTestError):
            apply_patch(doc, [{"op": "replace", "path": "/a", "value": 2}, {"op": "test", "path": "/a", "value": 1}])
        self.assertEqual(doc, {"a": 1})

    def test_inserted_value_is_copied(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class TestErrors(unittest.TestCase):
    def assertApplyError(self, doc, patch, exc=PatchApplyError) -> None:
        with self.assertRaises(exc):
            apply_patch(doc, patch)

    def test_error_hierarchy(self) -> None:
        self.assertTrue(issubclass(InvalidPatchError, JsonPatchError))
        self.assertTrue(issubclass(PatchApplyError, JsonPatchError))
        self.assertTrue(issubclass(PatchTestError, PatchApplyError))
        self.assertTrue(issubclass(JsonPatchError, ValueError))

    def test_remove_missing_member(self) -> None:
        self.assertApplyError({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_replace_missing_member(self) -> None:
        self.assertApplyError({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_array_index_out_of_range(self) -> None:
        self.assertApplyError([1], [{"op": "add", "path": "/2", "value": 1}])
        self.assertApplyError([1], [{"op": "remove", "path": "/1"}])
        self.assertApplyError([1], [{"op": "replace", "path": "/1", "value": 1}])
        self.assertApplyError([], [{"op": "test", "path": "/0", "value": 1}])

    def test_dash_only_valid_for_add(self) -> None:
        self.assertApplyError([1], [{"op": "remove", "path": "/-"}])
        self.assertApplyError([1], [{"op": "replace", "path": "/-", "value": 1}])
        self.assertApplyError([1], [{"op": "test", "path": "/-", "value": 1}])

    def test_bad_array_index_tokens(self) -> None:
        for token in ("01", "-1", "+1", "1.0", "a", " 1", "1\n", "9" * 30):
            with self.subTest(token=token):
                self.assertApplyError([1, 2], [{"op": "replace", "path": "/" + token, "value": 1}])

    def test_descend_into_scalar(self) -> None:
        self.assertApplyError({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.assertApplyError({"a": "xy"}, [{"op": "test", "path": "/a/0", "value": "x"}])

    def test_descend_missing_parent(self) -> None:
        self.assertApplyError({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_scalar_root_cannot_take_member(self) -> None:
        self.assertApplyError(5, [{"op": "add", "path": "/a", "value": 1}])

    def test_test_mismatch_raises_test_error(self) -> None:
        self.assertApplyError({"a": 1}, [{"op": "test", "path": "/a", "value": 2}], PatchTestError)

    def test_test_missing_path_is_apply_error_not_test_error(self) -> None:
        with self.assertRaises(PatchApplyError) as ctx:
            apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])
        self.assertNotIsInstance(ctx.exception, PatchTestError)

    def test_error_message_names_operation_index(self) -> None:
        with self.assertRaises(PatchApplyError) as ctx:
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1}, {"op": "remove", "path": "/zz"}])
        self.assertIn("operation 1", str(ctx.exception))

    def test_document_must_be_json(self) -> None:
        for bad in ({1, 2}, (1, 2), {1: "x"}, float("nan"), float("inf"), object(), {"a": b"x"}):
            with self.subTest(doc=repr(bad)[:40]), self.assertRaises(InvalidPatchError):
                apply_patch(bad, [])

    def test_patch_must_be_list_or_tuple(self) -> None:
        for bad in (None, "", {}, {"op": "add"}, 0, False, ({"op": "add", "path": "", "value": 1}).items()):
            with self.subTest(patch=repr(bad)[:40]), self.assertRaises(InvalidPatchError):
                apply_patch({}, bad)

    def test_operation_item_must_be_mapping(self) -> None:
        for bad in ("add", None, [], ["add", "/a", 1], 3):
            with self.subTest(item=repr(bad)), self.assertRaises(InvalidPatchError):
                apply_patch({}, [bad])

    def test_missing_required_members(self) -> None:
        for bad in ({"path": "/a", "value": 1}, {"op": "add", "value": 1}, {}):
            with self.subTest(record=bad), self.assertRaises(InvalidPatchError):
                apply_patch({}, [bad])

    def test_unknown_members_rejected(self) -> None:
        for bad in (
            {"op": "remove", "path": "/a", "from": "/b"},
            {"op": "remove", "path": "/a", "extra": 1},
            {"op": "remove", "path": "/a", 1: 2},
        ):
            with self.subTest(record=bad), self.assertRaises(InvalidPatchError):
                apply_patch({"a": 1}, [bad])

    def test_unsupported_ops_rejected(self) -> None:
        for op in ("move", "copy", "ADD", "", "replace ", None, 1):
            with self.subTest(op=op), self.assertRaises(InvalidPatchError):
                apply_patch({}, [{"op": op, "path": "", "value": 1}])

    def test_remove_with_value_rejected(self) -> None:
        with self.assertRaises(InvalidPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/a", "value": 1}])

    def test_add_replace_test_require_value(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op), self.assertRaises(InvalidPatchError):
                apply_patch({}, [{"op": op, "path": "/a"}])

    def test_remove_root_rejected(self) -> None:
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, [{"op": "remove", "path": ""}])

    def test_path_must_be_pointer(self) -> None:
        for bad in ("a", "a/b", " /a", None, 0, b"/a"):
            with self.subTest(path=bad), self.assertRaises(InvalidPatchError):
                apply_patch({}, [{"op": "add", "path": bad, "value": 1}])

    def test_invalid_escape_rejected(self) -> None:
        for bad in ("/a~", "/a~2", "/~x"):
            with self.subTest(path=bad), self.assertRaises(InvalidPatchError):
                parse_pointer(bad)

    def test_value_must_be_json(self) -> None:
        for bad in ((1, 2), {1, 2}, float("nan"), float("-inf"), 1e400, object(), b"x", {"a": {3: 4}}):
            with self.subTest(value=repr(bad)[:40]), self.assertRaises(InvalidPatchError):
                apply_patch({}, [{"op": "add", "path": "/a", "value": bad}])

    def test_subclass_values_rejected(self) -> None:
        class Text(str):
            pass

        with self.assertRaises(InvalidPatchError):
            apply_patch({}, [{"op": "add", "path": "/a", "value": Text("x")}])

    def test_cyclic_value_rejected(self) -> None:
        cyclic: list = []
        cyclic.append(cyclic)
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, [{"op": "add", "path": "/a", "value": cyclic}])

    def test_depth_limit(self) -> None:
        ok: object = 0
        for _ in range(MAX_DEPTH):
            ok = [ok]
        validate_json_value(ok)
        too_deep: object = 0
        for _ in range(MAX_DEPTH + 1):
            too_deep = [too_deep]
        with self.assertRaises(InvalidPatchError):
            validate_json_value(too_deep)

    def test_shared_substructure_is_not_exponential(self) -> None:
        node: object = 1
        for _ in range(120):
            node = [node, node]
        with self.assertRaises(InvalidPatchError):
            validate_json_value(node)  # 2**120 leaves; depth limit hits first

        shared: object = {"k": 1}
        for _ in range(120):
            shared = {"a": shared, "b": shared}
        with self.assertRaises(InvalidPatchError):
            validate_json_value(shared)  # depth-limited; must finish quickly

    def test_test_value_checked_at_parse(self) -> None:
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, [{"op": "test", "path": "", "value": math.nan}])


class TestPatchOperation(unittest.TestCase):
    def test_is_frozen_dataclass(self) -> None:
        op = PatchOperation(op="remove", path="/a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            op.path = "/b"  # type: ignore[misc]

    def test_defaults_to_missing_value(self) -> None:
        self.assertIs(PatchOperation(op="remove", path="/a").value, MISSING)

    def test_value_is_private_copy(self) -> None:
        value = [1]
        op = PatchOperation(op="add", path="/a", value=value)
        value.append(2)
        self.assertEqual(op.value, [1])

    def test_constructor_validates(self) -> None:
        with self.assertRaises(InvalidPatchError):
            PatchOperation(op="add", path="/a")
        with self.assertRaises(InvalidPatchError):
            PatchOperation(op="bogus", path="")
        with self.assertRaises(InvalidPatchError):
            PatchOperation(op="remove", path="/a", value=None)
        with self.assertRaises(InvalidPatchError):
            PatchOperation(op="remove", path="")

    def test_missing_is_singleton_and_copy_safe(self) -> None:
        self.assertIs(copy.deepcopy(MISSING), MISSING)
        self.assertIs(copy.copy(MISSING), MISSING)
        self.assertEqual(repr(MISSING), "MISSING")

    def test_parse_patch_returns_tuple_of_operations(self) -> None:
        ops = parse_patch([{"op": "remove", "path": "/a"}, {"op": "test", "path": "", "value": None}])
        self.assertEqual(ops, (PatchOperation("remove", "/a"), PatchOperation("test", "", None)))

    def test_parse_patch_error_names_index(self) -> None:
        with self.assertRaises(InvalidPatchError) as ctx:
            parse_patch([{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b", "value": 1}])
        self.assertIn("operation 1", str(ctx.exception))

    def test_parse_pointer_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), ())
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("/a~1b/c~0d/"), ("a/b", "c~d", ""))


if __name__ == "__main__":
    unittest.main()
