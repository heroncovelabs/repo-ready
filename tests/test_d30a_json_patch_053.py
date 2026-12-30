import copy
import dataclasses
import unittest

from repo_ready.d30a_json_patch_053 import (
    MAX_DEPTH,
    OPERATIONS,
    Operation,
    PatchApplyError,
    PatchError,
    PatchValidationError,
    apply_patch,
    parse_patch,
)


def _op(op, path, value=None, *, with_value=True):
    record = {"op": op, "path": path}
    if with_value:
        record["value"] = value
    return record


class TestOperation(unittest.TestCase):
    def test_is_frozen_dataclass(self) -> None:
        operation = Operation(op="remove", path="/a")
        self.assertTrue(dataclasses.is_dataclass(operation))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            operation.path = "/b"  # type: ignore[misc]

    def test_operations_constant(self) -> None:
        self.assertEqual(OPERATIONS, frozenset({"add", "remove", "replace", "test"}))

    def test_rejects_unsupported_op(self) -> None:
        for op in ("move", "copy", "ADD", "", None, 1):
            with self.subTest(op=op):
                with self.assertRaises(PatchValidationError):
                    Operation(op=op, path="/a", value=1)

    def test_rejects_non_str_path(self) -> None:
        for path in (None, 1, ["/a"], b"/a"):
            with self.subTest(path=path):
                with self.assertRaises(PatchValidationError):
                    Operation(op="remove", path=path)

    def test_rejects_pointer_without_leading_slash(self) -> None:
        with self.assertRaises(PatchValidationError):
            Operation(op="remove", path="a/b")

    def test_rejects_bad_tilde_escape(self) -> None:
        for path in ("/a~", "/a~2", "/~"):
            with self.subTest(path=path):
                with self.assertRaises(PatchValidationError):
                    Operation(op="remove", path=path)

    def test_value_required_for_add_replace_test(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op):
                with self.assertRaises(PatchValidationError):
                    Operation(op=op, path="/a")

    def test_remove_rejects_value(self) -> None:
        with self.assertRaises(PatchValidationError):
            Operation(op="remove", path="/a", value=1)

    def test_rejects_non_json_value(self) -> None:
        for value in (float("nan"), float("inf"), (1, 2), {1, 2}, object(), {1: "x"}):
            with self.subTest(value=value):
                with self.assertRaises(PatchValidationError):
                    Operation(op="add", path="/a", value=value)

    def test_rejects_cyclic_value(self) -> None:
        cyclic: list = []
        cyclic.append(cyclic)
        with self.assertRaises(PatchValidationError):
            Operation(op="add", path="/a", value=cyclic)

    def test_rejects_too_deep_value(self) -> None:
        value: object = 0
        for _ in range(MAX_DEPTH + 1):
            value = [value]
        with self.assertRaises(PatchValidationError):
            Operation(op="add", path="/a", value=value)

    def test_accepts_depth_at_limit(self) -> None:
        value: object = 0
        for _ in range(MAX_DEPTH - 1):
            value = [value]
        Operation(op="add", path="/a", value=value)

    def test_accepts_shared_subtree(self) -> None:
        shared = [1]
        Operation(op="add", path="/a", value=[shared, shared])


class TestParsePatch(unittest.TestCase):
    def test_parses_all_ops_in_order(self) -> None:
        ops = parse_patch(
            [
                _op("add", "/a", 1),
                _op("remove", "/b", with_value=False),
                _op("replace", "/a", "x"),
                _op("test", "/a", "x"),
            ]
        )
        self.assertEqual([o.op for o in ops], ["add", "remove", "replace", "test"])
        self.assertIsInstance(ops, tuple)

    def test_empty_patch_is_valid(self) -> None:
        self.assertEqual(parse_patch([]), ())
        self.assertEqual(parse_patch(()), ())

    def test_rejects_non_sequence_patch(self) -> None:
        for patch in (None, {}, "abc", 1, _op("add", "/a", 1)):
            with self.subTest(patch=patch):
                with self.assertRaises(PatchValidationError):
                    parse_patch(patch)

    def test_rejects_non_dict_record(self) -> None:
        for record in (None, [], "add", ("add", "/a")):
            with self.subTest(record=record):
                with self.assertRaises(PatchValidationError):
                    parse_patch([record])

    def test_rejects_non_str_key(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": "remove", "path": "/a", 1: 2}])

    def test_rejects_unknown_members(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": "remove", "path": "/a", "from": "/b"}])

    def test_rejects_missing_op_or_path(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([{"path": "/a", "value": 1}])
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": "add", "value": 1}])

    def test_rejects_wrong_op_or_path_types(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": ["add"], "path": "/a", "value": 1}])
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": "add", "path": None, "value": 1}])

    def test_rejects_remove_with_value(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([_op("remove", "/a", 1)])

    def test_rejects_add_without_value(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([_op("add", "/a", with_value=False)])

    def test_error_names_record_position(self) -> None:
        with self.assertRaises(PatchValidationError) as ctx:
            parse_patch([_op("add", "/a", 1), _op("bogus", "/a", 1)])
        self.assertIn("record 1", str(ctx.exception))

    def test_non_json_value_rejected_at_parse(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([_op("add", "/a", float("inf"))])

    def test_error_hierarchy(self) -> None:
        self.assertTrue(issubclass(PatchValidationError, PatchError))
        self.assertTrue(issubclass(PatchValidationError, ValueError))
        self.assertTrue(issubclass(PatchApplyError, PatchError))


class TestApplyHappyPaths(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [_op("add", "/b", 2)]), {"a": 1, "b": 2})

    def test_add_overwrites_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [_op("add", "/a", 9)]), {"a": 9})

    def test_add_array_element_inserts(self) -> None:
        self.assertEqual(apply_patch([1, 3], [_op("add", "/1", 2)]), [1, 2, 3])

    def test_add_array_at_end_index(self) -> None:
        self.assertEqual(apply_patch([1], [_op("add", "/1", 2)]), [1, 2])

    def test_add_array_dash_appends(self) -> None:
        self.assertEqual(apply_patch([1], [_op("add", "/-", 2)]), [1, 2])

    def test_add_to_empty_key(self) -> None:
        self.assertEqual(apply_patch({}, [_op("add", "/", 5)]), {"": 5})

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [_op("add", "", [1])]), [1])

    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [_op("remove", "/a", with_value=False)]), {"b": 2})

    def test_remove_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [_op("remove", "/1", with_value=False)]), [1, 3])

    def test_replace_member_and_element(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [_op("replace", "/a", 2)]), {"a": 2})
        self.assertEqual(apply_patch([1, 2], [_op("replace", "/0", 7)]), [7, 2])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [_op("replace", "", "x")]), "x")

    def test_test_passes_and_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": [1, 2]}, [_op("test", "/a", [1, 2])]), {"a": [1, 2]})

    def test_test_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [_op("test", "", {"a": 1})]), {"a": 1})

    def test_nested_pointer(self) -> None:
        doc = {"a": {"b": [{"c": 1}]}}
        self.assertEqual(apply_patch(doc, [_op("replace", "/a/b/0/c", 2)]), {"a": {"b": [{"c": 2}]}})

    def test_escaped_tokens(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        result = apply_patch(doc, [_op("replace", "/a~1b", 10), _op("replace", "/m~0n", 20)])
        self.assertEqual(result, {"a/b": 10, "m~n": 20})

    def test_operations_apply_in_order(self) -> None:
        result = apply_patch(
            {"a": 1},
            [_op("add", "/b", 2), _op("remove", "/a", with_value=False), _op("replace", "/b", 3)],
        )
        self.assertEqual(result, {"b": 3})

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])

    def test_scalar_document(self) -> None:
        self.assertEqual(apply_patch(None, [_op("test", "", None)]), None)
        self.assertEqual(apply_patch(1, [_op("replace", "", 2)]), 2)

    def test_numeric_equality_in_test(self) -> None:
        apply_patch({"a": 1}, [_op("test", "/a", 1.0)])
        apply_patch({"a": 1.0}, [_op("test", "/a", 1)])

    def test_big_integers_are_exact(self) -> None:
        big = 10 ** 400
        self.assertEqual(apply_patch({"a": big}, [_op("test", "/a", big)]), {"a": big})


class TestApplyInputIsolation(unittest.TestCase):
    def test_input_document_not_mutated(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        snapshot = copy.deepcopy(doc)
        apply_patch(doc, [_op("add", "/a/-", 3), _op("replace", "/a/1/b", 9)])
        self.assertEqual(doc, snapshot)

    def test_patch_value_not_aliased(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [_op("add", "/a", value)])
        result["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})

    def test_document_not_aliased_on_root_add(self) -> None:
        value = [1]
        result = apply_patch({}, [_op("add", "", value)])
        result.append(2)
        self.assertEqual(value, [1])


class TestApplyAtomicRollback(unittest.TestCase):
    def _assert_failure(self, doc, patch, index, op) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(PatchApplyError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)
        self.assertEqual(ctx.exception.index, index)
        self.assertEqual(ctx.exception.op, op)

    def test_failure_after_success_rolls_back_everything(self) -> None:
        self._assert_failure(
            {"a": 1},
            [_op("add", "/b", 2), _op("remove", "/missing", with_value=False)],
            1,
            "remove",
        )

    def test_failed_test_rolls_back(self) -> None:
        self._assert_failure(
            {"a": 1},
            [_op("replace", "/a", 2), _op("test", "/a", 1)],
            1,
            "test",
        )

    def test_failed_first_operation(self) -> None:
        self._assert_failure({"a": 1}, [_op("replace", "/b", 2)], 0, "replace")

    def test_error_carries_path(self) -> None:
        with self.assertRaises(PatchApplyError) as ctx:
            apply_patch({}, [_op("remove", "/x", with_value=False)])
        self.assertEqual(ctx.exception.path, "/x")
        self.assertIn("/x", str(ctx.exception))

    def test_validation_failure_applies_nothing(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(PatchValidationError):
            apply_patch(doc, [_op("add", "/b", 2), {"op": "bogus", "path": "/c"}])
        self.assertEqual(doc, {"a": 1})


class TestApplyFailures(unittest.TestCase):
    def assertApplyFails(self, doc, patch) -> None:
        with self.assertRaises(PatchApplyError):
            apply_patch(doc, patch)

    def test_remove_missing_member(self) -> None:
        self.assertApplyFails({"a": 1}, [_op("remove", "/b", with_value=False)])

    def test_replace_missing_member(self) -> None:
        self.assertApplyFails({"a": 1}, [_op("replace", "/b", 1)])

    def test_test_missing_member(self) -> None:
        self.assertApplyFails({"a": 1}, [_op("test", "/b", 1)])

    def test_test_mismatch(self) -> None:
        self.assertApplyFails({"a": 1}, [_op("test", "/a", 2)])

    def test_test_bool_is_not_number(self) -> None:
        self.assertApplyFails({"a": 1}, [_op("test", "/a", True)])
        self.assertApplyFails({"a": True}, [_op("test", "/a", 1)])

    def test_test_type_mismatch(self) -> None:
        self.assertApplyFails({"a": "1"}, [_op("test", "/a", 1)])
        self.assertApplyFails({"a": None}, [_op("test", "/a", 0)])
        self.assertApplyFails({"a": [1]}, [_op("test", "/a", {"0": 1})])

    def test_test_nested_mismatch(self) -> None:
        self.assertApplyFails({"a": {"b": [1, 2]}}, [_op("test", "/a", {"b": [1, 3]})])

    def test_test_dict_key_mismatch(self) -> None:
        self.assertApplyFails({"a": {"b": 1}}, [_op("test", "/a", {"c": 1})])

    def test_array_index_out_of_range(self) -> None:
        self.assertApplyFails([1], [_op("replace", "/1", 2)])
        self.assertApplyFails([1], [_op("remove", "/1", with_value=False)])
        self.assertApplyFails([1], [_op("add", "/2", 2)])

    def test_array_index_malformed(self) -> None:
        for token in ("01", "-1", "a", "1.0", "", " 1", "+1", "٣"):
            with self.subTest(token=token):
                self.assertApplyFails([1, 2], [_op("replace", "/" + token, 9)])

    def test_dash_is_not_existing_element(self) -> None:
        self.assertApplyFails([1], [_op("replace", "/-", 2)])
        self.assertApplyFails([1], [_op("remove", "/-", with_value=False)])
        self.assertApplyFails([1], [_op("test", "/-", 2)])

    def test_missing_intermediate_member(self) -> None:
        self.assertApplyFails({}, [_op("add", "/a/b", 1)])

    def test_descend_into_scalar(self) -> None:
        self.assertApplyFails({"a": 1}, [_op("add", "/a/b", 1)])
        self.assertApplyFails({"a": 1}, [_op("test", "/a/b", 1)])

    def test_modify_scalar_root_child(self) -> None:
        self.assertApplyFails(5, [_op("add", "/a", 1)])
        self.assertApplyFails("s", [_op("remove", "/0", with_value=False)])

    def test_remove_root(self) -> None:
        self.assertApplyFails({"a": 1}, [_op("remove", "", with_value=False)])

    def test_intermediate_array_index_invalid(self) -> None:
        self.assertApplyFails([[1]], [_op("add", "/5/0", 1)])
        self.assertApplyFails([[1]], [_op("add", "/-/0", 1)])


class TestDeterminism(unittest.TestCase):
    def test_same_input_same_output(self) -> None:
        doc = {"z": 1, "a": [1, 2]}
        patch = [_op("add", "/m", {"k": 1}), _op("replace", "/a/0", 5)]
        first = apply_patch(doc, patch)
        second = apply_patch(doc, patch)
        self.assertEqual(first, second)
        self.assertEqual(list(first.keys()), ["z", "a", "m"])


class TestDocumentValidation(unittest.TestCase):
    def test_rejects_non_json_document(self) -> None:
        for doc in ({1, 2}, (1, 2), object(), {1: "x"}, float("nan")):
            with self.subTest(doc=doc):
                with self.assertRaises(PatchValidationError):
                    apply_patch(doc, [])

    def test_rejects_cyclic_document(self) -> None:
        doc: dict = {}
        doc["self"] = doc
        with self.assertRaises(PatchValidationError):
            apply_patch(doc, [])

    def test_rejects_too_deep_document(self) -> None:
        doc: object = 0
        for _ in range(MAX_DEPTH + 1):
            doc = [doc]
        with self.assertRaises(PatchValidationError):
            apply_patch(doc, [])

    def test_rejects_invalid_patch_argument(self) -> None:
        with self.assertRaises(PatchValidationError):
            apply_patch({}, None)
        with self.assertRaises(PatchValidationError):
            apply_patch({}, {"op": "add"})


if __name__ == "__main__":
    unittest.main()
