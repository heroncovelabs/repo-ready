import copy
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30b_json_patch_223 import (
    JsonPatchError,
    PatchOperation,
    apply_patch,
    format_pointer,
    json_equal,
    parse_operation,
    parse_patch,
    parse_pointer,
    validate_json_value,
)


class TestPointer(unittest.TestCase):
    def test_root_and_simple_paths(self) -> None:
        self.assertEqual(parse_pointer(""), ())
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("/a/0/b"), ("a", "0", "b"))

    def test_escapes_round_trip(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/c~0d/~01"), ("a/b", "c~d", "~1"))
        self.assertEqual(format_pointer(("a/b", "c~d", "~1")), "/a~1b/c~0d/~01")
        self.assertEqual(format_pointer(()), "")

    def test_rejects_malformed_pointers(self) -> None:
        for bad in ("a", "a/b", "/a~", "/a~2", "/~x", " /a"):
            with self.subTest(pointer=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)

    def test_rejects_non_string(self) -> None:
        for bad in (None, 1, ["a"], b"/a"):
            with self.subTest(pointer=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)  # type: ignore[arg-type]


class TestValidateJsonValue(unittest.TestCase):
    def test_accepts_json_values(self) -> None:
        validate_json_value({"a": [1, 2.5, True, None, "x", {"b": []}]})

    def test_rejects_non_json(self) -> None:
        for bad in (float("nan"), float("inf"), -float("inf"), (1, 2), {1: "a"}, {"a": {1, 2}}, b"x", object()):
            with self.subTest(value=bad), self.assertRaises(JsonPatchError):
                validate_json_value(bad)


class TestParseOperation(unittest.TestCase):
    def test_parses_each_op(self) -> None:
        self.assertEqual(parse_operation({"op": "add", "path": "/a", "value": 1}), PatchOperation("add", ("a",), 1))
        self.assertEqual(parse_operation({"op": "remove", "path": "/a"}), PatchOperation("remove", ("a",)))
        self.assertEqual(parse_operation({"op": "replace", "path": "", "value": []}), PatchOperation("replace", (), []))
        self.assertEqual(parse_operation({"op": "test", "path": "/a", "value": None}), PatchOperation("test", ("a",), None))

    def test_value_is_copied(self) -> None:
        value = {"x": [1]}
        operation = parse_operation({"op": "add", "path": "/a", "value": value})
        value["x"].append(2)
        self.assertEqual(operation.value, {"x": [1]})

    def test_pointer_property(self) -> None:
        self.assertEqual(parse_operation({"op": "remove", "path": "/a~1b/0"}).pointer, "/a~1b/0")

    def test_operation_is_frozen(self) -> None:
        operation = PatchOperation("remove", ("a",))
        with self.assertRaises(FrozenInstanceError):
            operation.op = "add"  # type: ignore[misc]

    def test_rejects_malformed_operations(self) -> None:
        cases = [
            None,
            "add",
            ["op", "add"],
            {},
            {"path": "/a"},
            {"op": "move", "path": "/a", "from": "/b"},
            {"op": "copy", "path": "/a", "from": "/b"},
            {"op": "ADD", "path": "/a", "value": 1},
            {"op": 1, "path": "/a", "value": 1},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "add", "path": "a", "value": 1},
            {"op": "add", "path": None, "value": 1},
            {"op": "add", "path": "/a", "value": float("nan")},
            {"op": "add", "path": "/a", "value": 1, "extra": True},
            {"op": "remove", "path": "/a", "value": 1},
            {"op": "remove", "path": ""},
        ]
        for raw in cases:
            with self.subTest(raw=raw), self.assertRaises(JsonPatchError):
                parse_operation(raw)

    def test_direct_construction_is_validated(self) -> None:
        cases = [
            ("move", ("a",), None),
            ("add", "/a", 1),
            ("add", ("a", 0), 1),
            ("remove", (), None),
            ("remove", ("a",), 1),
            ("add", ("a",), {1, 2}),
        ]
        for op, path, value in cases:
            with self.subTest(op=op, path=path), self.assertRaises(JsonPatchError):
                PatchOperation(op, path, value)  # type: ignore[arg-type]

    def test_error_mentions_operation_index(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "operation 1"):
            parse_patch([{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}])


class TestParsePatch(unittest.TestCase):
    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), [])

    def test_preserves_order(self) -> None:
        ops = parse_patch([{"op": "remove", "path": "/b"}, {"op": "remove", "path": "/a"}])
        self.assertEqual([op.path for op in ops], [("b",), ("a",)])

    def test_rejects_non_list(self) -> None:
        for bad in (None, {}, {"op": "add"}, "[]", b"[]", 3):
            with self.subTest(patch=bad), self.assertRaises(JsonPatchError):
                parse_patch(bad)


class TestJsonEqual(unittest.TestCase):
    def test_numeric_and_structural_equality(self) -> None:
        self.assertTrue(json_equal(1, 1.0))
        self.assertTrue(json_equal({"a": [1, {"b": None}]}, {"a": [1.0, {"b": None}]}))
        self.assertTrue(json_equal(True, True))

    def test_distinguishes_types(self) -> None:
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(0, False))
        self.assertFalse(json_equal([True], [1]))
        self.assertFalse(json_equal("1", 1))
        self.assertFalse(json_equal([], {}))
        self.assertFalse(json_equal(None, 0))
        self.assertFalse(json_equal([1, 2], [1]))
        self.assertFalse(json_equal({"a": 1}, {"b": 1}))


class TestApplyPatch(unittest.TestCase):
    def test_empty_patch_returns_equal_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])

    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_overwrites_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_to_array_boundaries(self) -> None:
        doc = [1, 2]
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/0", "value": 0}]), [0, 1, 2])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/2", "value": 3}]), [1, 2, 3])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/-", "value": 3}]), [1, 2, 3])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": "x"}]), ["x"])

    def test_add_with_empty_and_escaped_keys(self) -> None:
        result = apply_patch({}, [
            {"op": "add", "path": "/", "value": "empty"},
            {"op": "add", "path": "/a~1b", "value": "slash"},
            {"op": "add", "path": "/c~0d", "value": "tilde"},
        ])
        self.assertEqual(result, {"": "empty", "a/b": "slash", "c~d": "tilde"})

    def test_add_and_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])
        self.assertEqual(apply_patch([1], [{"op": "replace", "path": "", "value": None}]), None)

    def test_remove(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/0"}]), [2, 3])
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/2"}]), [1, 2])

    def test_replace(self) -> None:
        self.assertEqual(apply_patch({"a": {"b": 1}}, [{"op": "replace", "path": "/a/b", "value": 2}]), {"a": {"b": 2}})
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 9}]), [1, 9])
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 9}]), [9, 2])

    def test_test_passes(self) -> None:
        doc = {"a": [1, {"b": True}], "n": None}
        patch = [
            {"op": "test", "path": "/a/1/b", "value": True},
            {"op": "test", "path": "/n", "value": None},
            {"op": "test", "path": "", "value": doc},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_failures(self) -> None:
        cases = [
            ({"a": 1}, "/a", 2),
            ({"a": 1}, "/a", True),
            ({"a": "1"}, "/a", 1),
            ({"a": 1}, "/b", 1),
            ({"a": 1}, "", {}),
        ]
        for doc, path, value in cases:
            with self.subTest(path=path, value=value), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_operations_apply_in_order(self) -> None:
        patch = [
            {"op": "add", "path": "/items", "value": []},
            {"op": "add", "path": "/items/-", "value": "a"},
            {"op": "add", "path": "/items/-", "value": "b"},
            {"op": "add", "path": "/items/0", "value": "z"},
            {"op": "remove", "path": "/items/1"},
            {"op": "test", "path": "/items", "value": ["z", "b"]},
        ]
        self.assertEqual(apply_patch({}, patch), {"items": ["z", "b"]})

    def test_accepts_parsed_operations(self) -> None:
        ops = parse_patch([{"op": "add", "path": "/a", "value": 1}])
        self.assertEqual(apply_patch({}, ops), {"a": 1})
        self.assertEqual(apply_patch({}, (PatchOperation("add", ("a",), 1),)), {"a": 1})

    def test_result_does_not_alias_patch_values(self) -> None:
        value = {"x": [1]}
        ops = parse_patch([{"op": "add", "path": "/a", "value": value}, {"op": "add", "path": "/b", "value": value}])
        result = apply_patch({}, ops)
        result["a"]["x"].append(2)
        self.assertEqual(result["b"], {"x": [1]})
        self.assertEqual(ops[0].value, {"x": [1]})

    def test_deterministic(self) -> None:
        doc = {"b": 1, "a": [3, 2]}
        patch = [{"op": "add", "path": "/c", "value": 0}, {"op": "remove", "path": "/a/0"}]
        first = apply_patch(doc, patch)
        self.assertEqual(first, apply_patch(doc, patch))
        self.assertEqual(list(first), ["b", "a", "c"])

    def test_application_errors(self) -> None:
        cases = [
            ({"a": 1}, {"op": "remove", "path": "/b"}),
            ({"a": 1}, {"op": "replace", "path": "/b", "value": 1}),
            ({"a": 1}, {"op": "add", "path": "/x/y", "value": 1}),
            ({"a": 1}, {"op": "add", "path": "/a/b", "value": 1}),
            ({"a": "s"}, {"op": "remove", "path": "/a/0"}),
            ([1, 2], {"op": "add", "path": "/3", "value": 1}),
            ([1, 2], {"op": "remove", "path": "/2"}),
            ([1, 2], {"op": "replace", "path": "/2", "value": 1}),
            ([1, 2], {"op": "test", "path": "/2", "value": 1}),
            ([1, 2], {"op": "remove", "path": "/-"}),
            ([1, 2], {"op": "replace", "path": "/-", "value": 1}),
            ([1, 2], {"op": "test", "path": "/-", "value": 1}),
            ([1, 2], {"op": "add", "path": "/01", "value": 1}),
            ([1, 2], {"op": "add", "path": "/-1", "value": 1}),
            ([1, 2], {"op": "add", "path": "/+1", "value": 1}),
            ([1, 2], {"op": "add", "path": "/1.0", "value": 1}),
            ([1, 2], {"op": "add", "path": "/1 ", "value": 1}),
            ([1, 2], {"op": "add", "path": "/1\n", "value": 1}),
            ([1, 2], {"op": "add", "path": "/", "value": 1}),
            ([1, 2], {"op": "add", "path": "/a", "value": 1}),
            ([], {"op": "remove", "path": "/0"}),
            (None, {"op": "add", "path": "/a", "value": 1}),
            (3, {"op": "remove", "path": "/a"}),
        ]
        for doc, operation in cases:
            with self.subTest(doc=doc, operation=operation), self.assertRaises(JsonPatchError):
                apply_patch(doc, [operation])

    def test_error_reports_failing_operation(self) -> None:
        patch = [{"op": "add", "path": "/a", "value": 1}, {"op": "remove", "path": "/zz"}]
        with self.assertRaisesRegex(JsonPatchError, r"operation 1 \(remove '/zz'\)"):
            apply_patch({}, patch)

    def test_rejects_invalid_document(self) -> None:
        for bad in ({"a": float("nan")}, {1: "a"}, (1, 2), {"a": object()}):
            with self.subTest(doc=bad), self.assertRaises(JsonPatchError):
                apply_patch(bad, [])

    def test_rejects_invalid_patch(self) -> None:
        for bad in (None, "", b"", {}, {"op": "add", "path": "/a", "value": 1}, [None], [{"op": "add"}]):
            with self.subTest(patch=bad), self.assertRaises(JsonPatchError):
                apply_patch({}, bad)


class TestAtomicRollback(unittest.TestCase):
    def test_failure_leaves_document_untouched(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "replace", "path": "/b/c", "value": 2},
            {"op": "remove", "path": "/a/0"},
            {"op": "test", "path": "/b/c", "value": 1},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_success_does_not_mutate_input(self) -> None:
        doc = {"a": [1, 2]}
        result = apply_patch(doc, [{"op": "remove", "path": "/a/0"}])
        self.assertEqual(doc, {"a": [1, 2]})
        self.assertEqual(result, {"a": [2]})

    def test_invalid_later_operation_rejected_before_applying(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "remove", "path": "/a"}, {"op": "move", "path": "/b"}])
        self.assertEqual(doc, {"a": 1})


if __name__ == "__main__":
    unittest.main()
