import copy
import unittest

from repo_ready.d28f_json_patch_033 import (
    SUPPORTED_OPS,
    JsonPatchError,
    PatchOperation,
    PatchTestFailed,
    apply_patch,
    json_equal,
    parse_operation,
    parse_patch,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_root_and_simple_paths(self) -> None:
        self.assertEqual(parse_pointer(""), ())
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("/a/0/b"), ("a", "0", "b"))

    def test_escapes(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/c~0d"), ("a/b", "c~d"))
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_invalid_pointers(self) -> None:
        for bad in ("a", "a/b", "/~", "/~2", "/a~"):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)
        with self.assertRaises(JsonPatchError):
            parse_pointer(None)  # type: ignore[arg-type]


class TestParsePatch(unittest.TestCase):
    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_valid_operations(self) -> None:
        ops = parse_patch(
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/b"},
                {"op": "replace", "path": "/c", "value": None},
                {"op": "test", "path": "/d", "value": [1]},
            ]
        )
        self.assertEqual([op.op for op in ops], list(SUPPORTED_OPS))
        self.assertEqual(ops[0], PatchOperation(op="add", path="/a", value=1))
        self.assertEqual(ops[1], PatchOperation(op="remove", path="/b"))
        self.assertIsNone(ops[2].value)

    def test_value_is_copied(self) -> None:
        value = {"x": [1]}
        op = parse_operation({"op": "add", "path": "/a", "value": value})
        value["x"].append(2)
        self.assertEqual(op.value, {"x": [1]})

    def test_patch_must_be_a_list(self) -> None:
        for bad in ({"op": "add"}, "[]", b"[]", 5, None):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_patch(bad)  # type: ignore[arg-type]

    def test_malformed_operations(self) -> None:
        cases = [
            "not an object",
            {"path": "/a"},
            {"op": "move", "path": "/a", "from": "/b"},
            {"op": 1, "path": "/a"},
            {"op": "add", "value": 1},
            {"op": "add", "path": 3, "value": 1},
            {"op": "add", "path": "a", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "remove", "path": "/a", "value": 1},
            {"op": "add", "path": "/a", "value": 1, "extra": True},
            {"op": "add", "path": "/a", "value": float("nan")},
            {"op": "add", "path": "/a", "value": float("inf")},
            {"op": "add", "path": "/a", "value": {1: "x"}},
            {"op": "add", "path": "/a", "value": (1, 2)},
            {"op": "add", "path": "/a", "value": {"s": {1, 2}}},
        ]
        for raw in cases:
            with self.subTest(raw=raw), self.assertRaises(JsonPatchError):
                parse_operation(raw)  # type: ignore[arg-type]

    def test_error_reports_position(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "operation 1"):
            parse_patch([{"op": "remove", "path": "/a"}, {"op": "nope", "path": "/a"}])

    def test_unknown_members_sorted_in_message(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "alpha, zeta"):
            parse_operation({"op": "remove", "path": "/a", "zeta": 1, "alpha": 2})


class TestApplyAdd(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
            {"a": 1, "b": 2},
        )

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]),
            {"a": 9},
        )

    def test_add_preserves_key_order(self) -> None:
        result = apply_patch(
            {"z": 1, "a": 2},
            [
                {"op": "add", "path": "/m", "value": 3},
                {"op": "add", "path": "/b", "value": 4},
            ],
        )
        self.assertEqual(list(result), ["z", "a", "m", "b"])

    def test_add_array_positions(self) -> None:
        doc = {"xs": [1, 2]}
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/xs/0", "value": 0}]),
            {"xs": [0, 1, 2]},
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/xs/2", "value": 3}]),
            {"xs": [1, 2, 3]},
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/xs/-", "value": 3}]),
            {"xs": [1, 2, 3]},
        )

    def test_add_to_empty_containers(self) -> None:
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": "a"}]), ["a"])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/-", "value": "a"}]), ["a"])
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/", "value": 1}]), {"": 1})

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_escaped_key(self) -> None:
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}]),
            {"a/b~c": 1},
        )

    def test_add_errors(self) -> None:
        cases = [
            ({"xs": [1]}, "/xs/2"),
            ({"xs": [1]}, "/xs/01"),
            ({"xs": [1]}, "/xs/-1"),
            ({"xs": [1]}, "/xs/a"),
            ({"xs": [1]}, "/xs/١"),
            ({"a": 1}, "/a/b"),
            ({"a": 1}, "/missing/b"),
        ]
        for doc, path in cases:
            with self.subTest(path=path), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "add", "path": path, "value": 0}])


class TestApplyRemove(unittest.TestCase):
    def test_remove_member_and_element(self) -> None:
        self.assertEqual(
            apply_patch(
                {"a": 1, "xs": [1, 2, 3]},
                [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/xs/1"}],
            ),
            {"xs": [1, 3]},
        )

    def test_remove_last_element(self) -> None:
        self.assertEqual(apply_patch([7], [{"op": "remove", "path": "/0"}]), [])

    def test_remove_errors(self) -> None:
        cases = [
            ({"a": 1}, "/b"),
            ([1], "/1"),
            ([], "/0"),
            ([1], "/-"),
            ({"a": "s"}, "/a/0"),
            ({"a": 1}, ""),
        ]
        for doc, path in cases:
            with self.subTest(path=path), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "remove", "path": path}])


class TestApplyReplace(unittest.TestCase):
    def test_replace_member_element_and_root(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": {"b": 2}}]),
            {"a": {"b": 2}},
        )
        self.assertEqual(
            apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 5}]),
            [1, 5],
        )
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)

    def test_replace_errors(self) -> None:
        cases = [({"a": 1}, "/b"), ([1], "/1"), ([1], "/-"), ({"a": None}, "/a/b")]
        for doc, path in cases:
            with self.subTest(path=path), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "replace", "path": path, "value": 0}])


class TestApplyTest(unittest.TestCase):
    def test_passing_tests_leave_document_unchanged(self) -> None:
        doc = {"a": [1, {"b": None}], "n": 1.0}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": None}]},
            {"op": "test", "path": "/a/1/b", "value": None},
            {"op": "test", "path": "/n", "value": 1},
            {"op": "test", "path": "", "value": copy.deepcopy(doc)},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_failing_test_raises(self) -> None:
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_bool_is_not_number(self) -> None:
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])

    def test_missing_path_is_error_not_test_failure(self) -> None:
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])
        self.assertNotIsInstance(ctx.exception, PatchTestFailed)


class TestAtomicity(unittest.TestCase):
    def test_input_document_is_never_mutated(self) -> None:
        doc = {"a": {"b": [1, 2]}}
        snapshot = copy.deepcopy(doc)
        result = apply_patch(doc, [{"op": "add", "path": "/a/b/-", "value": 3}])
        self.assertEqual(doc, snapshot)
        self.assertEqual(result, {"a": {"b": [1, 2, 3]}})
        result["a"]["b"].append(4)
        self.assertEqual(doc, snapshot)

    def test_failure_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "xs": [1]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/xs/0"},
            {"op": "test", "path": "/a", "value": 999},
        ]
        with self.assertRaisesRegex(PatchTestFailed, "operation 2"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_malformed_later_operation_aborts_before_applying(self) -> None:
        doc = {"a": 1}
        with self.assertRaisesRegex(JsonPatchError, "operation 1"):
            apply_patch(doc, [{"op": "remove", "path": "/a"}, {"op": "copy", "path": "/a"}])
        self.assertEqual(doc, {"a": 1})

    def test_added_value_is_independent_per_use(self) -> None:
        op = PatchOperation(op="add", path="/-", value={"k": 1})
        result = apply_patch([], [op, op])
        result[0]["k"] = 2
        self.assertEqual(result[1], {"k": 1})
        self.assertEqual(op.value, {"k": 1})


class TestApplyPatchInputs(unittest.TestCase):
    def test_empty_patch_returns_equal_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)

    def test_scalar_documents(self) -> None:
        self.assertIsNone(apply_patch(None, []))
        self.assertEqual(apply_patch("s", [{"op": "replace", "path": "", "value": "t"}]), "t")

    def test_accepts_patch_operation_objects(self) -> None:
        ops = parse_patch([{"op": "add", "path": "/a", "value": 1}])
        self.assertEqual(apply_patch({}, ops), {"a": 1})

    def test_rejects_non_json_documents(self) -> None:
        for bad in ({1: "a"}, {"a": (1,)}, {"a": float("nan")}, object()):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                apply_patch(bad, [])

    def test_rejects_non_list_patch(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "remove", "path": "/a"})  # type: ignore[arg-type]

    def test_rejects_invalid_operation_object(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [PatchOperation(op="move", path="/a")])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [PatchOperation(op="add", path="a", value=1)])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [PatchOperation(op="add", path="/a", value={1, 2})])

    def test_large_index_boundary(self) -> None:
        doc = list(range(100))
        self.assertEqual(apply_patch(doc, [{"op": "remove", "path": "/99"}]), list(range(99)))
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "remove", "path": "/100"}])

    def test_deterministic_results(self) -> None:
        doc = {"b": [3, 1], "a": {"c": True}}
        patch = [
            {"op": "add", "path": "/b/1", "value": 2},
            {"op": "replace", "path": "/a/c", "value": False},
            {"op": "add", "path": "/d", "value": "x"},
        ]
        first = apply_patch(doc, patch)
        second = apply_patch(doc, patch)
        self.assertEqual(first, second)
        self.assertEqual(list(first), list(second))
        self.assertEqual(first, {"b": [3, 2, 1], "a": {"c": False}, "d": "x"})


class TestJsonEqual(unittest.TestCase):
    def test_equalities(self) -> None:
        self.assertTrue(json_equal(1, 1.0))
        self.assertTrue(json_equal({"a": [1, None]}, {"a": [1, None]}))
        self.assertTrue(json_equal({"a": 1, "b": 2}, {"b": 2, "a": 1}))

    def test_inequalities(self) -> None:
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(0, False))
        self.assertFalse(json_equal([1], [1, 2]))
        self.assertFalse(json_equal({"a": 1}, {"b": 1}))
        self.assertFalse(json_equal("1", 1))
        self.assertFalse(json_equal(None, False))
        self.assertFalse(json_equal({"a": [True]}, {"a": [1]}))


if __name__ == "__main__":
    unittest.main()
