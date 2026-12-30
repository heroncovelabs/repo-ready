import copy
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30a_json_patch_223 import (
    OPERATIONS,
    JsonPatchError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_root_is_empty_tuple(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_splits_and_decodes_tokens(self) -> None:
        self.assertEqual(parse_pointer("/a/b~1c/d~0e"), ("a", "b/c", "d~e"))

    def test_decodes_tilde_one_after_tilde_zero(self) -> None:
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_empty_tokens_are_member_names(self) -> None:
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("/a//"), ("a", "", ""))

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ["a", "a/b", " /a", "/~", "/a~", "/~2", "/a~b"]:
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_rejects_non_string(self) -> None:
        for pointer in [None, 1, ["a"], b"/a"]:
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)  # type: ignore[arg-type]


class TestParsePatch(unittest.TestCase):
    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_parses_records_in_order(self) -> None:
        operations = parse_patch(
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/b"},
                {"op": "replace", "path": "", "value": None},
                {"op": "test", "path": "/c~1d", "value": [1]},
            ]
        )
        self.assertEqual(
            operations,
            (
                PatchOperation("add", "/a", 1),
                PatchOperation("remove", "/b"),
                PatchOperation("replace", "", None),
                PatchOperation("test", "/c~1d", [1]),
            ),
        )
        self.assertEqual(operations[3].tokens, ("c/d",))

    def test_ignores_unknown_members(self) -> None:
        operations = parse_patch([{"op": "remove", "path": "/a", "value": 1, "x": 2}])
        self.assertEqual(operations, (PatchOperation("remove", "/a"),))

    def test_accepts_patch_operation_instances(self) -> None:
        operation = PatchOperation("add", "/a", 1)
        self.assertEqual(parse_patch((operation,)), (operation,))

    def test_rejects_non_sequence_patch(self) -> None:
        for patch in [None, "add", b"add", {"op": "add"}, 3]:
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                parse_patch(patch)  # type: ignore[arg-type]

    def test_rejects_malformed_records(self) -> None:
        cases = [
            "op",
            None,
            ["add", "/a", 1],
            {},
            {"path": "/a"},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "move", "path": "/a", "from": "/b"},
            {"op": "copy", "path": "/a", "from": "/b"},
            {"op": "ADD", "path": "/a", "value": 1},
            {"op": "add ", "path": "/a", "value": 1},
            {"op": "", "path": "/a"},
            {"op": None, "path": "/a"},
            {"op": ["add"], "path": "/a", "value": 1},
            {"op": "remove", "path": None},
            {"op": "remove", "path": 0},
            {"op": "remove", "path": "a"},
            {"op": "remove", "path": "/~2"},
        ]
        for record in cases:
            with self.subTest(record=record), self.assertRaises(JsonPatchError) as ctx:
                parse_patch([{"op": "test", "path": "", "value": 1}, record])
            self.assertEqual(ctx.exception.index, 1)
            self.assertTrue(str(ctx.exception).startswith("operation 1: "))

    def test_rejects_non_json_values(self) -> None:
        cyclic: list[object] = []
        cyclic.append(cyclic)
        for value in [
            float("nan"),
            float("inf"),
            -float("inf"),
            [1, float("nan")],
            {"a": {"b": float("inf")}},
            (1, 2),
            {1, 2},
            {1: "a"},
            {"a": {None: 1}},
            b"bytes",
            object(),
            cyclic,
        ]:
            with self.subTest(value=value), self.assertRaises(JsonPatchError):
                parse_patch([{"op": "add", "path": "/a", "value": value}])

    def test_shared_non_cyclic_values_are_accepted(self) -> None:
        shared = [1]
        parse_patch([{"op": "add", "path": "/a", "value": [shared, shared]}])

    def test_patch_operation_validates_and_is_frozen(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation("move", "/a")
        with self.assertRaises(JsonPatchError):
            PatchOperation("add", "a", 1)
        with self.assertRaises(JsonPatchError):
            PatchOperation("add", "/a", float("nan"))
        with self.assertRaises(JsonPatchError):
            PatchOperation("remove", "/a", 1)
        operation = PatchOperation("add", "/a", 1)
        with self.assertRaises(FrozenInstanceError):
            operation.op = "remove"  # type: ignore[misc]

    def test_operations_constant(self) -> None:
        self.assertEqual(OPERATIONS, ("add", "remove", "replace", "test"))


class TestAdd(unittest.TestCase):
    def test_adds_new_member_at_end(self) -> None:
        result = apply_patch({"b": 1, "a": 2}, [{"op": "add", "path": "/c", "value": 3}])
        self.assertEqual(list(result.items()), [("b", 1), ("a", 2), ("c", 3)])

    def test_add_existing_member_replaces_in_place(self) -> None:
        result = apply_patch({"a": 1, "b": 2}, [{"op": "add", "path": "/a", "value": 9}])
        self.assertEqual(list(result.items()), [("a", 9), ("b", 2)])

    def test_adds_empty_and_escaped_member_names(self) -> None:
        result = apply_patch(
            {},
            [
                {"op": "add", "path": "/", "value": 0},
                {"op": "add", "path": "/a~1b", "value": 1},
                {"op": "add", "path": "/m~0n", "value": 2},
            ],
        )
        self.assertEqual(result, {"": 0, "a/b": 1, "m~n": 2})

    def test_inserts_into_array(self) -> None:
        doc = [1, 2, 3]
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/0", "value": 0}]), [0, 1, 2, 3])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/1", "value": 9}]), [1, 9, 2, 3])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/3", "value": 4}]), [1, 2, 3, 4])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/-", "value": 4}]), [1, 2, 3, 4])

    def test_adds_to_empty_array(self) -> None:
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": "x"}]), ["x"])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/-", "value": "x"}]), ["x"])

    def test_adds_nested(self) -> None:
        doc = {"a": [{"b": {}}]}
        result = apply_patch(doc, [{"op": "add", "path": "/a/0/b/c", "value": [1]}])
        self.assertEqual(result, {"a": [{"b": {"c": [1]}}]})

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_rejects_bad_array_indices(self) -> None:
        for path in ["/4", "/01", "/00", "/-1", "/+1", "/ 1", "/1 ", "/1\n", "/1.0", "/", "/a", "/١", "/0x1"]:
            with self.subTest(path=path), self.assertRaises(JsonPatchError):
                apply_patch([1, 2, 3], [{"op": "add", "path": path, "value": 0}])

    def test_rejects_missing_parent(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_rejects_scalar_parent(self) -> None:
        for doc in [{"a": 1}, {"a": "text"}, {"a": None}]:
            with self.subTest(doc=doc), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_dash_is_not_traversable(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [{}]}, [{"op": "add", "path": "/a/-/b", "value": 1}])


class TestRemove(unittest.TestCase):
    def test_removes_member(self) -> None:
        result = apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}])
        self.assertEqual(result, {"b": 2})

    def test_removes_array_element_and_shifts(self) -> None:
        doc = [1, 2, 3]
        self.assertEqual(apply_patch(doc, [{"op": "remove", "path": "/0"}]), [2, 3])
        self.assertEqual(apply_patch(doc, [{"op": "remove", "path": "/2"}]), [1, 2])

    def test_rejects_missing_targets(self) -> None:
        cases = [
            ({"a": 1}, "/b"),
            ([1, 2], "/2"),
            ([], "/0"),
            ([1], "/-"),
            ([1], "/01"),
            ({"a": {}}, "/a/b"),
        ]
        for doc, path in cases:
            with self.subTest(path=path), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "remove", "path": path}])

    def test_rejects_root(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class TestReplace(unittest.TestCase):
    def test_replaces_member_in_place(self) -> None:
        result = apply_patch({"a": 1, "b": 2}, [{"op": "replace", "path": "/a", "value": None}])
        self.assertEqual(list(result.items()), [("a", None), ("b", 2)])

    def test_replaces_array_element(self) -> None:
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "replace", "path": "/1", "value": "x"}]), [1, "x", 3]
        )

    def test_replaces_root(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "replace", "path": "", "value": {"a": 1}}]), {"a": 1})

    def test_rejects_missing_targets(self) -> None:
        for doc, path in [({"a": 1}, "/b"), ([1], "/1"), ([1], "/-"), ("text", "/0")]:
            with self.subTest(path=path), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "replace", "path": path, "value": 0}])


class TestTest(unittest.TestCase):
    def test_passes_on_equal_values(self) -> None:
        doc = {"a": [1, {"b": "c"}], "n": None, "t": True, "f": 1.5}
        patch = [
            {"op": "test", "path": "", "value": copy.deepcopy(doc)},
            {"op": "test", "path": "/a/1/b", "value": "c"},
            {"op": "test", "path": "/n", "value": None},
            {"op": "test", "path": "/t", "value": True},
            {"op": "test", "path": "/f", "value": 1.5},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_numbers_compare_numerically(self) -> None:
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}])

    def test_object_member_order_is_ignored(self) -> None:
        apply_patch({"a": {"x": 1, "y": 2}}, [{"op": "test", "path": "/a", "value": {"y": 2, "x": 1}}])

    def test_fails_on_mismatch(self) -> None:
        cases = [
            ({"a": 1}, "/a", 2),
            ({"a": 1}, "/a", True),
            ({"a": True}, "/a", 1),
            ({"a": 0}, "/a", False),
            ({"a": False}, "/a", None),
            ({"a": "1"}, "/a", 1),
            ({"a": [1, 2]}, "/a", [2, 1]),
            ({"a": [1]}, "/a", [1, 1]),
            ({"a": [True]}, "/a", [1]),
            ({"a": {"x": 1}}, "/a", {"x": 1, "y": 2}),
            ({"a": {"x": 1}}, "/a", {"x": True}),
            ({"a": []}, "/a", {}),
            ({"a": 1}, "/b", 1),
            ([1], "/1", 1),
            ([1], "/-", 1),
        ]
        for doc, path, value in cases:
            with self.subTest(doc=doc, value=value), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])


class TestApplyPatch(unittest.TestCase):
    def test_empty_patch_returns_equal_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])

    def test_scalar_documents(self) -> None:
        self.assertEqual(apply_patch(None, []), None)
        self.assertEqual(apply_patch(5, [{"op": "replace", "path": "", "value": 6}]), 6)

    def test_operations_apply_in_order(self) -> None:
        result = apply_patch(
            {},
            [
                {"op": "add", "path": "/list", "value": []},
                {"op": "add", "path": "/list/-", "value": "a"},
                {"op": "add", "path": "/list/0", "value": "b"},
                {"op": "test", "path": "/list", "value": ["b", "a"]},
                {"op": "remove", "path": "/list/1"},
                {"op": "replace", "path": "/list/0", "value": "c"},
            ],
        )
        self.assertEqual(result, {"list": ["c"]})

    def test_does_not_mutate_input_on_success(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 3}}
        snapshot = copy.deepcopy(doc)
        apply_patch(doc, [{"op": "remove", "path": "/a/0"}, {"op": "add", "path": "/b/d", "value": 4}])
        self.assertEqual(doc, snapshot)

    def test_rolls_back_on_failure(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 3}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a", "value": [1, 2]},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, 2)
        self.assertIn("test failed", str(ctx.exception))
        self.assertEqual(doc, snapshot)

    def test_validates_whole_patch_before_applying(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, [{"op": "remove", "path": "/a"}, {"op": "move", "path": "/b"}])
        self.assertEqual(ctx.exception.index, 1)
        self.assertEqual(doc, {"a": 1})

    def test_inserted_values_are_not_aliased(self) -> None:
        value = {"x": [1]}
        result = apply_patch(
            {},
            [
                {"op": "add", "path": "/a", "value": value},
                {"op": "add", "path": "/b", "value": value},
            ],
        )
        result["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})
        self.assertEqual(result["b"], {"x": [1]})

    def test_rejects_non_json_document(self) -> None:
        for doc in [float("nan"), {"a": float("inf")}, (1, 2), {1: "a"}, {"a": {1, 2}}]:
            with self.subTest(doc=doc), self.assertRaises(JsonPatchError) as ctx:
                apply_patch(doc, [])
            self.assertIsNone(ctx.exception.index)

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])

    def test_is_deterministic(self) -> None:
        doc = {"z": 1, "y": [3, 2, 1]}
        patch = [{"op": "add", "path": "/x", "value": {"k": 1}}, {"op": "remove", "path": "/y/0"}]
        first = apply_patch(doc, patch)
        second = apply_patch(doc, patch)
        self.assertEqual(first, second)
        self.assertEqual(list(first), ["z", "y", "x"])


if __name__ == "__main__":
    unittest.main()
