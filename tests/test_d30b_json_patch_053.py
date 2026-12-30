import copy
import dataclasses
import unittest

from repo_ready.d30b_json_patch_053 import (
    JsonPatchError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_root(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_tokens_and_escapes(self) -> None:
        self.assertEqual(parse_pointer("/a/b"), ("a", "b"))
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ("a/b", "m~n"))
        self.assertEqual(parse_pointer("/~01"), ("~1",))
        self.assertEqual(parse_pointer("/a//b"), ("a", "", "b"))

    def test_malformed(self) -> None:
        for pointer in ("a", "a/b", "/~", "/a~", "/~2", "/a~b", " /a"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)

    def test_non_string(self) -> None:
        for pointer in (None, 1, ["a"], b"/a"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)  # type: ignore[arg-type]


class TestParsePatch(unittest.TestCase):
    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_operations_in_order(self) -> None:
        ops = parse_patch(
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/b"},
                {"op": "replace", "path": "/c/0", "value": None},
                {"op": "test", "path": "", "value": {}},
            ]
        )
        self.assertEqual([op.op for op in ops], ["add", "remove", "replace", "test"])
        self.assertEqual(ops[2].tokens, ("c", "0"))
        self.assertIsNone(ops[1].value)

    def test_operation_is_frozen(self) -> None:
        (op,) = parse_patch([{"op": "add", "path": "/a", "value": 1}])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            op.path = "/b"  # type: ignore[misc]

    def test_value_is_copied(self) -> None:
        raw = [{"op": "add", "path": "/a", "value": [1]}]
        (op,) = parse_patch(raw)
        raw[0]["value"].append(2)  # type: ignore[union-attr]
        self.assertEqual(op.value, [1])

    def test_patch_not_a_list(self) -> None:
        for patch in (None, {}, "[]", ({"op": "remove", "path": "/a"},)):
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError):
                    parse_patch(patch)

    def test_malformed_operations(self) -> None:
        cases = [
            "add",
            ["op", "add"],
            {},
            {"path": "/a"},
            {"op": 1, "path": "/a"},
            {"op": "ADD", "path": "/a", "value": 1},
            {"op": "move", "from": "/a", "path": "/b"},
            {"op": "copy", "from": "/a", "path": "/b"},
            {"op": "add", "path": "/a"},
            {"op": "add", "value": 1},
            {"op": "remove", "path": "/a", "value": 1},
            {"op": "replace", "path": "/a", "value": 1, "extra": True},
            {"op": "test", "path": "a", "value": 1},
            {"op": "add", "path": None, "value": 1},
            {"op": "add", "path": "/a~2", "value": 1},
            {"op": "remove", "path": ""},
            {"op": "add", "path": "/a", "value": float("nan")},
            {"op": "add", "path": "/a", "value": float("inf")},
            {"op": "add", "path": "/a", "value": {1: "x"}},
            {"op": "add", "path": "/a", "value": (1, 2)},
            {"op": "add", "path": "/a", "value": {"s": {1, 2}}},
        ]
        for raw in cases:
            with self.subTest(raw=raw):
                with self.assertRaises(JsonPatchError) as ctx:
                    parse_patch([{"op": "test", "path": "", "value": 0}, raw])
                self.assertEqual(ctx.exception.index, 1)
                self.assertTrue(str(ctx.exception).startswith("operation 1:"))

    def test_cyclic_value_rejected(self) -> None:
        value: list[object] = []
        value.append(value)
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "add", "path": "/a", "value": value}])

    def test_shared_value_accepted(self) -> None:
        shared = [1]
        (op,) = parse_patch([{"op": "add", "path": "/a", "value": [shared, shared]}])
        self.assertEqual(op.value, [[1], [1]])

    def test_direct_construction_validated(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation("move", "/a", ("a",))
        with self.assertRaises(JsonPatchError):
            PatchOperation("add", "/a", ("b",), 1)
        with self.assertRaises(JsonPatchError):
            PatchOperation("remove", "", ())
        with self.assertRaises(JsonPatchError):
            PatchOperation("remove", "/a", ("a",), 1)
        with self.assertRaises(JsonPatchError):
            PatchOperation("add", "/a", ("a",), float("nan"))


class TestApplyAdd(unittest.TestCase):
    def test_add_object_member(self) -> None:
        doc = {"a": 1}
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/b", "value": 2}]),
            {"a": 1, "b": 2},
        )

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": [2]}]),
            {"a": [2]},
        )

    def test_add_empty_key_and_escaped_key(self) -> None:
        result = apply_patch(
            {},
            [
                {"op": "add", "path": "/", "value": 0},
                {"op": "add", "path": "/a~1b", "value": 1},
                {"op": "add", "path": "/m~0n", "value": 2},
            ],
        )
        self.assertEqual(result, {"": 0, "a/b": 1, "m~n": 2})

    def test_add_array_positions(self) -> None:
        doc = {"xs": [1, 2]}
        patch = [
            {"op": "add", "path": "/xs/0", "value": 0},
            {"op": "add", "path": "/xs/3", "value": 3},
            {"op": "add", "path": "/xs/-", "value": 4},
            {"op": "add", "path": "/xs/2", "value": 1.5},
        ]
        self.assertEqual(apply_patch(doc, patch), {"xs": [0, 1, 1.5, 2, 3, 4]})

    def test_add_to_empty_array(self) -> None:
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": "x"}]), ["x"])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/-", "value": "x"}]), ["x"])

    def test_add_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_errors(self) -> None:
        doc = {"xs": [1, 2], "s": "text", "n": None}
        for path in ("/xs/3", "/xs/01", "/xs/-1", "/xs/+1", "/xs/1.0", "/xs/ 1",
                     "/xs/", "/missing/a", "/s/0", "/n/a", "/xs/0/a"):
            with self.subTest(path=path):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "add", "path": path, "value": 0}])


class TestApplyRemove(unittest.TestCase):
    def test_remove_member_and_element(self) -> None:
        doc = {"a": 1, "b": [1, 2, 3]}
        patch = [
            {"op": "remove", "path": "/a"},
            {"op": "remove", "path": "/b/1"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"b": [1, 3]})

    def test_remove_last_element_leaves_empty(self) -> None:
        self.assertEqual(apply_patch([0], [{"op": "remove", "path": "/0"}]), [])

    def test_remove_errors(self) -> None:
        doc = {"a": {"b": 1}, "xs": [1]}
        for path in ("/missing", "/a/c", "/xs/1", "/xs/-", "/xs/00", "/a/b/c"):
            with self.subTest(path=path):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "remove", "path": path}])

    def test_remove_from_empty(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([], [{"op": "remove", "path": "/0"}])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])


class TestApplyReplace(unittest.TestCase):
    def test_replace_member_element_and_root(self) -> None:
        doc = {"a": 1, "xs": [1, 2]}
        patch = [
            {"op": "replace", "path": "/a", "value": {"nested": True}},
            {"op": "replace", "path": "/xs/1", "value": 20},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {"nested": True}, "xs": [1, 20]})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": 7}]), 7)

    def test_replace_preserves_key_order(self) -> None:
        result = apply_patch({"a": 1, "b": 2, "c": 3}, [{"op": "replace", "path": "/b", "value": 0}])
        self.assertEqual(list(result), ["a", "b", "c"])

    def test_replace_errors(self) -> None:
        doc = {"xs": [1]}
        for path in ("/missing", "/xs/1", "/xs/-"):
            with self.subTest(path=path):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "replace", "path": path, "value": 0}])


class TestApplyTest(unittest.TestCase):
    def test_success(self) -> None:
        doc = {"a": [1, {"b": "c"}], "n": None, "f": 1.0}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "c"}]},
            {"op": "test", "path": "/a/1/b", "value": "c"},
            {"op": "test", "path": "/n", "value": None},
            {"op": "test", "path": "/f", "value": 1},
            {"op": "test", "path": "", "value": copy.deepcopy(doc)},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_failures(self) -> None:
        doc = {"t": True, "one": 1, "zero": 0, "xs": [1, 2], "o": {"a": 1}, "s": "1"}
        cases = [
            ("/t", 1),
            ("/one", True),
            ("/zero", False),
            ("/zero", None),
            ("/s", 1),
            ("/xs", [2, 1]),
            ("/xs", [1]),
            ("/xs", [True, 2]),
            ("/o", {"a": 1, "b": 2}),
            ("/o", {"a": True}),
            ("/missing", None),
            ("/xs/2", 1),
            ("", {}),
        ]
        for path, value in cases:
            with self.subTest(path=path, value=value):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "test", "path": path, "value": value}])


class TestAtomicity(unittest.TestCase):
    def test_original_untouched_on_success(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        result = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 3},
                                   {"op": "remove", "path": "/b/c"}])
        self.assertEqual(doc, snapshot)
        self.assertEqual(result, {"a": [1, 2, 3], "b": {}})

    def test_rollback_on_failure(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, 2)
        self.assertEqual(doc, snapshot)

    def test_result_does_not_alias_patch_values(self) -> None:
        value = {"inner": [1]}
        ops = parse_patch([{"op": "add", "path": "/a", "value": value}])
        first = apply_patch({}, ops)
        first["a"]["inner"].append(2)
        self.assertEqual(ops[0].value, {"inner": [1]})
        self.assertEqual(apply_patch({}, ops), {"a": {"inner": [1]}})

    def test_later_ops_see_earlier_changes(self) -> None:
        patch = [
            {"op": "add", "path": "/a", "value": {}},
            {"op": "add", "path": "/a/b", "value": [0]},
            {"op": "test", "path": "/a/b/0", "value": 0},
        ]
        self.assertEqual(apply_patch({}, patch), {"a": {"b": [0]}})


class TestApplyInputs(unittest.TestCase):
    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertEqual(apply_patch(doc, ()), doc)

    def test_scalar_documents(self) -> None:
        for doc in (None, True, 0, 1.5, "", "text"):
            with self.subTest(doc=doc):
                self.assertEqual(apply_patch(doc, [{"op": "test", "path": "", "value": doc}]), doc)

    def test_invalid_documents(self) -> None:
        for doc in ({1: "a"}, (1,), {"a": float("nan")}, object(), {"a": b"x"}):
            with self.subTest(doc=doc):
                with self.assertRaises(JsonPatchError) as ctx:
                    apply_patch(doc, [])
                self.assertIsNone(ctx.exception.index)

    def test_parsed_operations_accepted(self) -> None:
        ops = parse_patch([{"op": "replace", "path": "/a", "value": 2}])
        self.assertEqual(apply_patch({"a": 1}, ops), {"a": 2})

    def test_deterministic(self) -> None:
        doc = {"z": 1, "a": 2}
        patch = [{"op": "add", "path": "/m", "value": 3}, {"op": "remove", "path": "/z"}]
        results = [apply_patch(doc, patch) for _ in range(3)]
        self.assertEqual([list(r) for r in results], [["a", "m"]] * 3)


if __name__ == "__main__":
    unittest.main()
