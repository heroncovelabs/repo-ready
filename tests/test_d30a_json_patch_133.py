import unittest

from repo_ready.d30a_json_patch_133 import (
    JsonPatchError,
    PatchOperation,
    apply_patch,
    clone_json,
    format_pointer,
    json_equal,
    parse_patch,
    parse_pointer,
)


class ParsePointerTestCase(unittest.TestCase):
    def test_root_pointer(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_tokens_and_escapes(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/c~0d/~01"), ("a/b", "c~d", "~1"))
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("/a//b"), ("a", "", "b"))

    def test_format_round_trip(self) -> None:
        tokens = ("a/b", "c~d", "", "0")
        self.assertEqual(parse_pointer(format_pointer(tokens)), tokens)
        self.assertEqual(format_pointer(()), "")

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "a/b", "/a~", "/a~2", "/~x", " /a"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_non_string_pointer(self) -> None:
        for pointer in (None, 1, ["a"], b"/a"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)  # type: ignore[arg-type]


class ParsePatchTestCase(unittest.TestCase):
    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_typed_operations_in_order(self) -> None:
        ops = parse_patch(
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/b"},
                {"op": "replace", "path": "/c/0", "value": None},
                {"op": "test", "path": "", "value": {}},
            ]
        )
        self.assertEqual(
            ops,
            (
                PatchOperation("add", ("a",), 1),
                PatchOperation("remove", ("b",)),
                PatchOperation("replace", ("c", "0"), None),
                PatchOperation("test", (), {}),
            ),
        )

    def test_patch_must_be_list(self) -> None:
        for raw in (None, "[]", b"[]", {"op": "add"}, 5):
            with self.subTest(raw=raw), self.assertRaises(JsonPatchError):
                parse_patch(raw)  # type: ignore[arg-type]

    def test_malformed_operations(self) -> None:
        cases = [
            "add",
            None,
            ["op", "add"],
            {},
            {"path": "/a", "value": 1},
            {"op": "move", "from": "/a", "path": "/b"},
            {"op": "copy", "from": "/a", "path": "/b"},
            {"op": "ADD", "path": "/a", "value": 1},
            {"op": 1, "path": "/a", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "add", "value": 1},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "remove", "path": "/a", "value": 1},
            {"op": "remove", "path": ""},
            {"op": "add", "path": "/a", "value": 1, "extra": True},
            {"op": "add", "path": "a", "value": 1},
            {"op": "add", "path": None, "value": 1},
            {"op": "add", "path": "/a", "value": float("nan")},
            {"op": "add", "path": "/a", "value": float("inf")},
            {"op": "add", "path": "/a", "value": {1: "x"}},
            {"op": "add", "path": "/a", "value": (1, 2)},
            {"op": "add", "path": "/a", "value": {1, 2}},
            {"op": "add", "path": "/a", "value": [object()]},
        ]
        for entry in cases:
            with self.subTest(entry=entry), self.assertRaises(JsonPatchError):
                parse_patch([entry])

    def test_error_reports_operation_index(self) -> None:
        with self.assertRaises(JsonPatchError) as ctx:
            parse_patch([{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/b"}])
        self.assertEqual(ctx.exception.index, 1)
        self.assertIn("operation 1", str(ctx.exception))

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_patch([{}])


class PatchOperationTestCase(unittest.TestCase):
    def test_direct_construction_is_validated(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation("move", ("a",), 1)
        with self.assertRaises(JsonPatchError):
            PatchOperation("add", "/a", 1)  # type: ignore[arg-type]
        with self.assertRaises(JsonPatchError):
            PatchOperation("add", ("a", 0), 1)  # type: ignore[arg-type]
        with self.assertRaises(JsonPatchError):
            PatchOperation("add", ("a",))
        with self.assertRaises(JsonPatchError):
            PatchOperation("remove", ())

    def test_value_is_copied(self) -> None:
        value = {"x": [1]}
        op = PatchOperation("add", ("a",), value)
        value["x"].append(2)
        self.assertEqual(op.value, {"x": [1]})

    def test_operations_are_accepted_by_apply(self) -> None:
        ops = parse_patch([{"op": "add", "path": "/a", "value": 1}])
        self.assertEqual(apply_patch({}, ops), {"a": 1})


class ApplyPatchTestCase(unittest.TestCase):
    def test_empty_patch_returns_equal_copy(self) -> None:
        doc = {"a": [1, 2]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])

    def test_add_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
            {"a": 1, "b": 2},
        )

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": [9]}]),
            {"a": [9]},
        )

    def test_add_to_array(self) -> None:
        doc = {"a": [1, 2]}
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/a/0", "value": 0}]), {"a": [0, 1, 2]}
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/a/2", "value": 3}]), {"a": [1, 2, 3]}
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 3}]), {"a": [1, 2, 3]}
        )
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": "x"}]), ["x"])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_empty_key(self) -> None:
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/", "value": 1}]), {"": 1}
        )

    def test_escaped_keys(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        patch = [
            {"op": "replace", "path": "/a~1b", "value": 10},
            {"op": "remove", "path": "/m~0n"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a/b": 10})

    def test_remove(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])
        self.assertEqual(apply_patch([1], [{"op": "remove", "path": "/0"}]), [])

    def test_replace(self) -> None:
        self.assertEqual(
            apply_patch({"a": {"b": 1}}, [{"op": "replace", "path": "/a/b", "value": 2}]),
            {"a": {"b": 2}},
        )
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 5}]), [1, 5])
        self.assertEqual(apply_patch(1, [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_test_success(self) -> None:
        doc = {"a": [1, {"b": None}], "c": True, "d": 2}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": None}]},
            {"op": "test", "path": "/a/1/b", "value": None},
            {"op": "test", "path": "/c", "value": True},
            {"op": "test", "path": "/d", "value": 2.0},
            {"op": "test", "path": "", "value": doc},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_failures(self) -> None:
        doc = {"n": 1, "t": True, "s": "1", "l": [1, 2], "o": {"a": 1}, "z": None}
        cases = [
            ("/n", 2),
            ("/n", True),
            ("/t", 1),
            ("/s", 1),
            ("/l", [2, 1]),
            ("/l", [1]),
            ("/o", {"a": 1, "b": 2}),
            ("/o", {"a": True}),
            ("/z", False),
            ("/z", 0),
        ]
        for path, value in cases:
            with self.subTest(path=path, value=value), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_sequential_operations_see_prior_results(self) -> None:
        patch = [
            {"op": "add", "path": "/list", "value": []},
            {"op": "add", "path": "/list/-", "value": "a"},
            {"op": "add", "path": "/list/0", "value": "b"},
            {"op": "test", "path": "/list", "value": ["b", "a"]},
            {"op": "remove", "path": "/list/1"},
        ]
        self.assertEqual(apply_patch({}, patch), {"list": ["b"]})

    def test_application_errors(self) -> None:
        doc = {"a": [1, 2], "s": "text", "o": {}}
        cases = [
            {"op": "remove", "path": "/missing"},
            {"op": "replace", "path": "/missing", "value": 1},
            {"op": "test", "path": "/missing", "value": 1},
            {"op": "add", "path": "/missing/child", "value": 1},
            {"op": "add", "path": "/a/3", "value": 1},
            {"op": "add", "path": "/a/01", "value": 1},
            {"op": "add", "path": "/a/-1", "value": 1},
            {"op": "add", "path": "/a/+1", "value": 1},
            {"op": "add", "path": "/a/1 ", "value": 1},
            {"op": "add", "path": "/a/١", "value": 1},
            {"op": "add", "path": "/a/", "value": 1},
            {"op": "remove", "path": "/a/2"},
            {"op": "remove", "path": "/a/-"},
            {"op": "replace", "path": "/a/-", "value": 1},
            {"op": "test", "path": "/a/-", "value": 1},
            {"op": "replace", "path": "/a/2", "value": 1},
            {"op": "add", "path": "/s/0", "value": 1},
            {"op": "add", "path": "/s/x/y", "value": 1},
            {"op": "remove", "path": "/o/x"},
            {"op": "add", "path": "/a/x/y", "value": 1},
        ]
        for entry in cases:
            with self.subTest(entry=entry), self.assertRaises(JsonPatchError):
                apply_patch(doc, [entry])

    def test_failure_rolls_back_atomically(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = clone_json(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "replace", "path": "/b/c", "value": 2},
            {"op": "remove", "path": "/b"},
            {"op": "test", "path": "/a", "value": []},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, 3)
        self.assertEqual(doc, snapshot)

    def test_validation_failure_applies_nothing(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, [{"op": "remove", "path": "/a"}, {"op": "move", "path": "/b"}])
        self.assertEqual(ctx.exception.index, 1)
        self.assertEqual(doc, {"a": 1})

    def test_success_does_not_mutate_input_or_alias_values(self) -> None:
        doc = {"a": [1]}
        value = {"x": [0]}
        result = apply_patch(doc, [{"op": "add", "path": "/b", "value": value}])
        self.assertEqual(doc, {"a": [1]})
        value["x"].append(1)
        self.assertEqual(result["b"], {"x": [0]})

    def test_reused_operation_does_not_share_values(self) -> None:
        op = PatchOperation("add", ("-",), [])
        result = apply_patch([], [op, op])
        result[0].append(1)
        self.assertEqual(result, [[1], []])

    def test_shared_references_in_document_are_separated(self) -> None:
        shared = [1]
        result = apply_patch({"a": shared, "b": shared}, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(result, {"a": [1, 2], "b": [1]})

    def test_invalid_document(self) -> None:
        cyclic: list = []
        cyclic.append(cyclic)
        for doc in (cyclic, {1: "a"}, float("nan"), (1,), object()):
            with self.subTest(doc=doc), self.assertRaises(JsonPatchError):
                apply_patch(doc, [])

    def test_invalid_patch_container(self) -> None:
        for patch in (None, "[]", {"op": "add", "path": "", "value": 1}):
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                apply_patch({}, patch)  # type: ignore[arg-type]

    def test_deterministic_results(self) -> None:
        doc = {"z": 1, "a": 2}
        patch = [{"op": "add", "path": "/m", "value": 3}, {"op": "remove", "path": "/z"}]
        first = apply_patch(doc, patch)
        second = apply_patch(doc, patch)
        self.assertEqual(first, second)
        self.assertEqual(list(first), list(second))
        self.assertEqual(list(first), ["a", "m"])


class JsonEqualTestCase(unittest.TestCase):
    def test_equality_rules(self) -> None:
        self.assertTrue(json_equal(1, 1.0))
        self.assertTrue(json_equal({"a": [1, None]}, {"a": [1.0, None]}))
        self.assertTrue(json_equal(False, False))
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(0, False))
        self.assertFalse(json_equal("a", ["a"]))
        self.assertFalse(json_equal(None, {}))
        self.assertFalse(json_equal([], {}))


if __name__ == "__main__":
    unittest.main()
