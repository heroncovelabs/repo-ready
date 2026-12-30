import copy
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30a_json_patch_183 import (
    JsonPatchError,
    PatchOperation,
    apply_patch,
    parse_operation,
    parse_patch,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_root_and_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), ())
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("/a/0/b"), ("a", "0", "b"))
        self.assertEqual(parse_pointer("/a//b"), ("a", "", "b"))

    def test_unescapes_in_rfc_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ("a/b", "m~n", "~1"))

    def test_rejects_malformed(self) -> None:
        for pointer in ("a", "a/b", "/~", "/a~2", "/~a", "/ok/x~"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)
        with self.assertRaises(JsonPatchError):
            parse_pointer(None)  # type: ignore[arg-type]


class TestParseOperation(unittest.TestCase):
    def test_valid_records(self) -> None:
        self.assertEqual(
            parse_operation({"op": "add", "path": "/a", "value": None}),
            PatchOperation("add", "/a", None),
        )
        self.assertEqual(parse_operation({"op": "remove", "path": "/a"}), PatchOperation("remove", "/a"))

    def test_operation_is_frozen(self) -> None:
        operation = PatchOperation("test", "/a", 1)
        with self.assertRaises(FrozenInstanceError):
            operation.op = "add"  # type: ignore[misc]

    def test_rejects_malformed_records(self) -> None:
        bad = [
            [],
            "add",
            {},
            {"path": "/a"},
            {"op": "move", "path": "/a", "from": "/b"},
            {"op": "copy", "path": "/a", "from": "/b"},
            {"op": "ADD", "path": "/a", "value": 1},
            {"op": 1, "path": "/a"},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "remove", "path": "/a", "value": 1},
            {"op": "add", "path": "/a", "value": 1, "extra": True},
            {"op": "add", "path": 5, "value": 1},
            {"op": "add", "path": "a", "value": 1},
            {"op": "add", "path": "/a~", "value": 1},
            {"op": "add", "path": "/a", "value": float("nan")},
            {"op": "add", "path": "/a", "value": float("inf")},
            {"op": "add", "path": "/a", "value": {1: "x"}},
            {"op": "add", "path": "/a", "value": [object()]},
            {"op": "add", "path": "/a", "value": (1, 2)},
            {"op": "add", "path": "/a", "value": {1, 2}},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(JsonPatchError):
                parse_operation(record)  # type: ignore[arg-type]

    def test_dataclass_validates_directly(self) -> None:
        for args in (("move", "/a"), ("add", "a", 1), ("remove", "/a", 1), ("add", "/a", float("nan"))):
            with self.subTest(args=args), self.assertRaises(JsonPatchError):
                PatchOperation(*args)


class TestParsePatch(unittest.TestCase):
    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_mixed_inputs_keep_order(self) -> None:
        operations = parse_patch([PatchOperation("remove", "/b"), {"op": "add", "path": "/a", "value": 1}])
        self.assertEqual([op.op for op in operations], ["remove", "add"])

    def test_rejects_non_list(self) -> None:
        for patch in (None, "[]", b"[]", {"op": "add", "path": "/a", "value": 1}, 3):
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                parse_patch(patch)  # type: ignore[arg-type]

    def test_error_names_operation_index(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, r"^operation 1: "):
            parse_patch([{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}])


class TestApplyPatch(unittest.TestCase):
    def test_empty_patch_returns_equal_copy(self) -> None:
        document = {"a": [1, 2]}
        result = apply_patch(document, [])
        self.assertEqual(result, document)
        self.assertIsNot(result, document)
        self.assertIsNot(result["a"], document["a"])

    def test_add_to_object_and_overwrite(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}, {"op": "add", "path": "/a", "value": 3}])
        self.assertEqual(result, {"a": 3, "b": 2})

    def test_add_to_array_positions(self) -> None:
        patch = [
            {"op": "add", "path": "/0", "value": "first"},
            {"op": "add", "path": "/3", "value": "end"},
            {"op": "add", "path": "/-", "value": "dash"},
            {"op": "add", "path": "/2", "value": "middle"},
        ]
        self.assertEqual(apply_patch(["x", "y"], patch), ["first", "x", "middle", "y", "end", "dash"])

    def test_add_to_empty_containers(self) -> None:
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": 1}]), [1])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/-", "value": 1}]), [1])
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/", "value": 1}]), {"": 1})

    def test_add_nested_and_escaped_keys(self) -> None:
        result = apply_patch({"a/b": {"m~n": []}}, [{"op": "add", "path": "/a~1b/m~0n/-", "value": {"k": None}}])
        self.assertEqual(result, {"a/b": {"m~n": [{"k": None}]}})

    def test_remove(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/0"}]), [2, 3])
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/2"}]), [1, 2])

    def test_replace(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": [1]}]), {"a": [1]})
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": None}]), [1, None])

    def test_root_operations(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": [1]}]), [1])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": "x"}]), "x")
        self.assertEqual(apply_patch(5, [{"op": "test", "path": "", "value": 5}]), 5)
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_test_operation_semantics(self) -> None:
        document = {"n": 1, "f": 1.0, "b": True, "s": "x", "z": None, "o": {"k": [1, {"q": False}]}}
        passing = [
            ("/n", 1),
            ("/n", 1.0),
            ("/f", 1),
            ("/b", True),
            ("/s", "x"),
            ("/z", None),
            ("/o", {"k": [1, {"q": False}]}),
            ("/o/k/1/q", False),
        ]
        for path, value in passing:
            with self.subTest(path=path, value=value):
                apply_patch(document, [{"op": "test", "path": path, "value": value}])
        failing = [
            ("/n", True),
            ("/b", 1),
            ("/z", False),
            ("/s", "X"),
            ("/o", {"k": [1]}),
            ("/o/k/1/q", 0),
            ("/o", {"k": [1, {"q": False}], "extra": 1}),
        ]
        for path, value in failing:
            with self.subTest(path=path, value=value), self.assertRaisesRegex(JsonPatchError, "test failed"):
                apply_patch(document, [{"op": "test", "path": path, "value": value}])

    def test_missing_targets_and_bad_indices(self) -> None:
        document = {"a": [1, 2], "s": "text"}
        bad = [
            {"op": "remove", "path": "/missing"},
            {"op": "replace", "path": "/missing", "value": 1},
            {"op": "test", "path": "/missing", "value": 1},
            {"op": "add", "path": "/missing/x", "value": 1},
            {"op": "add", "path": "/a/3", "value": 1},
            {"op": "add", "path": "/a/01", "value": 1},
            {"op": "add", "path": "/a/-1", "value": 1},
            {"op": "add", "path": "/a/+1", "value": 1},
            {"op": "add", "path": "/a/ 1", "value": 1},
            {"op": "add", "path": "/a/1\n", "value": 1},
            {"op": "add", "path": "/a/x", "value": 1},
            {"op": "remove", "path": "/a/2"},
            {"op": "remove", "path": "/a/-"},
            {"op": "replace", "path": "/a/-", "value": 1},
            {"op": "test", "path": "/a/-", "value": 1},
            {"op": "replace", "path": "/a/2", "value": 1},
            {"op": "add", "path": "/s/0", "value": 1},
            {"op": "add", "path": "/s/x/y", "value": 1},
            {"op": "add", "path": "/a/5/x", "value": 1},
        ]
        for operation in bad:
            with self.subTest(operation=operation), self.assertRaises(JsonPatchError):
                apply_patch(document, [operation])

    def test_rollback_leaves_original_untouched(self) -> None:
        document = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(document)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "replace", "path": "/a/0", "value": 9},
            {"op": "test", "path": "/a/0", "value": 1},
        ]
        with self.assertRaisesRegex(JsonPatchError, r"^operation 3: test failed"):
            apply_patch(document, patch)
        self.assertEqual(document, snapshot)

    def test_success_does_not_mutate_input_or_alias_values(self) -> None:
        document = {"a": []}
        value = {"k": [1]}
        result = apply_patch(document, [{"op": "add", "path": "/a/0", "value": value}])
        self.assertEqual(document, {"a": []})
        result["a"][0]["k"].append(2)
        self.assertEqual(value, {"k": [1]})

    def test_operations_apply_sequentially(self) -> None:
        patch = [
            {"op": "add", "path": "/x", "value": {}},
            {"op": "add", "path": "/x/y", "value": 1},
            {"op": "test", "path": "/x", "value": {"y": 1}},
            {"op": "replace", "path": "/x/y", "value": 2},
            {"op": "remove", "path": "/x/y"},
        ]
        self.assertEqual(apply_patch({}, patch), {"x": {}})

    def test_deterministic(self) -> None:
        patch = [{"op": "add", "path": "/b", "value": 1}, {"op": "add", "path": "/a", "value": 2}]
        first = apply_patch({}, patch)
        self.assertEqual(list(first), ["b", "a"])
        self.assertEqual(apply_patch({}, patch), first)

    def test_rejects_non_json_document(self) -> None:
        for document in ({"a": object()}, {1: "x"}, [float("nan")], (1,)):
            with self.subTest(document=document), self.assertRaises(JsonPatchError):
                apply_patch(document, [])

    def test_validation_happens_before_any_change(self) -> None:
        document = {"a": 1}
        with self.assertRaisesRegex(JsonPatchError, r"^operation 1: "):
            apply_patch(document, [{"op": "remove", "path": "/a"}, {"op": "add", "path": "/b"}])
        self.assertEqual(document, {"a": 1})


if __name__ == "__main__":
    unittest.main()
