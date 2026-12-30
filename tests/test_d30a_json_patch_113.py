import copy
import unittest

from repo_ready.d30a_json_patch_113 import (
    SUPPORTED_OPS,
    JsonPatchError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_root_and_simple_paths(self) -> None:
        self.assertEqual(parse_pointer(""), ())
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("/a/b/0"), ("a", "b", "0"))
        self.assertEqual(parse_pointer("/a//b"), ("a", "", "b"))

    def test_escapes_decoded_in_rfc_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ("a/b", "m~n"))
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_rejects_malformed_pointers(self) -> None:
        for bad in ("a", "a/b", "/a~", "/a~2", "/~", "/a~x/b"):
            with self.subTest(pointer=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)

    def test_rejects_non_string(self) -> None:
        for bad in (None, 0, ["a"], b"/a"):
            with self.subTest(pointer=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)  # type: ignore[arg-type]


class TestPatchOperation(unittest.TestCase):
    def test_valid_operations(self) -> None:
        op = PatchOperation("add", "/a", 1)
        self.assertEqual(op.tokens, ("a",))
        self.assertEqual(op.to_dict(), {"op": "add", "path": "/a", "value": 1})
        self.assertEqual(PatchOperation("remove", "/a").to_dict(), {"op": "remove", "path": "/a"})
        self.assertEqual(PatchOperation("test", "", None).to_dict()["value"], None)

    def test_supported_ops(self) -> None:
        self.assertEqual(SUPPORTED_OPS, ("add", "remove", "replace", "test"))

    def test_rejects_unsupported_op(self) -> None:
        for bad in ("move", "copy", "ADD", "", None, 1):
            with self.subTest(op=bad), self.assertRaises(JsonPatchError):
                PatchOperation(bad, "/a", 1)  # type: ignore[arg-type]

    def test_value_presence_rules(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op), self.assertRaises(JsonPatchError):
                PatchOperation(op, "/a")
        with self.assertRaises(JsonPatchError):
            PatchOperation("remove", "/a", 1)

    def test_rejects_non_json_values(self) -> None:
        for bad in (float("nan"), float("inf"), {1: "x"}, (1, 2), {"a": {1, 2}}, [object()]):
            with self.subTest(value=bad), self.assertRaises(JsonPatchError):
                PatchOperation("add", "/a", bad)

    def test_rejects_bad_path(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation("add", "a", 1)


class TestParsePatch(unittest.TestCase):
    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_preserves_order_and_accepts_instances(self) -> None:
        existing = PatchOperation("test", "/x", 1)
        ops = parse_patch([{"op": "add", "path": "/a", "value": 1}, existing, {"op": "remove", "path": "/a"}])
        self.assertEqual([op.op for op in ops], ["add", "test", "remove"])
        self.assertIs(ops[1], existing)

    def test_rejects_non_list_patch(self) -> None:
        for bad in (None, {"op": "add"}, "[]", b"[]", 5):
            with self.subTest(patch=bad), self.assertRaises(JsonPatchError):
                parse_patch(bad)  # type: ignore[arg-type]

    def test_rejects_malformed_records_with_index(self) -> None:
        cases = [
            "add",
            None,
            {"path": "/a", "value": 1},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a", "value": 1, "from": "/b"},
            {"op": "move", "path": "/a"},
            {"op": "add", "path": 3, "value": 1},
        ]
        for bad in cases:
            with self.subTest(record=bad):
                with self.assertRaises(JsonPatchError) as ctx:
                    parse_patch([{"op": "test", "path": "", "value": 1}, bad])
                self.assertEqual(ctx.exception.index, 1)
                self.assertTrue(str(ctx.exception).startswith("operation 1: "))


class TestApplyPatchHappyPaths(unittest.TestCase):
    def test_empty_patch_returns_equal_copy(self) -> None:
        doc = {"a": [1, 2]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)

    def test_add_object_member_and_overwrite(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_array_positions(self) -> None:
        doc = [1, 2, 3]
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/0", "value": 0}]), [0, 1, 2, 3])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/1", "value": 9}]), [1, 9, 2, 3])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/3", "value": 4}]), [1, 2, 3, 4])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/-", "value": 4}]), [1, 2, 3, 4])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": "x"}]), ["x"])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/-", "value": "x"}]), ["x"])

    def test_add_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": None}]), None)

    def test_remove(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/0"}]), [2, 3])
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/2"}]), [1, 2])

    def test_replace(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": [2]}]), {"a": [2]})
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 5}]), [1, 5])

    def test_escaped_and_empty_keys(self) -> None:
        doc = {"a/b": 1, "m~n": 2, "": 3}
        patch = [
            {"op": "replace", "path": "/a~1b", "value": 10},
            {"op": "replace", "path": "/m~0n", "value": 20},
            {"op": "replace", "path": "/", "value": 30},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a/b": 10, "m~n": 20, "": 30})

    def test_nested_sequence_applies_in_order(self) -> None:
        doc = {"users": [{"name": "ann"}]}
        patch = [
            {"op": "add", "path": "/users/-", "value": {"name": "bob"}},
            {"op": "test", "path": "/users/1/name", "value": "bob"},
            {"op": "replace", "path": "/users/0/name", "value": "amy"},
            {"op": "add", "path": "/count", "value": 2},
            {"op": "remove", "path": "/users/1"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"users": [{"name": "amy"}], "count": 2})

    def test_test_operation_semantics(self) -> None:
        doc = {"n": 1, "f": 1.0, "b": True, "o": {"x": [1, {"y": None}]}, "s": "1"}
        passing = [
            ("/n", 1.0),
            ("/f", 1),
            ("/b", True),
            ("/o", {"x": [1, {"y": None}]}),
            ("", copy.deepcopy(doc)),
        ]
        for path, value in passing:
            with self.subTest(path=path):
                self.assertEqual(apply_patch(doc, [{"op": "test", "path": path, "value": value}]), doc)
        failing = [("/n", True), ("/b", 1), ("/s", 1), ("/o", {"x": [1]}), ("/o/x", [1, {"y": 0}])]
        for path, value in failing:
            with self.subTest(path=path), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_added_value_is_copied(self) -> None:
        value = {"inner": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        value["inner"].append(2)
        self.assertEqual(result, {"v": {"inner": [1]}})

    def test_deterministic(self) -> None:
        doc = {"b": 1, "a": [3, 2]}
        patch = [{"op": "add", "path": "/c", "value": 0}, {"op": "remove", "path": "/a/0"}]
        results = [apply_patch(doc, patch) for _ in range(3)]
        self.assertTrue(all(r == results[0] for r in results))
        self.assertEqual(list(results[0]), ["b", "a", "c"])


class TestApplyPatchErrors(unittest.TestCase):
    def assertPatchFails(self, doc: object, patch: list, index: int = 0) -> None:
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, index)

    def test_missing_targets(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": "/b"}])
        self.assertPatchFails({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])
        self.assertPatchFails({"a": 1}, [{"op": "test", "path": "/b", "value": 1}])
        self.assertPatchFails({"a": 1}, [{"op": "add", "path": "/x/y", "value": 1}])

    def test_array_index_bounds(self) -> None:
        doc = [1, 2]
        self.assertPatchFails(doc, [{"op": "add", "path": "/3", "value": 0}])
        self.assertPatchFails(doc, [{"op": "remove", "path": "/2"}])
        self.assertPatchFails(doc, [{"op": "replace", "path": "/2", "value": 0}])
        self.assertPatchFails([], [{"op": "remove", "path": "/0"}])
        self.assertPatchFails(doc, [{"op": "remove", "path": "/-"}])
        self.assertPatchFails(doc, [{"op": "replace", "path": "/-", "value": 0}])
        self.assertPatchFails(doc, [{"op": "test", "path": "/-", "value": 0}])

    def test_malformed_array_indices(self) -> None:
        for token in ("01", "-1", "+1", "1.0", " 1", "1 ", "", "a", "1\n", "١"):
            with self.subTest(token=token):
                self.assertPatchFails([1, 2], [{"op": "replace", "path": "/" + token, "value": 0}])
                self.assertPatchFails([1, 2], [{"op": "add", "path": "/" + token, "value": 0}])

    def test_traversing_scalars(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.assertPatchFails({"a": "str"}, [{"op": "test", "path": "/a/0", "value": "s"}])
        self.assertPatchFails(5, [{"op": "add", "path": "/a", "value": 1}])

    def test_cannot_remove_root(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_rejects_non_json_document(self) -> None:
        for bad in ({1: "a"}, (1, 2), {"a": float("nan")}, {"a": {1, 2}}):
            with self.subTest(doc=bad), self.assertRaises(JsonPatchError) as ctx:
                apply_patch(bad, [])
            self.assertIsNone(ctx.exception.index)

    def test_atomic_rollback_on_failure(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "replace", "path": "/missing", "value": 0},
        ]
        self.assertPatchFails(doc, patch, index=2)
        self.assertEqual(doc, snapshot)

    def test_failed_test_rolls_back(self) -> None:
        doc = {"v": 1}
        patch = [{"op": "replace", "path": "/v", "value": 2}, {"op": "test", "path": "/v", "value": 1}]
        self.assertPatchFails(doc, patch, index=1)
        self.assertEqual(doc, {"v": 1})

    def test_validation_happens_before_any_operation(self) -> None:
        doc = {"v": 1}
        patch = [{"op": "replace", "path": "/v", "value": 2}, {"op": "copy", "path": "/w"}]
        self.assertPatchFails(doc, patch, index=1)
        self.assertEqual(doc, {"v": 1})

    def test_success_does_not_mutate_input(self) -> None:
        doc = {"a": [1]}
        apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(doc, {"a": [1]})

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(JsonPatchError, ValueError))


if __name__ == "__main__":
    unittest.main()
