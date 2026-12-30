import copy
import unittest

from repo_ready.d30a_json_patch_193 import (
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

    def test_escapes_are_decoded_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b"), ("a/b",))
        self.assertEqual(parse_pointer("/m~0n"), ("m~n",))
        self.assertEqual(parse_pointer("/~01"), ("~1",))
        self.assertEqual(parse_pointer("/~10"), ("/0",))

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a", "a/b", "/~", "/a~", "/~2", "/a~b", "/ok/~/x", " /a"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)

    def test_rejects_non_string(self) -> None:
        for pointer in (None, 0, ["a"], b"/a"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)  # type: ignore[arg-type]


class TestParsePatch(unittest.TestCase):
    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_preserves_order(self) -> None:
        ops = parse_patch(
            [
                {"op": "test", "path": "/a", "value": 1},
                {"op": "remove", "path": "/a"},
                {"op": "add", "path": "/b", "value": None},
            ]
        )
        self.assertEqual(
            ops,
            (
                PatchOperation("test", "/a", 1),
                PatchOperation("remove", "/a"),
                PatchOperation("add", "/b", None),
            ),
        )
        self.assertEqual(ops[0].tokens, ("a",))

    def test_supported_ops(self) -> None:
        self.assertEqual(SUPPORTED_OPS, ("add", "remove", "replace", "test"))

    def test_rejects_non_list_patch(self) -> None:
        for patch in (None, {}, "[]", b"[]", 3, {"op": "add"}):
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError):
                    parse_patch(patch)  # type: ignore[arg-type]

    def test_rejects_malformed_operations(self) -> None:
        bad = [
            "add",
            None,
            ["op", "add"],
            {},
            {"path": "/a", "value": 1},
            {"op": 1, "path": "/a", "value": 1},
            {"op": "ADD", "path": "/a", "value": 1},
            {"op": "move", "path": "/a", "from": "/b"},
            {"op": "copy", "path": "/a", "from": "/b"},
            {"op": "add", "value": 1},
            {"op": "add", "path": None, "value": 1},
            {"op": "add", "path": "a", "value": 1},
            {"op": "add", "path": "/~2", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "remove", "path": "/a", "value": 1},
            {"op": "add", "path": "/a", "value": 1, "from": "/b"},
            {"op": "add", "path": "/a", "value": float("nan")},
            {"op": "add", "path": "/a", "value": float("inf")},
            {"op": "add", "path": "/a", "value": [1, float("-inf")]},
            {"op": "add", "path": "/a", "value": (1, 2)},
            {"op": "add", "path": "/a", "value": {1: "x"}},
            {"op": "add", "path": "/a", "value": {"x": {2, 3}}},
            {"op": "add", "path": "/a", "value": object()},
        ]
        for item in bad:
            with self.subTest(item=item):
                with self.assertRaises(JsonPatchError):
                    parse_patch([item])

    def test_error_names_operation_index(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "operation 1"):
            parse_patch([{"op": "remove", "path": "/a"}, {"op": "nope", "path": "/a"}])

    def test_dataclass_validates_directly(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation("move", "/a")
        with self.assertRaises(JsonPatchError):
            PatchOperation("add", "a", 1)
        with self.assertRaises(JsonPatchError):
            PatchOperation("add", "/a", float("nan"))
        with self.assertRaises(JsonPatchError):
            PatchOperation("remove", "/a", 1)

    def test_values_are_copied(self) -> None:
        value = {"x": [1]}
        (op,) = parse_patch([{"op": "add", "path": "/a", "value": value}])
        value["x"].append(2)
        self.assertEqual(op.value, {"x": [1]})


class TestApplyPatchHappyPaths(unittest.TestCase):
    def test_empty_patch_returns_equal_copy(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])

    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": [3]}]), {"a": [3]})

    def test_add_to_array_positions(self) -> None:
        doc = {"xs": [1, 2]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/xs/0", "value": 0}]), {"xs": [0, 1, 2]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/xs/1", "value": 9}]), {"xs": [1, 9, 2]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/xs/2", "value": 3}]), {"xs": [1, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/xs/-", "value": 3}]), {"xs": [1, 2, 3]})

    def test_add_to_empty_containers(self) -> None:
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": "x"}]), ["x"])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/-", "value": "x"}]), ["x"])
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/", "value": 1}]), {"": 1})

    def test_add_with_escaped_keys(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1}, {"op": "add", "path": "/c~0d", "value": 2}])
        self.assertEqual(result, {"a/b": 1, "c~d": 2})

    def test_add_null_value(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": None}]), {"a": None})

    def test_remove(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/0"}]), [2, 3])
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/2"}]), [1, 2])

    def test_replace(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": {"n": 1}}]), {"a": {"n": 1}})
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 5}]), [1, 5])

    def test_root_operations(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": [1]}]), [1])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": "s"}]), "s")
        self.assertEqual(apply_patch(5, [{"op": "test", "path": "", "value": 5}]), 5)

    def test_test_success(self) -> None:
        doc = {"a": [1, {"b": "c"}], "n": 1, "f": False, "z": None}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "c"}]},
            {"op": "test", "path": "/a/1/b", "value": "c"},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/f", "value": False},
            {"op": "test", "path": "/z", "value": None},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_operations_apply_sequentially(self) -> None:
        patch = [
            {"op": "add", "path": "/xs", "value": []},
            {"op": "add", "path": "/xs/-", "value": 1},
            {"op": "add", "path": "/xs/-", "value": 2},
            {"op": "replace", "path": "/xs/0", "value": 0},
            {"op": "test", "path": "/xs", "value": [0, 2]},
            {"op": "remove", "path": "/xs/1"},
        ]
        self.assertEqual(apply_patch({}, patch), {"xs": [0]})

    def test_added_value_is_not_shared(self) -> None:
        value = {"inner": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}, {"op": "add", "path": "/b", "value": value}])
        result["a"]["inner"].append(2)
        self.assertEqual(result["b"], {"inner": [1]})
        self.assertEqual(value, {"inner": [1]})

    def test_deterministic(self) -> None:
        doc = {"b": 1, "a": [3, 2, 1]}
        patch = [{"op": "add", "path": "/c", "value": 0}, {"op": "remove", "path": "/a/1"}]
        results = [apply_patch(doc, patch) for _ in range(3)]
        self.assertTrue(all(r == results[0] for r in results))
        self.assertEqual(list(results[0]), ["b", "a", "c"])


class TestApplyPatchFailures(unittest.TestCase):
    def assert_fails(self, doc: object, patch: list) -> None:
        before = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_missing_targets(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "remove", "path": "/b"}])
        self.assert_fails({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])
        self.assert_fails({"a": 1}, [{"op": "test", "path": "/b", "value": 1}])
        self.assert_fails({"a": 1}, [{"op": "add", "path": "/x/y", "value": 1}])

    def test_array_index_bounds(self) -> None:
        self.assert_fails([1, 2], [{"op": "add", "path": "/3", "value": 0}])
        self.assert_fails([1, 2], [{"op": "remove", "path": "/2"}])
        self.assert_fails([1, 2], [{"op": "replace", "path": "/2", "value": 0}])
        self.assert_fails([], [{"op": "remove", "path": "/0"}])
        self.assert_fails([1], [{"op": "test", "path": "/1", "value": 1}])

    def test_malformed_array_indices(self) -> None:
        for token in ("01", "-1", "+1", "1.0", " 1", "1 ", "a", "", "١", "1\n"):
            with self.subTest(token=token):
                self.assert_fails([1, 2], [{"op": "add", "path": f"/{token}", "value": 0}])
                self.assert_fails([1, 2], [{"op": "replace", "path": f"/{token}", "value": 0}])

    def test_append_token_only_valid_for_add(self) -> None:
        self.assert_fails([1], [{"op": "remove", "path": "/-"}])
        self.assert_fails([1], [{"op": "replace", "path": "/-", "value": 0}])
        self.assert_fails([1], [{"op": "test", "path": "/-", "value": 1}])
        self.assert_fails([[1]], [{"op": "add", "path": "/-/0", "value": 1}])

    def test_traverse_into_scalar(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.assert_fails({"a": "str"}, [{"op": "test", "path": "/a/0", "value": "s"}])

    def test_remove_root(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_test_mismatches(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])
        self.assert_fails({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        self.assert_fails({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
        self.assert_fails({"a": 0}, [{"op": "test", "path": "/a", "value": False}])
        self.assert_fails({"a": "1"}, [{"op": "test", "path": "/a", "value": 1}])
        self.assert_fails({"a": None}, [{"op": "test", "path": "/a", "value": False}])
        self.assert_fails({"a": [1, 2]}, [{"op": "test", "path": "/a", "value": [2, 1]}])
        self.assert_fails({"a": [1]}, [{"op": "test", "path": "/a", "value": [1, 2]}])
        self.assert_fails({"a": {"x": 1}}, [{"op": "test", "path": "/a", "value": {"x": 1, "y": 2}}])
        self.assert_fails({"a": [True]}, [{"op": "test", "path": "/a", "value": [1]}])

    def test_rollback_after_partial_application(self) -> None:
        doc = {"a": {"b": [1, 2]}, "c": "keep"}
        patch = [
            {"op": "add", "path": "/a/b/-", "value": 3},
            {"op": "remove", "path": "/c"},
            {"op": "replace", "path": "/a/b/0", "value": 100},
            {"op": "test", "path": "/a/b", "value": [1, 2, 3]},
        ]
        self.assert_fails(doc, patch)

    def test_error_reports_failing_operation(self) -> None:
        patch = [{"op": "add", "path": "/a", "value": 1}, {"op": "remove", "path": "/missing"}]
        with self.assertRaisesRegex(JsonPatchError, r"operation 1 \(remove '/missing'\)"):
            apply_patch({}, patch)

    def test_malformed_patch_leaves_document(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}])

    def test_rejects_non_json_document(self) -> None:
        for doc in ({1: "a"}, (1, 2), {"a": float("nan")}, {"a": {1, 2}}, object()):
            with self.subTest(doc=doc):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [])

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(JsonPatchError, ValueError))


if __name__ == "__main__":
    unittest.main()
