import copy
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_json_patch_063 import (
    OPERATIONS,
    JsonPatchError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_root_is_empty(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_splits_and_unescapes_tokens(self) -> None:
        self.assertEqual(parse_pointer("/a/0/b"), ("a", "0", "b"))
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ("a/b", "m~n", "~1"))
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("//"), ("", ""))

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a", "a/b", "/a~", "/a~2", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_rejects_non_string(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "must be a string"):
            parse_pointer(5)  # type: ignore[arg-type]


class TestParsePatch(unittest.TestCase):
    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_builds_frozen_operations_in_order(self) -> None:
        operations = parse_patch(
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/b", "value": "ignored"},
                {"op": "test", "path": "", "value": None, "extra": True},
            ]
        )
        self.assertEqual(
            operations,
            (
                PatchOperation("add", "/a", ("a",), 1),
                PatchOperation("remove", "/b", ("b",)),
                PatchOperation("test", "", (), None),
            ),
        )
        with self.assertRaises(FrozenInstanceError):
            operations[0].op = "remove"  # type: ignore[misc]

    def test_operations_constant(self) -> None:
        self.assertEqual(OPERATIONS, ("add", "remove", "replace", "test"))

    def test_rejects_non_sequence_patch(self) -> None:
        for patch in ({"op": "add"}, "[]", b"[]", None, 3):
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError) as ctx:
                parse_patch(patch)  # type: ignore[arg-type]
            self.assertIsNone(ctx.exception.index)

    def test_rejects_malformed_records(self) -> None:
        cases = [
            (["add"], "must be an object"),
            ([{"path": "/a"}], "missing 'op'"),
            ([{"op": "move", "path": "/a", "from": "/b"}], "unsupported op 'move'"),
            ([{"op": "copy", "path": "/a", "from": "/b"}], "unsupported op"),
            ([{"op": 1, "path": "/a"}], "unsupported op 1"),
            ([{"op": "ADD", "path": "/a", "value": 1}], "unsupported op"),
            ([{"op": "add", "value": 1}], "missing 'path'"),
            ([{"op": "add", "path": None, "value": 1}], "must be a string"),
            ([{"op": "add", "path": "a", "value": 1}], "must be empty or start"),
            ([{"op": "add", "path": "/a"}], "'add' requires 'value'"),
            ([{"op": "replace", "path": "/a"}], "'replace' requires 'value'"),
            ([{"op": "test", "path": "/a"}], "'test' requires 'value'"),
            ([{"op": "add", "path": "/a", "value": {1: "x"}}], "non-string key"),
            ([{"op": "add", "path": "/a", "value": (1, 2)}], "non-JSON type tuple"),
            ([{"op": "add", "path": "/a", "value": {"s": {1}}}], "non-JSON type set"),
            ([{"op": "add", "path": "/a", "value": float("nan")}], "non-finite"),
            ([{"op": "add", "path": "/a", "value": [float("inf")]}], "non-finite"),
        ]
        for patch, message in cases:
            with self.subTest(patch=patch), self.assertRaisesRegex(JsonPatchError, message) as ctx:
                parse_patch(patch)
            self.assertEqual(ctx.exception.index, 0)

    def test_reports_index_of_bad_operation(self) -> None:
        patch = [{"op": "test", "path": "", "value": 1}, {"op": "remove"}]
        with self.assertRaisesRegex(JsonPatchError, r"^operation 1: missing 'path'") as ctx:
            parse_patch(patch)
        self.assertEqual(ctx.exception.index, 1)

    def test_value_is_copied(self) -> None:
        value = {"x": [1]}
        (operation,) = parse_patch([{"op": "add", "path": "/a", "value": value}])
        value["x"].append(2)
        self.assertEqual(operation.value, {"x": [1]})


class TestApplyPatchHappyPaths(unittest.TestCase):
    def test_empty_patch_returns_equal_copy(self) -> None:
        document = {"a": [1, 2]}
        result = apply_patch(document, [])
        self.assertEqual(result, document)
        self.assertIsNot(result, document)
        self.assertIsNot(result["a"], document["a"])

    def test_add_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
            {"a": 1, "b": 2},
        )

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": [9]}]), {"a": [9]})

    def test_add_array_positions(self) -> None:
        document = {"xs": ["b", "c"]}
        self.assertEqual(
            apply_patch(document, [{"op": "add", "path": "/xs/0", "value": "a"}]),
            {"xs": ["a", "b", "c"]},
        )
        self.assertEqual(
            apply_patch(document, [{"op": "add", "path": "/xs/2", "value": "d"}]),
            {"xs": ["b", "c", "d"]},
        )
        self.assertEqual(
            apply_patch(document, [{"op": "add", "path": "/xs/-", "value": "d"}]),
            {"xs": ["b", "c", "d"]},
        )

    def test_add_to_empty_containers(self) -> None:
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/-", "value": 1}]), [1])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": 1}]), [1])
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/", "value": 1}]), {"": 1})

    def test_add_and_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])
        self.assertEqual(apply_patch([1], [{"op": "replace", "path": "", "value": None}]), None)

    def test_remove(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/2"}]), [1, 2])

    def test_replace(self) -> None:
        self.assertEqual(
            apply_patch({"a": {"b": 1}}, [{"op": "replace", "path": "/a/b", "value": False}]),
            {"a": {"b": False}},
        )
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 0}]), [0, 2])

    def test_escaped_keys(self) -> None:
        document = {"a/b": 1, "m~n": 2}
        patch = [
            {"op": "replace", "path": "/a~1b", "value": 10},
            {"op": "remove", "path": "/m~0n"},
        ]
        self.assertEqual(apply_patch(document, patch), {"a/b": 10})

    def test_operations_apply_in_order(self) -> None:
        patch = [
            {"op": "add", "path": "/obj", "value": {}},
            {"op": "add", "path": "/obj/list", "value": []},
            {"op": "add", "path": "/obj/list/-", "value": 1},
            {"op": "add", "path": "/obj/list/0", "value": 0},
            {"op": "test", "path": "/obj/list", "value": [0, 1]},
            {"op": "replace", "path": "/obj/list/1", "value": 2},
            {"op": "remove", "path": "/obj/list/0"},
        ]
        self.assertEqual(apply_patch({}, patch), {"obj": {"list": [2]}})

    def test_same_value_added_twice_is_independent(self) -> None:
        patch = [
            {"op": "add", "path": "/a", "value": {"n": 1}},
            {"op": "add", "path": "/b", "value": {"n": 1}},
            {"op": "replace", "path": "/a/n", "value": 2},
        ]
        self.assertEqual(apply_patch({}, patch), {"a": {"n": 2}, "b": {"n": 1}})

    def test_patch_value_not_aliased_into_result(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})

    def test_accepts_tuple_patch(self) -> None:
        patch = ({"op": "add", "path": "/a", "value": 1},)
        self.assertEqual(apply_patch({}, patch), {"a": 1})


class TestApplyPatchTest(unittest.TestCase):
    def test_passing_tests(self) -> None:
        document = {"a": [1, {"b": "c"}], "n": None, "f": 2.0, "t": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "c"}]},
            {"op": "test", "path": "/a/1/b", "value": "c"},
            {"op": "test", "path": "/n", "value": None},
            {"op": "test", "path": "/f", "value": 2},
            {"op": "test", "path": "/t", "value": True},
            {"op": "test", "path": "", "value": copy.deepcopy(document)},
        ]
        self.assertEqual(apply_patch(document, patch), document)

    def test_object_member_order_is_irrelevant(self) -> None:
        document = {"o": {"x": 1, "y": 2}}
        self.assertEqual(apply_patch(document, [{"op": "test", "path": "/o", "value": {"y": 2, "x": 1}}]), document)

    def test_failing_tests(self) -> None:
        document = {"a": 1, "t": True, "s": "1", "l": [1, 2], "o": {"k": 1}, "z": 0}
        cases = [
            ("/a", 2),
            ("/a", True),
            ("/t", 1),
            ("/z", False),
            ("/a", "1"),
            ("/s", 1),
            ("/l", [1]),
            ("/l", [2, 1]),
            ("/o", {"k": 1, "j": 2}),
            ("/o", {"k": True}),
            ("/a", None),
        ]
        for path, value in cases:
            with self.subTest(path=path, value=value), self.assertRaisesRegex(JsonPatchError, "test failed"):
                apply_patch(document, [{"op": "test", "path": path, "value": value}])

    def test_missing_target(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "does not exist"):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])


class TestApplyPatchErrors(unittest.TestCase):
    def assertPatchError(self, document, patch, message, index=0) -> None:
        with self.assertRaisesRegex(JsonPatchError, message) as ctx:
            apply_patch(document, patch)
        self.assertEqual(ctx.exception.index, index)

    def test_missing_paths(self) -> None:
        self.assertPatchError({}, [{"op": "remove", "path": "/a"}], "does not exist")
        self.assertPatchError({}, [{"op": "replace", "path": "/a", "value": 1}], "does not exist")
        self.assertPatchError({}, [{"op": "add", "path": "/a/b", "value": 1}], "does not exist")
        self.assertPatchError({"a": [1]}, [{"op": "add", "path": "/a/5/b", "value": 1}], "does not exist")
        self.assertPatchError({"a": [1]}, [{"op": "add", "path": "/a/01/b", "value": 1}], "does not exist")

    def test_array_index_bounds(self) -> None:
        self.assertPatchError([1], [{"op": "add", "path": "/2", "value": 0}], "out of range")
        self.assertPatchError([1], [{"op": "remove", "path": "/1"}], "out of range")
        self.assertPatchError([1], [{"op": "replace", "path": "/1", "value": 0}], "out of range")
        self.assertPatchError([], [{"op": "remove", "path": "/0"}], "out of range")
        self.assertPatchError([1], [{"op": "test", "path": "/1", "value": 1}], "out of range")

    def test_invalid_array_indices(self) -> None:
        for token in ("01", "-1", "a", "1.0", "", " 1"):
            with self.subTest(token=token):
                self.assertPatchError([1, 2], [{"op": "replace", "path": f"/{token}", "value": 0}], "invalid array index")
        self.assertPatchError([1], [{"op": "remove", "path": "/-"}], "invalid array index")
        self.assertPatchError([1], [{"op": "replace", "path": "/-", "value": 0}], "invalid array index")

    def test_scalar_parent(self) -> None:
        self.assertPatchError({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}], "scalar parent")
        self.assertPatchError("text", [{"op": "add", "path": "/0", "value": 1}], "scalar parent")

    def test_cannot_remove_root(self) -> None:
        self.assertPatchError({}, [{"op": "remove", "path": ""}], "cannot remove the document root")

    def test_rejects_non_json_document(self) -> None:
        for document in ({1: "a"}, (1,), {"a": float("-inf")}, object()):
            with self.subTest(document=document), self.assertRaisesRegex(JsonPatchError, "document contains"):
                apply_patch(document, [])

    def test_error_reports_failing_operation_index(self) -> None:
        patch = [
            {"op": "add", "path": "/a", "value": 1},
            {"op": "test", "path": "/a", "value": 1},
            {"op": "remove", "path": "/missing"},
        ]
        self.assertPatchError({}, patch, r"^operation 2: path '/missing' does not exist", index=2)


class TestAtomicity(unittest.TestCase):
    def test_failure_leaves_document_untouched(self) -> None:
        document = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(document)
        patch = [
            {"op": "remove", "path": "/a/0"},
            {"op": "add", "path": "/b/d", "value": 2},
            {"op": "replace", "path": "", "value": None},
            {"op": "test", "path": "", "value": "no"},
        ]
        with self.assertRaisesRegex(JsonPatchError, "test failed"):
            apply_patch(document, patch)
        self.assertEqual(document, snapshot)

    def test_malformed_late_operation_applies_nothing(self) -> None:
        document = {"a": 1}
        patch = [{"op": "remove", "path": "/a"}, {"op": "move", "path": "/b", "from": "/a"}]
        with self.assertRaisesRegex(JsonPatchError, "operation 1: unsupported op"):
            apply_patch(document, patch)
        self.assertEqual(document, {"a": 1})

    def test_success_never_mutates_input(self) -> None:
        document = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(document)
        result = apply_patch(document, [{"op": "remove", "path": "/a/0"}, {"op": "add", "path": "/b/d", "value": 2}])
        self.assertEqual(result, {"a": [2], "b": {"c": 1, "d": 2}})
        self.assertEqual(document, snapshot)

    def test_deterministic_results(self) -> None:
        document = {"z": 1, "a": [3, 1, 2]}
        patch = [{"op": "add", "path": "/m", "value": 0}, {"op": "remove", "path": "/a/1"}]
        results = [apply_patch(document, patch) for _ in range(3)]
        self.assertEqual(results, [{"z": 1, "a": [3, 2], "m": 0}] * 3)
        self.assertEqual([list(result) for result in results], [["z", "a", "m"]] * 3)


if __name__ == "__main__":
    unittest.main()
