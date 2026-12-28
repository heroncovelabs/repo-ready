import copy
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_json_patch_103 import (
    OPERATIONS,
    JsonPatchError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_root_and_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), ())
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("/a/0/b"), ("a", "0", "b"))

    def test_escapes(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ("a/b", "m~n", "~1"))

    def test_invalid_pointers_raise(self) -> None:
        for bad in ("a", "a/b", "/~", "/~2", "/a~", "/~~01", 3, None):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)  # type: ignore[arg-type]


class TestParsePatch(unittest.TestCase):
    def test_parses_in_order(self) -> None:
        patch = parse_patch(
            [
                {"op": "test", "path": "/a", "value": 1},
                {"op": "remove", "path": "/a"},
                {"op": "add", "path": "/b", "value": [1, {"c": None}]},
            ]
        )
        self.assertEqual(
            patch,
            (
                PatchOperation(op="test", path="/a", value=1),
                PatchOperation(op="remove", path="/a"),
                PatchOperation(op="add", path="/b", value=[1, {"c": None}]),
            ),
        )
        self.assertEqual(OPERATIONS, ("add", "remove", "replace", "test"))

    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_value_is_copied(self) -> None:
        value = {"x": [1]}
        (operation,) = parse_patch([{"op": "add", "path": "/v", "value": value}])
        value["x"].append(2)
        self.assertEqual(operation.value, {"x": [1]})

    def test_extra_members_ignored(self) -> None:
        (operation,) = parse_patch([{"op": "remove", "path": "/a", "value": 1, "from": "/b"}])
        self.assertEqual(operation, PatchOperation(op="remove", path="/a"))

    def test_operation_is_frozen(self) -> None:
        (operation,) = parse_patch([{"op": "remove", "path": "/a"}])
        with self.assertRaises(FrozenInstanceError):
            operation.op = "add"  # type: ignore[misc]

    def test_patch_must_be_sequence(self) -> None:
        for bad in ("[]", b"[]", {"op": "add"}, None, 5, iter([])):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_patch(bad)  # type: ignore[arg-type]

    def test_malformed_operations_raise(self) -> None:
        for raw in (
            "add",
            None,
            {"path": "/a"},
            {"op": "move", "path": "/a", "from": "/b"},
            {"op": "copy", "path": "/a", "from": "/b"},
            {"op": "ADD", "path": "/a", "value": 1},
            {"op": 1, "path": "/a"},
            {"op": ["add"], "path": "/a", "value": 1},
            {"op": "remove"},
            {"op": "remove", "path": "a"},
            {"op": "remove", "path": 0},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "add", "path": "/a", "value": {1: "x"}},
            {"op": "add", "path": "/a", "value": float("nan")},
            {"op": "add", "path": "/a", "value": [float("inf")]},
            {"op": "add", "path": "/a", "value": (1, 2)},
            {"op": "add", "path": "/a", "value": {1, 2}},
        ):
            with self.subTest(raw=raw), self.assertRaises(JsonPatchError):
                parse_patch([raw])  # type: ignore[list-item]

    def test_direct_construction_is_validated(self) -> None:
        for kwargs in (
            {"op": "move", "path": "/a"},
            {"op": "remove", "path": "a"},
            {"op": "add", "path": "/a", "value": object()},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(JsonPatchError):
                PatchOperation(**kwargs)

    def test_error_reports_index(self) -> None:
        with self.assertRaises(JsonPatchError) as caught:
            parse_patch([{"op": "remove", "path": "/a"}, {"op": "nope", "path": "/a"}])
        self.assertEqual(caught.exception.index, 1)
        self.assertIn("operation 1", str(caught.exception))
        self.assertIsInstance(caught.exception, ValueError)


class TestApplyPatch(unittest.TestCase):
    def test_rfc_add_object_member(self) -> None:
        result = apply_patch({"foo": "bar"}, [{"op": "add", "path": "/baz", "value": "qux"}])
        self.assertEqual(result, {"foo": "bar", "baz": "qux"})

    def test_rfc_add_array_element(self) -> None:
        result = apply_patch({"foo": ["bar", "baz"]}, [{"op": "add", "path": "/foo/1", "value": "qux"}])
        self.assertEqual(result, {"foo": ["bar", "qux", "baz"]})

    def test_add_append_and_boundaries(self) -> None:
        document = {"a": [1, 2]}
        self.assertEqual(apply_patch(document, [{"op": "add", "path": "/a/-", "value": 3}]), {"a": [1, 2, 3]})
        self.assertEqual(apply_patch(document, [{"op": "add", "path": "/a/2", "value": 3}]), {"a": [1, 2, 3]})
        self.assertEqual(apply_patch(document, [{"op": "add", "path": "/a/0", "value": 0}]), {"a": [0, 1, 2]})
        self.assertEqual(apply_patch({"a": []}, [{"op": "add", "path": "/a/0", "value": 1}]), {"a": [1]})

    def test_add_replaces_existing_member(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}])
        self.assertEqual(result, {"a": 2})

    def test_add_with_escaped_and_empty_keys(self) -> None:
        result = apply_patch(
            {},
            [
                {"op": "add", "path": "/a~1b", "value": 1},
                {"op": "add", "path": "/m~0n", "value": 2},
                {"op": "add", "path": "/", "value": 3},
            ],
        )
        self.assertEqual(result, {"a/b": 1, "m~n": 2, "": 3})

    def test_rfc_remove(self) -> None:
        document = {"baz": "qux", "foo": "bar", "list": ["a", "b", "c"]}
        result = apply_patch(document, [{"op": "remove", "path": "/baz"}, {"op": "remove", "path": "/list/1"}])
        self.assertEqual(result, {"foo": "bar", "list": ["a", "c"]})

    def test_rfc_replace(self) -> None:
        document = {"baz": "qux", "foo": "bar", "list": [1, 2]}
        result = apply_patch(
            document,
            [{"op": "replace", "path": "/baz", "value": "boo"}, {"op": "replace", "path": "/list/1", "value": 9}],
        )
        self.assertEqual(result, {"baz": "boo", "foo": "bar", "list": [1, 9]})

    def test_rfc_test_success(self) -> None:
        document = {"baz": "qux", "foo": ["a", 2, "c"]}
        patch = [
            {"op": "test", "path": "/baz", "value": "qux"},
            {"op": "test", "path": "/foo/1", "value": 2},
        ]
        self.assertEqual(apply_patch(document, patch), document)

    def test_nested_paths(self) -> None:
        document = {"a": {"b": [{"c": 1}]}}
        result = apply_patch(document, [{"op": "replace", "path": "/a/b/0/c", "value": 2}])
        self.assertEqual(result, {"a": {"b": [{"c": 2}]}})

    def test_whole_document_operations(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": [1]}]), [1])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": "x"}]), "x")
        self.assertEqual(apply_patch([1], [{"op": "test", "path": "", "value": [1]}]), [1])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_empty_patch_returns_equal_copy(self) -> None:
        document = {"a": [1]}
        result = apply_patch(document, [])
        self.assertEqual(result, document)
        self.assertIsNot(result, document)
        self.assertEqual(apply_patch(None, []), None)

    def test_accepts_parsed_operations(self) -> None:
        patch = parse_patch([{"op": "add", "path": "/a", "value": 1}])
        self.assertEqual(apply_patch({}, patch), {"a": 1})

    def test_operations_apply_in_order(self) -> None:
        patch = [
            {"op": "add", "path": "/a", "value": []},
            {"op": "add", "path": "/a/-", "value": 1},
            {"op": "add", "path": "/a/0", "value": 0},
            {"op": "test", "path": "/a", "value": [0, 1]},
        ]
        self.assertEqual(apply_patch({}, patch), {"a": [0, 1]})

    def test_result_does_not_share_inserted_values(self) -> None:
        value = {"x": 1}
        patch = parse_patch([{"op": "add", "path": "/a", "value": value}, {"op": "add", "path": "/b", "value": value}])
        result = apply_patch({}, patch)
        result["a"]["x"] = 2
        self.assertEqual(result["b"], {"x": 1})
        self.assertEqual(patch[0].value, {"x": 1})

    def test_test_uses_json_equality(self) -> None:
        self.assertEqual(apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": 1.0}]), {"n": 1})
        mismatches = (
            (True, 1),
            (0, False),
            (1, "1"),
            (None, False),
            ([1, 2], [2, 1]),
            ({"a": 1}, {"a": 1, "b": 2}),
        )
        for actual, expected in mismatches:
            with self.subTest(actual=actual, expected=expected), self.assertRaises(JsonPatchError):
                apply_patch({"v": actual}, [{"op": "test", "path": "/v", "value": expected}])
        nested = {"v": {"a": [True, {"b": None}]}}
        self.assertEqual(apply_patch(nested, [{"op": "test", "path": "/v", "value": {"a": [True, {"b": None}]}}]), nested)

    def test_application_errors(self) -> None:
        cases = [
            ({"a": 1}, {"op": "remove", "path": "/missing"}),
            ({"a": 1}, {"op": "replace", "path": "/missing", "value": 1}),
            ({"a": 1}, {"op": "test", "path": "/missing", "value": 1}),
            ({"a": 1}, {"op": "add", "path": "/missing/child", "value": 1}),
            ({"a": 1}, {"op": "add", "path": "/a/b", "value": 1}),
            ({"a": "s"}, {"op": "add", "path": "/a/b/c", "value": 1}),
            ({"a": [1]}, {"op": "add", "path": "/a/2", "value": 1}),
            ({"a": [1]}, {"op": "remove", "path": "/a/1"}),
            ({"a": [1]}, {"op": "replace", "path": "/a/1", "value": 1}),
            ({"a": [1]}, {"op": "remove", "path": "/a/-"}),
            ({"a": [1]}, {"op": "add", "path": "/a/01", "value": 1}),
            ({"a": [1]}, {"op": "add", "path": "/a/-1", "value": 1}),
            ({"a": [1]}, {"op": "add", "path": "/a/x", "value": 1}),
            ({"a": [1]}, {"op": "add", "path": "/a/١", "value": 1}),
            ({"a": [[1]]}, {"op": "remove", "path": "/a/5/0"}),
            ({"a": 1}, {"op": "test", "path": "/a", "value": 2}),
        ]
        for document, operation in cases:
            with self.subTest(operation=operation), self.assertRaises(JsonPatchError):
                apply_patch(document, [operation])

    def test_invalid_document_raises(self) -> None:
        for bad in ({1: "a"}, (1,), object(), float("nan")):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                apply_patch(bad, [])

    def test_atomic_rollback_on_failure(self) -> None:
        document = {"a": [1, 2], "b": {"c": "d"}}
        snapshot = copy.deepcopy(document)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "replace", "path": "/a/0", "value": 0},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaises(JsonPatchError) as caught:
            apply_patch(document, patch)
        self.assertEqual(caught.exception.index, 3)
        self.assertEqual(document, snapshot)

    def test_malformed_operation_fails_before_any_change(self) -> None:
        document = {"a": 1}
        with self.assertRaises(JsonPatchError) as caught:
            apply_patch(document, [{"op": "remove", "path": "/a"}, {"op": "move", "path": "/b"}])
        self.assertEqual(caught.exception.index, 1)
        self.assertEqual(document, {"a": 1})

    def test_success_does_not_mutate_input(self) -> None:
        document = {"a": [1]}
        result = apply_patch(document, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(result, {"a": [1, 2]})
        self.assertEqual(document, {"a": [1]})

    def test_deterministic(self) -> None:
        document = {"z": 1, "a": [3, 1]}
        patch = [{"op": "add", "path": "/m", "value": {"y": 1, "b": 2}}, {"op": "remove", "path": "/z"}]
        first = apply_patch(document, patch)
        second = apply_patch(document, patch)
        self.assertEqual(first, second)
        self.assertEqual(list(first), ["a", "m"])


if __name__ == "__main__":
    unittest.main()
