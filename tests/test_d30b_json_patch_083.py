import copy
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30b_json_patch_083 import (
    MISSING,
    JsonPatchError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)

DOC = {"name": "app", "tags": ["a", "b", "c"], "meta": {"owner": "ops", "count": 2}}


class TestParsePointer(unittest.TestCase):
    def test_root_and_simple_paths(self) -> None:
        self.assertEqual(parse_pointer(""), ())
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("/a/0/b"), ("a", "0", "b"))
        self.assertEqual(parse_pointer("/a//b"), ("a", "", "b"))

    def test_escapes_decode_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ("a/b", "m~n"))
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_invalid_pointers_raise(self) -> None:
        for bad in ("a", "a/b", " /a", "/a~", "/a~2", "/~x", None, 1, ["/a"]):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)


class TestParsePatch(unittest.TestCase):
    def test_parses_operations_in_order(self) -> None:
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
        self.assertIs(ops[1].value, MISSING)
        self.assertEqual(ops[0].tokens, ("a",))

    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())
        self.assertEqual(parse_patch(()), ())

    def test_operation_is_frozen(self) -> None:
        (op,) = parse_patch([{"op": "remove", "path": "/a"}])
        with self.assertRaises(FrozenInstanceError):
            op.path = "/b"  # type: ignore[misc]

    def test_value_is_copied(self) -> None:
        value = {"x": [1]}
        (op,) = parse_patch([{"op": "add", "path": "/a", "value": value}])
        value["x"].append(2)
        self.assertEqual(op.value, {"x": [1]})

    def test_patch_must_be_a_list(self) -> None:
        for bad in (None, "[]", b"[]", {"op": "add"}, 3):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_patch(bad)

    def test_malformed_operations_raise_with_index(self) -> None:
        bad_ops = (
            "add",
            None,
            {},
            {"path": "/a"},
            {"op": 1, "path": "/a"},
            {"op": "ADD", "path": "/a", "value": 1},
            {"op": "add\n", "path": "/a", "value": 1},
            {"op": "move", "path": "/a", "from": "/b"},
            {"op": "copy", "path": "/a", "from": "/b"},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "add", "path": "a", "value": 1},
            {"op": "add", "path": None, "value": 1},
            {"op": "add", "path": "/a~2", "value": 1},
            {"op": "remove", "path": "/a", "value": 1},
            {"op": "add", "path": "/a", "value": 1, "from": "/b"},
            {"op": "remove", "path": ""},
        )
        for raw in bad_ops:
            with self.subTest(raw=raw), self.assertRaises(JsonPatchError) as ctx:
                parse_patch([{"op": "test", "path": "", "value": None}, raw])
            self.assertEqual(ctx.exception.index, 1)
            self.assertTrue(str(ctx.exception).startswith("operation 1: "))

    def test_non_json_values_raise(self) -> None:
        for bad in (
            float("nan"),
            float("inf"),
            -float("inf"),
            (1, 2),
            {1, 2},
            b"x",
            object(),
            {1: "x"},
            [1, [float("nan")]],
            {"a": {"b": (1,)}},
        ):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_patch([{"op": "add", "path": "/a", "value": bad}])


class TestApplyPatchHappyPaths(unittest.TestCase):
    def test_add_to_object_and_replace_existing_member(self) -> None:
        result = apply_patch(DOC, [{"op": "add", "path": "/meta/env", "value": "prod"}])
        self.assertEqual(result["meta"], {"owner": "ops", "count": 2, "env": "prod"})
        result = apply_patch(DOC, [{"op": "add", "path": "/name", "value": "svc"}])
        self.assertEqual(result["name"], "svc")
        self.assertEqual(list(result), ["name", "tags", "meta"])

    def test_add_to_array_positions(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "add", "path": "/0", "value": 0}]), [0, 1, 2])
        self.assertEqual(apply_patch([1, 2], [{"op": "add", "path": "/1", "value": 9}]), [1, 9, 2])
        self.assertEqual(apply_patch([1, 2], [{"op": "add", "path": "/2", "value": 3}]), [1, 2, 3])
        self.assertEqual(apply_patch([1, 2], [{"op": "add", "path": "/-", "value": 3}]), [1, 2, 3])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": "x"}]), ["x"])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/-", "value": "x"}]), ["x"])

    def test_remove(self) -> None:
        result = apply_patch(DOC, [{"op": "remove", "path": "/tags/0"}, {"op": "remove", "path": "/meta/count"}])
        self.assertEqual(result, {"name": "app", "tags": ["b", "c"], "meta": {"owner": "ops"}})
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/2"}]), [1, 2])

    def test_replace(self) -> None:
        result = apply_patch(DOC, [{"op": "replace", "path": "/tags/2", "value": {"k": [1]}}])
        self.assertEqual(result["tags"], ["a", "b", {"k": [1]}])
        result = apply_patch(DOC, [{"op": "replace", "path": "/meta/owner", "value": None}])
        self.assertIsNone(result["meta"]["owner"])

    def test_root_operations(self) -> None:
        self.assertEqual(apply_patch(DOC, [{"op": "replace", "path": "", "value": [1]}]), [1])
        self.assertEqual(apply_patch(DOC, [{"op": "add", "path": "", "value": "x"}]), "x")
        self.assertEqual(apply_patch(5, [{"op": "test", "path": "", "value": 5.0}]), 5)

    def test_escaped_and_empty_keys(self) -> None:
        doc = {"a/b": 1, "m~n": 2, "": 3}
        patch = [
            {"op": "replace", "path": "/a~1b", "value": 10},
            {"op": "remove", "path": "/m~0n"},
            {"op": "test", "path": "/", "value": 3},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a/b": 10, "": 3})

    def test_empty_patch_returns_equal_copy(self) -> None:
        result = apply_patch(DOC, [])
        self.assertEqual(result, DOC)
        self.assertIsNot(result, DOC)
        self.assertEqual(apply_patch({}, []), {})

    def test_operations_apply_sequentially(self) -> None:
        patch = [
            {"op": "add", "path": "/list", "value": []},
            {"op": "add", "path": "/list/-", "value": 1},
            {"op": "add", "path": "/list/0", "value": 0},
            {"op": "test", "path": "/list", "value": [0, 1]},
            {"op": "remove", "path": "/list/1"},
        ]
        self.assertEqual(apply_patch({}, patch), {"list": [0]})

    def test_test_uses_json_equality(self) -> None:
        doc = {"n": 1, "f": True, "o": {"a": 1, "b": [1.0, None]}}
        for path, value in (("/n", 1.0), ("/f", True), ("/o", {"b": [1, None], "a": 1.0})):
            with self.subTest(path=path):
                self.assertEqual(apply_patch(doc, [{"op": "test", "path": path, "value": value}]), doc)
        for path, value in (("/n", True), ("/f", 1), ("/n", "1"), ("/o", {"a": 1}), ("/o/b", [1.0])):
            with self.subTest(path=path, value=value), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_does_not_mutate_input_or_alias_values(self) -> None:
        doc = copy.deepcopy(DOC)
        value = {"inner": [1]}
        patch = [{"op": "add", "path": "/new", "value": value}, {"op": "add", "path": "/again", "value": value}]
        result = apply_patch(doc, patch)
        self.assertEqual(doc, DOC)
        result["new"]["inner"].append(2)
        self.assertEqual(value, {"inner": [1]})
        self.assertEqual(result["again"], {"inner": [1]})

    def test_deterministic(self) -> None:
        patch = [{"op": "add", "path": "/z", "value": 1}, {"op": "add", "path": "/a", "value": 2}]
        first = apply_patch(DOC, patch)
        second = apply_patch(DOC, patch)
        self.assertEqual(first, second)
        self.assertEqual(list(first), ["name", "tags", "meta", "z", "a"])


class TestApplyPatchFailures(unittest.TestCase):
    def assert_fails_atomically(self, doc: object, patch: list[dict[str, object]], index: int) -> None:
        before = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, index)
        self.assertEqual(doc, before)

    def test_rollback_after_partial_success(self) -> None:
        doc = copy.deepcopy(DOC)
        patch = [
            {"op": "remove", "path": "/tags/0"},
            {"op": "replace", "path": "/name", "value": "changed"},
            {"op": "add", "path": "/meta/new", "value": 1},
            {"op": "test", "path": "/meta/owner", "value": "dev"},
        ]
        self.assert_fails_atomically(doc, patch, 3)

    def test_missing_targets(self) -> None:
        for op in (
            {"op": "remove", "path": "/missing"},
            {"op": "replace", "path": "/missing", "value": 1},
            {"op": "test", "path": "/missing", "value": 1},
            {"op": "add", "path": "/missing/child", "value": 1},
            {"op": "add", "path": "/meta/missing/child", "value": 1},
        ):
            with self.subTest(op=op):
                self.assert_fails_atomically(DOC, [op], 0)

    def test_array_index_bounds(self) -> None:
        for op in (
            {"op": "add", "path": "/tags/4", "value": "x"},
            {"op": "remove", "path": "/tags/3"},
            {"op": "replace", "path": "/tags/3", "value": "x"},
            {"op": "test", "path": "/tags/3", "value": "x"},
            {"op": "remove", "path": "/tags/-"},
            {"op": "replace", "path": "/tags/-", "value": "x"},
            {"op": "test", "path": "/tags/-", "value": "x"},
            {"op": "add", "path": "/tags/-/x", "value": "x"},
            {"op": "remove", "path": "/tags/9/x"},
        ):
            with self.subTest(op=op):
                self.assert_fails_atomically(DOC, [op], 0)
        self.assert_fails_atomically([], [{"op": "remove", "path": "/0"}], 0)

    def test_malformed_array_indices(self) -> None:
        for token in ("01", "00", "-1", "+1", "1.0", " 1", "1 ", "1\n", "", "a", "١", "1e1"):
            with self.subTest(token=token):
                self.assert_fails_atomically(DOC, [{"op": "add", "path": f"/tags/{token}", "value": 1}], 0)
                self.assert_fails_atomically(DOC, [{"op": "remove", "path": f"/tags/{token}"}], 0)

    def test_traversing_scalars(self) -> None:
        for op in (
            {"op": "add", "path": "/name/x", "value": 1},
            {"op": "remove", "path": "/name/0"},
            {"op": "test", "path": "/meta/count/x/y", "value": 1},
        ):
            with self.subTest(op=op):
                self.assert_fails_atomically(DOC, [op], 0)
        self.assert_fails_atomically(3, [{"op": "add", "path": "/a", "value": 1}], 0)

    def test_invalid_patch_leaves_document_untouched(self) -> None:
        patch = [{"op": "remove", "path": "/name"}, {"op": "move", "path": "/a", "from": "/b"}]
        self.assert_fails_atomically(DOC, patch, 1)

    def test_non_json_document_raises(self) -> None:
        for bad in ({"a": float("nan")}, {1: "x"}, (1, 2), {"a": {1, 2}}, object()):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError) as ctx:
                apply_patch(bad, [])
            self.assertIsNone(ctx.exception.index)

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])


if __name__ == "__main__":
    unittest.main()
