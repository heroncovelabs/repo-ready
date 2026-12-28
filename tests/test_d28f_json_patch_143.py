import copy
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_json_patch_143 import (
    OPERATIONS,
    PatchError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_root_and_simple_paths(self) -> None:
        self.assertEqual(parse_pointer(""), ())
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("/a/0/b"), ("a", "0", "b"))

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/c~0d/~01"), ("a/b", "c~d", "~1"))

    def test_rejects_malformed_pointers(self) -> None:
        for path in ("a", "/a~", "/a~2", 5, None):
            with self.subTest(path=path), self.assertRaises(PatchError):
                parse_pointer(path)  # type: ignore[arg-type]


class TestParsePatch(unittest.TestCase):
    def test_returns_frozen_operations_in_order(self) -> None:
        patch = parse_patch(
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/b"},
                {"op": "replace", "path": "/c", "value": None},
                {"op": "test", "path": "", "value": {}},
            ]
        )
        self.assertEqual([p.op for p in patch], list(OPERATIONS))
        self.assertEqual(patch[0], PatchOperation("add", "/a", 1))
        self.assertEqual(patch[0].tokens, ("a",))
        with self.assertRaises(FrozenInstanceError):
            patch[0].op = "remove"  # type: ignore[misc]

    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_rejects_non_sequence_patch(self) -> None:
        for patch in ({"op": "add"}, "add", b"add", 3, None):
            with self.subTest(patch=patch), self.assertRaises(PatchError):
                parse_patch(patch)  # type: ignore[arg-type]

    def test_rejects_malformed_operations(self) -> None:
        cases = [
            ["add"],
            [{"path": "/a", "value": 1}],
            [{"op": "move", "path": "/a", "from": "/b"}],
            [{"op": "ADD", "path": "/a", "value": 1}],
            [{"op": "add", "value": 1}],
            [{"op": "add", "path": "/a"}],
            [{"op": "remove", "path": "/a", "value": 1}],
            [{"op": "add", "path": "/a", "value": 1, "extra": True}],
            [{"op": "add", "path": "a", "value": 1}],
            [{"op": "add", "path": 1, "value": 1}],
            [{"op": "remove", "path": ""}],
            [{"op": "add", "path": "/a", "value": {1: "x"}}],
            [{"op": "add", "path": "/a", "value": float("nan")}],
            [{"op": "add", "path": "/a", "value": (1, 2)}],
            [{"op": "add", "path": "/a", "value": {"s": {1, 2}}}],
        ]
        for patch in cases:
            with self.subTest(patch=patch), self.assertRaises(PatchError) as ctx:
                parse_patch(patch)
            self.assertEqual(ctx.exception.index, 0)

    def test_error_reports_operation_index(self) -> None:
        with self.assertRaises(PatchError) as ctx:
            parse_patch([{"op": "test", "path": "", "value": 1}, {"op": "nope", "path": ""}])
        self.assertEqual(ctx.exception.index, 1)
        self.assertIn("operation 1", str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)


class TestApplyPatchHappyPaths(unittest.TestCase):
    def test_add_to_object_and_overwrite(self) -> None:
        doc = {"a": 1}
        result = apply_patch(
            doc,
            [{"op": "add", "path": "/b", "value": [1]}, {"op": "add", "path": "/a", "value": 2}],
        )
        self.assertEqual(result, {"a": 2, "b": [1]})

    def test_add_to_array_positions(self) -> None:
        result = apply_patch(
            {"xs": [1, 2]},
            [
                {"op": "add", "path": "/xs/0", "value": 0},
                {"op": "add", "path": "/xs/3", "value": 3},
                {"op": "add", "path": "/xs/-", "value": 4},
            ],
        )
        self.assertEqual(result, {"xs": [0, 1, 2, 3, 4]})

    def test_add_to_empty_array_and_object(self) -> None:
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": "x"}]), ["x"])
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/", "value": 1}]), {"": 1})

    def test_remove_from_object_and_array(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2, 3]},
            [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}],
        )
        self.assertEqual(result, {"b": [1, 3]})

    def test_replace_values(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "c": [1, 2]},
            [
                {"op": "replace", "path": "/a/b", "value": None},
                {"op": "replace", "path": "/c/1", "value": {"d": True}},
            ],
        )
        self.assertEqual(result, {"a": {"b": None}, "c": [1, {"d": True}]})

    def test_root_add_replace_and_test(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])
        self.assertEqual(apply_patch(1, [{"op": "replace", "path": "", "value": "x"}]), "x")
        doc = {"a": 1}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "", "value": {"a": 1}}]), doc)

    def test_escaped_keys(self) -> None:
        result = apply_patch(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "remove", "path": "/m~0n"},
            ],
        )
        self.assertEqual(result, {"a/b": 10})

    def test_test_passes_with_json_equality(self) -> None:
        doc = {"n": 1, "f": 2.0, "xs": [1, {"k": "v"}], "s": "x", "z": None}
        patch = [
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/f", "value": 2},
            {"op": "test", "path": "/xs", "value": [1, {"k": "v"}]},
            {"op": "test", "path": "/xs/1/k", "value": "v"},
            {"op": "test", "path": "/z", "value": None},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_empty_patch_returns_equal_copy(self) -> None:
        doc = {"a": [1, 2]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])

    def test_accepts_generator_of_operations(self) -> None:
        ops = ({"op": "add", "path": f"/{i}", "value": i} for i in range(3))
        self.assertEqual(apply_patch([], ops), [0, 1, 2])

    def test_values_are_copied_not_aliased(self) -> None:
        value = {"inner": [1]}
        result = apply_patch(
            {},
            [
                {"op": "add", "path": "/a", "value": value},
                {"op": "add", "path": "/b", "value": value},
            ],
        )
        result["a"]["inner"].append(2)
        self.assertEqual(value, {"inner": [1]})
        self.assertEqual(result["b"], {"inner": [1]})

    def test_deterministic_output(self) -> None:
        patch = [
            {"op": "add", "path": "/z", "value": 1},
            {"op": "add", "path": "/a", "value": 2},
        ]
        first = apply_patch({"m": 0}, patch)
        second = apply_patch({"m": 0}, patch)
        self.assertEqual(list(first), ["m", "z", "a"])
        self.assertEqual(list(first), list(second))


class TestApplyPatchFailures(unittest.TestCase):
    def assert_fails(self, doc: object, patch: list, index: int = 0) -> None:
        before = copy.deepcopy(doc)
        with self.assertRaises(PatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, index)
        self.assertEqual(doc, before)

    def test_missing_targets(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "remove", "path": "/b"}])
        self.assert_fails({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])
        self.assert_fails({"a": 1}, [{"op": "test", "path": "/b", "value": 1}])
        self.assert_fails({"a": 1}, [{"op": "add", "path": "/x/y", "value": 1}])
        self.assert_fails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_array_index_boundaries(self) -> None:
        doc = {"xs": [1, 2]}
        self.assert_fails(doc, [{"op": "add", "path": "/xs/3", "value": 0}])
        self.assert_fails(doc, [{"op": "remove", "path": "/xs/2"}])
        self.assert_fails(doc, [{"op": "replace", "path": "/xs/2", "value": 0}])
        self.assert_fails(doc, [{"op": "remove", "path": "/xs/-"}])
        self.assert_fails(doc, [{"op": "test", "path": "/xs/-", "value": 0}])
        self.assert_fails([], [{"op": "remove", "path": "/0"}])
        self.assert_fails(doc, [{"op": "test", "path": "/xs/5/a", "value": 0}])

    def test_invalid_array_indices(self) -> None:
        for token in ("01", "-1", "1.0", "a", "", " 1", "١"):
            with self.subTest(token=token):
                self.assert_fails([1, 2], [{"op": "replace", "path": f"/{token}", "value": 0}])

    def test_test_failures_use_strict_json_types(self) -> None:
        doc = {"t": True, "n": 1, "s": "1", "xs": [1, 2], "o": {"a": 1}}
        cases = [
            ("/t", 1),
            ("/n", True),
            ("/n", "1"),
            ("/s", 1),
            ("/xs", [2, 1]),
            ("/xs", [1]),
            ("/o", {"a": 1, "b": 2}),
            ("/o", {"a": True}),
            ("/n", None),
        ]
        for path, value in cases:
            with self.subTest(path=path, value=value):
                self.assert_fails(doc, [{"op": "test", "path": path, "value": value}])

    def test_atomic_rollback_after_partial_success(self) -> None:
        doc = {"a": 1, "xs": [1, 2]}
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/xs/-", "value": 3},
            {"op": "remove", "path": "/xs/0"},
            {"op": "test", "path": "/a", "value": 1},
        ]
        self.assert_fails(doc, patch, index=3)
        self.assertEqual(doc, {"a": 1, "xs": [1, 2]})

    def test_malformed_patch_rejected_before_any_change(self) -> None:
        self.assert_fails(
            {"a": 1},
            [{"op": "remove", "path": "/a"}, {"op": "copy", "path": "/b", "from": "/a"}],
            index=1,
        )

    def test_rejects_non_json_document(self) -> None:
        for doc in ({1: "a"}, {"a": object()}, (1, 2), float("inf")):
            with self.subTest(doc=doc), self.assertRaises(PatchError) as ctx:
                apply_patch(doc, [])
            self.assertIsNone(ctx.exception.index)


if __name__ == "__main__":
    unittest.main()
