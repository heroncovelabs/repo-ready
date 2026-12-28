import copy
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_json_patch_183 import (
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
        self.assertEqual(parse_pointer("/a/0/b"), ("a", "0", "b"))

    def test_unescapes_tokens_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ("a/b", "m~n", "~1"))

    def test_invalid_pointers_raise(self) -> None:
        for bad in ("a", "a/b", "/a~", "/a~2", 3, None):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)  # type: ignore[arg-type]


class TestParsePatch(unittest.TestCase):
    def test_parses_all_supported_ops(self) -> None:
        ops = parse_patch(
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/b"},
                {"op": "replace", "path": "/c", "value": None},
                {"op": "test", "path": "/d", "value": [1]},
            ]
        )
        self.assertEqual(
            ops,
            (
                PatchOperation("add", "/a", 1),
                PatchOperation("remove", "/b"),
                PatchOperation("replace", "/c", None),
                PatchOperation("test", "/d", [1]),
            ),
        )

    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_accepts_generator_and_operation_objects(self) -> None:
        source = (r for r in [PatchOperation("remove", "/x"), {"op": "add", "path": "/y", "value": 2}])
        self.assertEqual(parse_patch(source), (PatchOperation("remove", "/x"), PatchOperation("add", "/y", 2)))

    def test_patch_must_be_a_sequence(self) -> None:
        for bad in ({"op": "add", "path": "", "value": 1}, "[]", b"[]", 5, None):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_patch(bad)  # type: ignore[arg-type]

    def test_malformed_records_raise(self) -> None:
        cases = [
            ["not-an-object"],
            [{"path": "/a", "value": 1}],
            [{"op": "add", "value": 1}],
            [{"op": "add", "path": "/a"}],
            [{"op": "test", "path": "/a"}],
            [{"op": "replace", "path": "/a"}],
            [{"op": "remove", "path": "/a", "value": 1}],
            [{"op": "move", "path": "/a", "from": "/b"}],
            [{"op": "copy", "path": "/a"}],
            [{"op": 1, "path": "/a"}],
            [{"op": "add", "path": "a", "value": 1}],
            [{"op": "add", "path": 7, "value": 1}],
            [{"op": "add", "path": "/a", "value": 1, "extra": True}],
            [{"op": "add", "path": "/a", "value": {1: "x"}}],
            [{"op": "add", "path": "/a", "value": float("nan")}],
            [{"op": "add", "path": "/a", "value": float("inf")}],
            [{"op": "add", "path": "/a", "value": (1, 2)}],
            [{"op": "add", "path": "/a", "value": {"s": {1, 2}}}],
        ]
        for patch in cases:
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                parse_patch(patch)

    def test_error_reports_operation_index(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, r"operation 1 "):
            parse_patch([{"op": "remove", "path": "/a"}, {"op": "remove"}])

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_patch([{"op": "nope", "path": ""}])


class TestPatchOperation(unittest.TestCase):
    def test_is_frozen(self) -> None:
        op = PatchOperation("add", "/a", 1)
        with self.assertRaises(FrozenInstanceError):
            op.path = "/b"  # type: ignore[misc]

    def test_validates_on_construction(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation("move", "/a")
        with self.assertRaises(JsonPatchError):
            PatchOperation("add", "no-slash", 1)
        with self.assertRaises(JsonPatchError):
            PatchOperation("remove", "/a", value=3)


class TestApplyAdd(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": [3]}]), {"a": [3]})

    def test_add_array_boundaries(self) -> None:
        doc = {"xs": [1, 2]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/xs/0", "value": 0}]), {"xs": [0, 1, 2]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/xs/2", "value": 3}]), {"xs": [1, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/xs/-", "value": 3}]), {"xs": [1, 2, 3]})
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": "a"}]), ["a"])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/-", "value": "a"}]), ["a"])

    def test_add_array_index_out_of_range(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "add", "path": "/3", "value": 0}])

    def test_add_whole_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_with_escaped_and_empty_keys(self) -> None:
        patch = [
            {"op": "add", "path": "/a~1b", "value": 1},
            {"op": "add", "path": "/m~0n", "value": 2},
            {"op": "add", "path": "/", "value": 3},
        ]
        self.assertEqual(apply_patch({}, patch), {"a/b": 1, "m~n": 2, "": 3})

    def test_add_requires_existing_parent(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/missing/child", "value": 1}])

    def test_add_into_scalar_raises(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 5}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_added_value_is_copied(self) -> None:
        value = {"nested": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})


class TestApplyRemove(unittest.TestCase):
    def test_remove_member_and_element(self) -> None:
        doc = {"a": 1, "b": [1, 2, 3]}
        patch = [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}]
        self.assertEqual(apply_patch(doc, patch), {"b": [1, 3]})

    def test_remove_last_element(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "remove", "path": "/1"}]), [1])

    def test_remove_failures(self) -> None:
        cases = [
            ({"a": 1}, "/b"),
            ([1, 2], "/2"),
            ([1, 2], "/-"),
            ([1, 2], "/01"),
            ([1, 2], "/-1"),
            ([1, 2], "/x"),
            ([1, 2], "/١"),
            ({"a": 1}, ""),
        ]
        for doc, path in cases:
            with self.subTest(path=path), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "remove", "path": path}])


class TestApplyReplace(unittest.TestCase):
    def test_replace_member_element_and_root(self) -> None:
        doc = {"a": 1, "b": [1, 2]}
        patch = [
            {"op": "replace", "path": "/a", "value": "x"},
            {"op": "replace", "path": "/b/0", "value": None},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": "x", "b": [None, 2]})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": 7}]), 7)

    def test_replace_requires_existing_target(self) -> None:
        for doc, path in (({"a": 1}, "/b"), ([1], "/1"), ([1], "/-")):
            with self.subTest(path=path), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "replace", "path": path, "value": 0}])


class TestApplyTest(unittest.TestCase):
    def test_matching_values_pass(self) -> None:
        doc = {"a": {"b": [1, 2.0, "s", None, True]}, "n": 1}
        patch = [
            {"op": "test", "path": "/a/b", "value": [1, 2, "s", None, True]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "", "value": copy.deepcopy(doc)},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_mismatches_fail(self) -> None:
        cases = [
            ({"a": 1}, "/a", 2),
            ({"a": 1}, "/a", True),
            ({"a": True}, "/a", 1),
            ({"a": 0}, "/a", False),
            ({"a": "1"}, "/a", 1),
            ({"a": [1, 2]}, "/a", [2, 1]),
            ({"a": [1]}, "/a", [1, 1]),
            ({"a": {"x": 1}}, "/a", {"x": 1, "y": 2}),
            ({"a": None}, "/a", 0),
            ({"a": {}}, "/a", []),
            ({"a": 1}, "/missing", 1),
        ]
        for doc, path, value in cases:
            with self.subTest(doc=doc, value=value), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])


class TestAtomicity(unittest.TestCase):
    def test_input_is_never_mutated(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        result = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 3}, {"op": "remove", "path": "/b/c"}])
        self.assertEqual(result, {"a": [1, 2, 3], "b": {}})
        self.assertEqual(doc, snapshot)

    def test_failure_rolls_back_all_operations(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "replace", "path": "/b/c", "value": 9},
            {"op": "test", "path": "/b/c", "value": 1},
        ]
        with self.assertRaisesRegex(JsonPatchError, r"operation 2 \(test '/b/c'\) failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_malformed_later_record_applies_nothing(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}])
        self.assertEqual(doc, {"a": 1})


class TestApplyGeneral(unittest.TestCase):
    def test_empty_patch_returns_equal_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)

    def test_scalar_and_empty_documents(self) -> None:
        self.assertEqual(apply_patch({}, []), {})
        self.assertEqual(apply_patch(None, [{"op": "test", "path": "", "value": None}]), None)
        self.assertEqual(apply_patch("x", [{"op": "replace", "path": "", "value": "y"}]), "y")

    def test_operations_apply_in_order(self) -> None:
        patch = [
            {"op": "add", "path": "/xs", "value": []},
            {"op": "add", "path": "/xs/-", "value": "a"},
            {"op": "add", "path": "/xs/0", "value": "b"},
            {"op": "replace", "path": "/xs/1", "value": "c"},
            {"op": "test", "path": "/xs", "value": ["b", "c"]},
        ]
        self.assertEqual(apply_patch({}, patch), {"xs": ["b", "c"]})

    def test_deterministic(self) -> None:
        doc = {"z": 1, "a": {"m": [3, 2, 1]}}
        patch = [{"op": "add", "path": "/a/m/1", "value": 9}, {"op": "remove", "path": "/z"}]
        first = apply_patch(doc, patch)
        second = apply_patch(doc, patch)
        self.assertEqual(first, second)
        self.assertEqual(list(first), ["a"])
        self.assertEqual(first["a"]["m"], [3, 9, 2, 1])

    def test_rejects_non_json_documents(self) -> None:
        for bad in ({1: "a"}, {"a": object()}, (1, 2), float("nan")):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                apply_patch(bad, [])

    def test_accepts_patch_operation_objects(self) -> None:
        result = apply_patch({"a": 1}, [PatchOperation("replace", "/a", 2), PatchOperation("test", "/a", 2)])
        self.assertEqual(result, {"a": 2})


if __name__ == "__main__":
    unittest.main()
