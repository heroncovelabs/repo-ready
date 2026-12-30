import copy
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30b_json_patch_123 import (
    OPERATIONS,
    JsonPatchError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), ())
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("/a/0/b"), ("a", "0", "b"))
        self.assertEqual(parse_pointer("//"), ("", ""))

    def test_unescapes_in_rfc_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ("a/b", "m~n"))
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_rejects_malformed(self) -> None:
        for pointer in ["a", "a/b", " /a", "/~", "/a~", "/~2", "/a~b/c"]:
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)

    def test_rejects_non_string(self) -> None:
        for pointer in [None, 1, ["a"], b"/a"]:
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)  # type: ignore[arg-type]


class TestPatchOperation(unittest.TestCase):
    def test_operations_constant(self) -> None:
        self.assertEqual(OPERATIONS, ("add", "remove", "replace", "test"))

    def test_frozen(self) -> None:
        operation = PatchOperation("add", "/a", 1)
        with self.assertRaises(FrozenInstanceError):
            operation.op = "remove"  # type: ignore[misc]

    def test_tokens(self) -> None:
        self.assertEqual(PatchOperation("remove", "/a~1b/0").tokens, ("a/b", "0"))

    def test_value_requirements(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation("add", "/a")
        with self.assertRaises(JsonPatchError):
            PatchOperation("remove", "/a", 1)
        with self.assertRaises(JsonPatchError):
            PatchOperation("remove", "")
        self.assertIsNone(PatchOperation("replace", "/a", None).value)

    def test_rejects_bad_op_path_and_value(self) -> None:
        for args in [
            ("move", "/a", 1),
            ("copy", "/a", 1),
            ("ADD", "/a", 1),
            ("add", "a", 1),
            ("add", "/a", float("nan")),
            ("add", "/a", float("inf")),
            ("add", "/a", {1: "x"}),
            ("add", "/a", (1, 2)),
            ("add", "/a", {"x": [set()]}),
        ]:
            with self.subTest(args=args):
                with self.assertRaises(JsonPatchError):
                    PatchOperation(*args)


class TestParsePatch(unittest.TestCase):
    def test_happy_path(self) -> None:
        operations = parse_patch(
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/b"},
                PatchOperation("test", "/c", "x"),
            ]
        )
        self.assertEqual(
            operations,
            [
                PatchOperation("add", "/a", 1),
                PatchOperation("remove", "/b"),
                PatchOperation("test", "/c", "x"),
            ],
        )

    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), [])

    def test_rejects_non_list(self) -> None:
        for patch in [None, {}, "[]", b"[]", 3]:
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError):
                    parse_patch(patch)

    def test_rejects_malformed_operations(self) -> None:
        cases = [
            "add",
            None,
            {},
            {"path": "/a", "value": 1},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": 1, "path": "/a", "value": 1},
            {"op": "add", "path": 1, "value": 1},
            {"op": "add", "path": "/a", "value": 1, "from": "/b"},
            {"op": "remove", "path": "/a", "value": 1},
            {"op": "move", "path": "/a", "from": "/b"},
            {"op": "replace", "path": "/a~2", "value": 1},
        ]
        for raw in cases:
            with self.subTest(raw=raw):
                with self.assertRaises(JsonPatchError):
                    parse_patch([raw])

    def test_error_names_operation_index(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, r"^operation 1: "):
            parse_patch([{"op": "test", "path": "", "value": 1}, {"op": "nope", "path": ""}])


class TestApplyPatch(unittest.TestCase):
    def test_empty_patch_returns_equal_copy(self) -> None:
        document = {"a": [1, 2]}
        result = apply_patch(document, [])
        self.assertEqual(result, document)
        self.assertIsNot(result, document)
        self.assertIsNot(result["a"], document["a"])

    def test_add_object_member_and_replace_existing(self) -> None:
        result = apply_patch(
            {"a": 1, "b": 2},
            [{"op": "add", "path": "/c", "value": 3}, {"op": "add", "path": "/a", "value": 9}],
        )
        self.assertEqual(result, {"a": 9, "b": 2, "c": 3})
        self.assertEqual(list(result), ["a", "b", "c"])

    def test_add_array_positions(self) -> None:
        patch = [
            {"op": "add", "path": "/0", "value": "first"},
            {"op": "add", "path": "/-", "value": "last"},
            {"op": "add", "path": "/4", "value": "end"},
            {"op": "add", "path": "/2", "value": "mid"},
        ]
        self.assertEqual(
            apply_patch(["x", "y"], patch), ["first", "x", "mid", "y", "last", "end"]
        )

    def test_add_to_empty_containers(self) -> None:
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": 1}]), [1])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/-", "value": 1}]), [1])
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/", "value": 1}]), {"": 1})

    def test_root_operations(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])
        self.assertEqual(apply_patch(1, [{"op": "replace", "path": "", "value": None}]), None)
        self.assertEqual(apply_patch("s", [{"op": "test", "path": "", "value": "s"}]), "s")

    def test_escaped_keys(self) -> None:
        result = apply_patch(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "remove", "path": "/m~0n"},
            ],
        )
        self.assertEqual(result, {"a/b": 10})

    def test_remove(self) -> None:
        self.assertEqual(
            apply_patch({"a": {"b": [1, 2, 3]}}, [{"op": "remove", "path": "/a/b/1"}]),
            {"a": {"b": [1, 3]}},
        )
        self.assertEqual(apply_patch({"a": 1}, [{"op": "remove", "path": "/a"}]), {})

    def test_replace(self) -> None:
        self.assertEqual(
            apply_patch({"a": [1, 2]}, [{"op": "replace", "path": "/a/1", "value": {"x": None}}]),
            {"a": [1, {"x": None}]},
        )

    def test_test_operation_json_equality(self) -> None:
        document = {"n": 1, "f": 2.0, "flag": True, "obj": {"x": 1, "y": [1, 2]}, "nil": None}
        passing = [
            ("/n", 1.0),
            ("/f", 2),
            ("/flag", True),
            ("/obj", {"y": [1.0, 2], "x": 1}),
            ("/nil", None),
        ]
        for path, value in passing:
            with self.subTest(path=path):
                apply_patch(document, [{"op": "test", "path": path, "value": value}])
        failing = [
            ("/n", True),
            ("/flag", 1),
            ("/nil", False),
            ("/n", "1"),
            ("/obj", {"x": 1}),
            ("/obj/y", [2, 1]),
            ("/obj/y", [1, 2, 3]),
        ]
        for path, value in failing:
            with self.subTest(path=path, value=value):
                with self.assertRaisesRegex(JsonPatchError, "test failed"):
                    apply_patch(document, [{"op": "test", "path": path, "value": value}])

    def test_input_document_and_values_not_mutated(self) -> None:
        document = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(document)
        value = {"inner": [1]}
        result = apply_patch(
            document,
            [
                {"op": "add", "path": "/a/-", "value": value},
                {"op": "remove", "path": "/b/c"},
            ],
        )
        self.assertEqual(document, snapshot)
        result["a"][2]["inner"].append(2)
        self.assertEqual(value, {"inner": [1]})

    def test_atomic_rollback_on_failure(self) -> None:
        document = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(document)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, r"^operation 2 \(test '/a'\)"):
            apply_patch(document, patch)
        self.assertEqual(document, snapshot)

    def test_operations_run_in_order(self) -> None:
        patch = [
            {"op": "add", "path": "/a", "value": 1},
            {"op": "test", "path": "/a", "value": 1},
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "test", "path": "/a", "value": 2},
            {"op": "remove", "path": "/a"},
        ]
        self.assertEqual(apply_patch({}, patch), {})

    def test_array_index_boundaries(self) -> None:
        array = [0, 1, 2]
        self.assertEqual(apply_patch(array, [{"op": "remove", "path": "/2"}]), [0, 1])
        self.assertEqual(
            apply_patch(array, [{"op": "add", "path": "/3", "value": 3}]), [0, 1, 2, 3]
        )
        for raw in [
            {"op": "add", "path": "/4", "value": 9},
            {"op": "remove", "path": "/3"},
            {"op": "replace", "path": "/3", "value": 9},
            {"op": "test", "path": "/3", "value": 9},
            {"op": "remove", "path": "/-"},
            {"op": "replace", "path": "/-", "value": 9},
            {"op": "test", "path": "/-", "value": 9},
        ]:
            with self.subTest(raw=raw):
                with self.assertRaises(JsonPatchError):
                    apply_patch(array, [raw])

    def test_rejects_malformed_array_indices(self) -> None:
        for token in ["01", "00", "-1", "+1", " 1", "1 ", "1\n", "1.0", "a", "", "１"]:
            with self.subTest(token=token):
                with self.assertRaisesRegex(JsonPatchError, "invalid array index"):
                    apply_patch([0, 1, 2], [{"op": "replace", "path": f"/{token}", "value": 9}])

    def test_missing_targets(self) -> None:
        document = {"a": {"b": 1}, "s": "text", "n": 5}
        for raw in [
            {"op": "remove", "path": "/missing"},
            {"op": "replace", "path": "/missing", "value": 1},
            {"op": "test", "path": "/missing", "value": 1},
            {"op": "add", "path": "/missing/child", "value": 1},
            {"op": "add", "path": "/s/0", "value": 1},
            {"op": "add", "path": "/n/x", "value": 1},
            {"op": "test", "path": "/a/b/c", "value": 1},
        ]:
            with self.subTest(raw=raw):
                with self.assertRaises(JsonPatchError):
                    apply_patch(document, [raw])

    def test_rejects_non_json_document(self) -> None:
        for document in [{1: "a"}, (1, 2), {"a": float("nan")}, [object()], {"a": {"b": {2}}}]:
            with self.subTest(document=document):
                with self.assertRaises(JsonPatchError):
                    apply_patch(document, [])

    def test_rejects_malformed_patch_before_applying(self) -> None:
        document = {"a": 1}
        with self.assertRaisesRegex(JsonPatchError, r"^operation 1: "):
            apply_patch(document, [{"op": "remove", "path": "/a"}, {"op": "add", "path": "/b"}])
        self.assertEqual(document, {"a": 1})

    def test_is_deterministic(self) -> None:
        document = {"z": 1, "a": [3, 1, 2]}
        patch = [
            {"op": "add", "path": "/m", "value": {"k": 1}},
            {"op": "add", "path": "/a/1", "value": 0},
        ]
        results = [apply_patch(document, patch) for _ in range(3)]
        self.assertEqual(results[0], {"z": 1, "a": [3, 0, 1, 2], "m": {"k": 1}})
        self.assertTrue(all(list(r) == ["z", "a", "m"] for r in results))
        self.assertTrue(all(r == results[0] for r in results))


if __name__ == "__main__":
    unittest.main()
