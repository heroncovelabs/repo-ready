import copy
import unittest

from repo_ready.d28f_json_patch_153 import (
    JsonPatchError,
    PatchOperation,
    apply_patch,
    format_pointer,
    json_equal,
    parse_patch,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_root_and_simple_paths(self) -> None:
        self.assertEqual(parse_pointer(""), ())
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("/a/0/b"), ("a", "0", "b"))

    def test_escapes_are_decoded_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ("a/b", "m~n", "~1"))

    def test_round_trip(self) -> None:
        for pointer in ("", "/", "/a~1b", "/~0/x/0", "//"):
            self.assertEqual(format_pointer(parse_pointer(pointer)), pointer)

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "a/b", "/a~", "/a~2", "/~x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)
        with self.assertRaises(JsonPatchError):
            parse_pointer(None)  # type: ignore[arg-type]


class TestParsePatch(unittest.TestCase):
    def test_parses_operations_in_order(self) -> None:
        ops = parse_patch(
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/b"},
                {"op": "test", "path": "", "value": None},
            ]
        )
        self.assertEqual(
            ops,
            (
                PatchOperation("add", ("a",), 1),
                PatchOperation("remove", ("b",)),
                PatchOperation("test", (), None),
            ),
        )

    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_unknown_members_are_ignored(self) -> None:
        ops = parse_patch([{"op": "remove", "path": "/a", "value": 1, "extra": True}])
        self.assertEqual(ops, (PatchOperation("remove", ("a",)),))

    def test_rejects_non_list_patch(self) -> None:
        for raw in ({"op": "add"}, "add", b"[]", 3, None):
            with self.subTest(raw=raw):
                with self.assertRaises(JsonPatchError):
                    parse_patch(raw)  # type: ignore[arg-type]

    def test_rejects_malformed_operations(self) -> None:
        cases = [
            ["not an object"],
            [{"path": "/a"}],
            [{"op": 1, "path": "/a"}],
            [{"op": "move", "path": "/a", "from": "/b"}],
            [{"op": "add", "value": 1}],
            [{"op": "add", "path": "a", "value": 1}],
            [{"op": "add", "path": 5, "value": 1}],
            [{"op": "add", "path": "/a"}],
            [{"op": "replace", "path": "/a"}],
            [{"op": "test", "path": "/a"}],
            [{"op": "add", "path": "/a", "value": {1: "x"}}],
            [{"op": "add", "path": "/a", "value": float("nan")}],
            [{"op": "add", "path": "/a", "value": (1, 2)}],
            [{"op": "add", "path": "/a", "value": {1, 2}}],
        ]
        for raw in cases:
            with self.subTest(raw=raw):
                with self.assertRaises(JsonPatchError):
                    parse_patch(raw)

    def test_error_names_operation_index(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, r"^operation 1: "):
            parse_patch([{"op": "remove", "path": "/a"}, {"op": "copy", "path": "/b"}])

    def test_dataclass_validation(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation("move", ("a",))
        with self.assertRaises(JsonPatchError):
            PatchOperation("remove", ("a",), 1)
        with self.assertRaises(JsonPatchError):
            PatchOperation("add", ("a",))
        with self.assertRaises(JsonPatchError):
            PatchOperation("add", (0,), 1)  # type: ignore[arg-type]


class TestAdd(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
            {"a": 1, "b": 2},
        )

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": [1]}]),
            {"a": [1]},
        )

    def test_add_to_array(self) -> None:
        doc = {"x": [1, 3]}
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/x/1", "value": 2}]), {"x": [1, 2, 3]}
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/x/0", "value": 0}]), {"x": [0, 1, 3]}
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/x/2", "value": 4}]), {"x": [1, 3, 4]}
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/x/-", "value": 4}]), {"x": [1, 3, 4]}
        )

    def test_add_to_empty_containers(self) -> None:
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": 1}]), [1])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/-", "value": 1}]), [1])
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/", "value": 1}]), {"": 1})

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_escaped_key(self) -> None:
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": True}]),
            {"a/b~c": True},
        )

    def test_add_errors(self) -> None:
        cases = [
            ({"a": 1}, "/missing/b"),
            ([1, 2], "/3"),
            ([1, 2], "/01"),
            ([1, 2], "/-1"),
            ([1, 2], "/x"),
            ({"a": 1}, "/a/b"),
            ({"a": "str"}, "/a/0"),
        ]
        for doc, path in cases:
            with self.subTest(path=path):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "add", "path": path, "value": 0}])

    def test_added_value_is_copied(self) -> None:
        value = {"nested": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})


class TestRemove(unittest.TestCase):
    def test_remove_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2}
        )

    def test_remove_array_elements(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/0"}]), [2, 3])
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/2"}]), [1, 2])

    def test_remove_errors(self) -> None:
        cases = [
            ({"a": 1}, "/b"),
            ([1], "/1"),
            ([1], "/-"),
            ([], "/0"),
            ({"a": 1}, ""),
            ({"a": 1}, "/a/b"),
        ]
        for doc, path in cases:
            with self.subTest(path=path):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "remove", "path": path}])


class TestReplace(unittest.TestCase):
    def test_replace_member_and_element(self) -> None:
        self.assertEqual(
            apply_patch(
                {"a": [1, 2], "b": "x"},
                [
                    {"op": "replace", "path": "/b", "value": None},
                    {"op": "replace", "path": "/a/1", "value": {"k": 0}},
                ],
            ),
            {"a": [1, {"k": 0}], "b": None},
        )

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_replace_errors(self) -> None:
        for doc, path in (({"a": 1}, "/b"), ([1], "/1"), ([1], "/-")):
            with self.subTest(path=path):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "replace", "path": path, "value": 0}])


class TestTest(unittest.TestCase):
    def test_passing_tests_leave_document_unchanged(self) -> None:
        doc = {"a": {"b": [1, "x", None]}, "c": 1.0}
        patch = [
            {"op": "test", "path": "/a/b/1", "value": "x"},
            {"op": "test", "path": "/a/b", "value": [1, "x", None]},
            {"op": "test", "path": "/c", "value": 1},
            {"op": "test", "path": "", "value": copy.deepcopy(doc)},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_failing_tests(self) -> None:
        cases = [
            ({"a": 1}, "/a", 2),
            ({"a": 1}, "/a", True),
            ({"a": 0}, "/a", False),
            ({"a": "1"}, "/a", 1),
            ({"a": [1, 2]}, "/a", [2, 1]),
            ({"a": None}, "/b", None),
        ]
        for doc, path, value in cases:
            with self.subTest(path=path, value=value):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "test", "path": path, "value": value}])


class TestJsonEqual(unittest.TestCase):
    def test_semantics(self) -> None:
        self.assertTrue(json_equal({"a": 1, "b": 2}, {"b": 2, "a": 1.0}))
        self.assertTrue(json_equal([True, None], [True, None]))
        self.assertFalse(json_equal(1, True))
        self.assertFalse(json_equal([1], [1, 1]))
        self.assertFalse(json_equal({"a": 1}, {"a": 1, "b": 1}))
        self.assertFalse(json_equal("a", ["a"]))


class TestAtomicity(unittest.TestCase):
    def test_failure_leaves_input_untouched(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, r"^operation 2 \(test\): "):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_success_does_not_mutate_input(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(result, {"a": [1, 2]})
        self.assertEqual(doc, {"a": [1]})

    def test_operations_apply_sequentially(self) -> None:
        patch = [
            {"op": "add", "path": "/list", "value": []},
            {"op": "add", "path": "/list/-", "value": "a"},
            {"op": "add", "path": "/list/0", "value": "b"},
            {"op": "replace", "path": "/list/1", "value": "c"},
            {"op": "test", "path": "/list", "value": ["b", "c"]},
            {"op": "remove", "path": "/old"},
        ]
        result = apply_patch({"old": 1}, patch)
        self.assertEqual(result, {"list": ["b", "c"]})
        self.assertEqual(list(result), ["list"])

    def test_deterministic_results(self) -> None:
        patch = [{"op": "add", "path": f"/k{i}", "value": i} for i in range(5)]
        first = apply_patch({}, patch)
        second = apply_patch({}, patch)
        self.assertEqual(first, second)
        self.assertEqual(list(first), ["k0", "k1", "k2", "k3", "k4"])

    def test_empty_patch_returns_equal_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)

    def test_accepts_parsed_operations(self) -> None:
        ops = parse_patch([{"op": "add", "path": "/a", "value": 1}])
        self.assertEqual(apply_patch({}, ops), {"a": 1})

    def test_rejects_non_json_document(self) -> None:
        for doc in ({1: "a"}, {"a": object()}, float("inf"), (1,)):
            with self.subTest(doc=doc):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [])


if __name__ == "__main__":
    unittest.main()
