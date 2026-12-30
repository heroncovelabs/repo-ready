import copy
import unittest

from repo_ready.d30a_json_patch_233 import (
    OPERATIONS,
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
        self.assertEqual(parse_pointer("/a//b/"), ("a", "", "b", ""))

    def test_escapes_decode_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ("a/b", "m~n"))
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a", "a/b", " /a", "/~", "/~2", "/a~", "/~a", None, 0, b"/a"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)


class TestParsePatch(unittest.TestCase):
    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())
        self.assertEqual(parse_patch(()), ())

    def test_returns_operations_in_order(self) -> None:
        ops = parse_patch(
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/b~1c"},
                {"op": "replace", "path": "", "value": None},
                {"op": "test", "path": "/x", "value": [1]},
            ]
        )
        self.assertEqual(
            ops,
            (
                PatchOperation("add", "/a", ("a",), 1),
                PatchOperation("remove", "/b~1c", ("b/c",), None),
                PatchOperation("replace", "", (), None),
                PatchOperation("test", "/x", ("x",), [1]),
            ),
        )
        self.assertEqual(OPERATIONS, ("add", "remove", "replace", "test"))

    def test_rejects_non_list_patch(self) -> None:
        for patch in (None, {}, "[]", {"op": "add"}, 3):
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError):
                    parse_patch(patch)

    def test_rejects_malformed_operations(self) -> None:
        bad = [
            "add",
            None,
            ["op", "add"],
            {},
            {"path": "/a", "value": 1},
            {"op": "move", "path": "/a", "from": "/b"},
            {"op": "copy", "path": "/a", "from": "/b"},
            {"op": "ADD", "path": "/a", "value": 1},
            {"op": 1, "path": "/a", "value": 1},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "remove", "path": "/a", "value": 1},
            {"op": "add", "path": "/a", "value": 1, "extra": True},
            {"op": "add", "path": "a", "value": 1},
            {"op": "add", "path": None, "value": 1},
            {"op": "add", "path": "/~2", "value": 1},
            {"op": "add", "path": "/a", "value": float("nan")},
            {"op": "add", "path": "/a", "value": float("inf")},
            {"op": "add", "path": "/a", "value": {1: "x"}},
            {"op": "add", "path": "/a", "value": {1, 2}},
            {"op": "add", "path": "/a", "value": (1, 2)},
            {"op": "add", "path": "/a", "value": b"x"},
        ]
        for raw in bad:
            with self.subTest(raw=raw):
                with self.assertRaises(JsonPatchError):
                    parse_patch([raw])

    def test_error_names_the_failing_operation(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, r"operation 1"):
            parse_patch([{"op": "test", "path": "", "value": 1}, {"op": "nope", "path": ""}])

    def test_rejects_cyclic_value(self) -> None:
        cyclic: list = []
        cyclic.append(cyclic)
        with self.assertRaisesRegex(JsonPatchError, "cyclic"):
            parse_patch([{"op": "add", "path": "/a", "value": cyclic}])

    def test_shared_non_cyclic_value_is_allowed(self) -> None:
        shared = [1]
        ops = parse_patch([{"op": "add", "path": "/a", "value": [shared, shared]}])
        self.assertEqual(ops[0].value, [[1], [1]])


class TestAdd(unittest.TestCase):
    def test_add_object_member_appends_in_order(self) -> None:
        result = apply_patch({"b": 1}, [{"op": "add", "path": "/a", "value": 2}])
        self.assertEqual(list(result.items()), [("b", 1), ("a", 2)])

    def test_add_existing_member_replaces(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_array_insert_boundaries(self) -> None:
        doc = [1, 2]
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/0", "value": 0}]), [0, 1, 2])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/1", "value": 9}]), [1, 9, 2])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/2", "value": 3}]), [1, 2, 3])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/-", "value": 3}]), [1, 2, 3])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": "x"}]), ["x"])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/-", "value": "x"}]), ["x"])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_empty_and_escaped_keys(self) -> None:
        result = apply_patch(
            {},
            [
                {"op": "add", "path": "/", "value": "empty"},
                {"op": "add", "path": "/a~1b", "value": "slash"},
                {"op": "add", "path": "/c~0d", "value": "tilde"},
            ],
        )
        self.assertEqual(result, {"": "empty", "a/b": "slash", "c~d": "tilde"})

    def test_add_nested(self) -> None:
        doc = {"a": {"b": [{"c": 1}]}}
        result = apply_patch(doc, [{"op": "add", "path": "/a/b/0/d", "value": 2}])
        self.assertEqual(result, {"a": {"b": [{"c": 1, "d": 2}]}})

    def test_add_value_is_copied(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        value["x"].append(2)
        self.assertEqual(result, {"v": {"x": [1]}})

    def test_add_errors(self) -> None:
        cases = [
            ([1, 2], "/3"),
            ([1, 2], "/01"),
            ([1, 2], "/-1"),
            ([1, 2], "/+1"),
            ([1, 2], "/1.0"),
            ([1, 2], "/ 1"),
            ([1, 2], "/1\n"),
            ([1, 2], "/x"),
            ([1, 2], "/"),
            ({}, "/missing/child"),
            ({"a": 1}, "/a/b"),
            ({"a": "str"}, "/a/0"),
            ([[1]], "/-/0"),
        ]
        for doc, path in cases:
            with self.subTest(doc=doc, path=path):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "add", "path": path, "value": 0}])


class TestRemove(unittest.TestCase):
    def test_remove_member_and_elements(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/0"}]), [2, 3])
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/2"}]), [1, 2])

    def test_remove_errors(self) -> None:
        cases = [
            ({"a": 1}, "/b"),
            ({"a": 1}, ""),
            ([1, 2], "/2"),
            ([1, 2], "/-"),
            ([], "/0"),
            ([1, 2], "/01"),
            ({"a": [1]}, "/a/1"),
            ({"a": 1}, "/a/b"),
        ]
        for doc, path in cases:
            with self.subTest(doc=doc, path=path):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "remove", "path": path}])


class TestReplace(unittest.TestCase):
    def test_replace_member_element_and_root(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": None}]), {"a": None}
        )
        self.assertEqual(
            apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 3}]), [1, 3]
        )
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_replace_keeps_member_position(self) -> None:
        result = apply_patch({"a": 1, "b": 2}, [{"op": "replace", "path": "/a", "value": 3}])
        self.assertEqual(list(result), ["a", "b"])

    def test_replace_errors(self) -> None:
        cases = [({"a": 1}, "/b"), ([1], "/1"), ([1], "/-"), ([1], "/00"), (1, "/a")]
        for doc, path in cases:
            with self.subTest(doc=doc, path=path):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "replace", "path": path, "value": 0}])


class TestTest(unittest.TestCase):
    def test_matching_values_pass(self) -> None:
        doc = {"n": 1, "f": 1.5, "s": "x", "l": [1, {"k": None}], "o": {"a": 1, "b": 2}, "t": True}
        patch = [
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/f", "value": 1.5},
            {"op": "test", "path": "/s", "value": "x"},
            {"op": "test", "path": "/l", "value": [1, {"k": None}]},
            {"op": "test", "path": "/o", "value": {"b": 2, "a": 1}},
            {"op": "test", "path": "/t", "value": True},
            {"op": "test", "path": "/l/1/k", "value": None},
            {"op": "test", "path": "", "value": copy.deepcopy(doc)},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_mismatches_fail(self) -> None:
        cases = [
            (1, True),
            (0, False),
            (True, 1),
            (None, False),
            ("1", 1),
            ([1, 2], [2, 1]),
            ([1], [1, 1]),
            ({"a": 1}, {"a": 1, "b": 2}),
            ({"a": 1}, {"a": True}),
            ([], {}),
        ]
        for actual, expected in cases:
            with self.subTest(actual=actual, expected=expected):
                with self.assertRaisesRegex(JsonPatchError, "test failed"):
                    apply_patch({"v": actual}, [{"op": "test", "path": "/v", "value": expected}])

    def test_missing_path_fails(self) -> None:
        for path in ("/missing", "/l/5", "/l/-"):
            with self.subTest(path=path):
                with self.assertRaises(JsonPatchError):
                    apply_patch({"l": [1]}, [{"op": "test", "path": path, "value": 1}])


class TestApplyPatch(unittest.TestCase):
    def test_empty_patch_returns_equal_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])

    def test_scalar_documents(self) -> None:
        self.assertIsNone(apply_patch(None, []))
        self.assertEqual(apply_patch("x", [{"op": "replace", "path": "", "value": "y"}]), "y")

    def test_operations_apply_sequentially(self) -> None:
        patch = [
            {"op": "add", "path": "/items", "value": []},
            {"op": "add", "path": "/items/-", "value": "a"},
            {"op": "add", "path": "/items/0", "value": "b"},
            {"op": "test", "path": "/items", "value": ["b", "a"]},
            {"op": "replace", "path": "/items/1", "value": "c"},
            {"op": "remove", "path": "/items/0"},
        ]
        self.assertEqual(apply_patch({}, patch), {"items": ["c"]})

    def test_input_is_never_mutated(self) -> None:
        doc = {"a": {"b": [1, 2]}, "c": 3}
        snapshot = copy.deepcopy(doc)
        apply_patch(doc, [{"op": "remove", "path": "/a/b/0"}, {"op": "add", "path": "/d", "value": 4}])
        self.assertEqual(doc, snapshot)

    def test_failure_rolls_back_all_operations(self) -> None:
        doc = {"a": {"b": [1, 2]}, "c": 3}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "remove", "path": "/a/b/0"},
            {"op": "replace", "path": "/c", "value": 30},
            {"op": "add", "path": "/new", "value": True},
            {"op": "test", "path": "/c", "value": 3},
        ]
        with self.assertRaisesRegex(JsonPatchError, r"operation 3: test failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_invalid_later_operation_rejected_before_applying(self) -> None:
        doc = {"a": 1}
        with self.assertRaisesRegex(JsonPatchError, "operation 1"):
            apply_patch(doc, [{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}])
        self.assertEqual(doc, {"a": 1})

    def test_rejects_invalid_documents(self) -> None:
        cyclic: dict = {}
        cyclic["self"] = cyclic
        for doc in ({1: "a"}, {"a": float("nan")}, (1, 2), {"a": {1, 2}}, object(), cyclic):
            with self.subTest(doc=doc):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [])

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(JsonPatchError, ValueError))

    def test_deterministic_results(self) -> None:
        doc = {"z": 1, "a": [3, 1, 2]}
        patch = [{"op": "add", "path": "/m", "value": {"y": 1, "b": 2}}]
        first = apply_patch(doc, patch)
        second = apply_patch(doc, patch)
        self.assertEqual(repr(first), repr(second))
        self.assertEqual(list(first), ["z", "a", "m"])
        self.assertEqual(list(first["m"]), ["y", "b"])


if __name__ == "__main__":
    unittest.main()
