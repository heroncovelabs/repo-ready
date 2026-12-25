import copy
import unittest

from repo_ready.json_patch_engine_d24e1_143 import (
    JsonPatchError,
    JsonPatchTestError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestJsonPointer(unittest.TestCase):
    def test_rfc6901_examples(self) -> None:
        document = {
            "foo": ["bar", "baz"],
            "": 0,
            "a/b": 1,
            "c%d": 2,
            "e^f": 3,
            "g|h": 4,
            "i\\j": 5,
            'k"l': 6,
            " ": 7,
            "m~n": 8,
        }
        original = copy.deepcopy(document)
        cases = {
            "": document,
            "/foo": ["bar", "baz"],
            "/foo/0": "bar",
            "/": 0,
            "/a~1b": 1,
            "/c%d": 2,
            "/e^f": 3,
            "/g|h": 4,
            "/i\\j": 5,
            '/k"l': 6,
            "/ ": 7,
            "/m~0n": 8,
        }
        for pointer, expected in cases.items():
            with self.subTest(pointer=pointer):
                self.assertEqual(resolve_pointer(document, pointer), expected)
        self.assertEqual(document, original)

    def test_unescaping(self) -> None:
        self.assertEqual(parse_pointer(""), ())
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("/a//b/"), ("a", "", "b", ""))
        self.assertEqual(parse_pointer("/~01/~10/~00"), ("~1", "/0", "~0"))

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a", "a/b", "#/a", "/~", "/a~", "/~2", "/~~0", None, 1, ["a"]):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_numeric_tokens_are_plain_object_members(self) -> None:
        self.assertEqual(resolve_pointer({"01": {"-": "x"}}, "/01/-"), "x")

    def test_rejects_unresolvable_pointers(self) -> None:
        document = {"list": [1, 2], "text": "abc", "none": None}
        for pointer in ("/missing", "/missing/x", "/text/0", "/none/x", "/list/2", "/list/-"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(document, pointer)

    def test_rejects_invalid_array_indices(self) -> None:
        for token in ("-1", "+1", "01", "00", "1.0", "1e0", " 1", "1\n", "", "x", "\u0661", "9" * 5000):
            with self.subTest(token=token[:10]), self.assertRaises(JsonPointerError):
                resolve_pointer([1, 2], f"/{token}")
        with self.assertRaises(JsonPointerError):
            resolve_pointer([], "/0")


class TestOperations(unittest.TestCase):
    def check(self, document, operation, expected) -> None:
        original = copy.deepcopy(document)
        self.assertEqual(apply_patch(document, [operation]), expected)
        self.assertEqual(document, original)

    def test_add(self) -> None:
        cases = [
            ({"a": 1}, "/b", {"a": 1, "b": 9}),
            ({"a": 1}, "/a", {"a": 9}),
            ({"a": {}}, "/a/x~1y", {"a": {"x/y": 9}}),
            ({"m~n": {}}, "/m~0n/~01", {"m~n": {"~1": 9}}),
            ([1, 2], "/0", [9, 1, 2]),
            ([1, 2], "/1", [1, 9, 2]),
            ([1, 2], "/2", [1, 2, 9]),
            ([1, 2], "/-", [1, 2, 9]),
            ([], "/0", [9]),
            ({"a": 1}, "", 9),
        ]
        for document, path, expected in cases:
            with self.subTest(document=document, path=path):
                self.check(document, {"op": "add", "path": path, "value": 9}, expected)

    def test_add_null_value(self) -> None:
        self.check({}, {"op": "add", "path": "/a", "value": None}, {"a": None})

    def test_unknown_members_are_ignored(self) -> None:
        self.check({}, {"op": "add", "path": "/a", "value": 1, "xyz": 2}, {"a": 1})

    def test_remove(self) -> None:
        self.check({"a": 1, "b": 2}, {"op": "remove", "path": "/a"}, {"b": 2})
        self.check({"a": [1, 2, 3]}, {"op": "remove", "path": "/a/1"}, {"a": [1, 3]})

    def test_replace(self) -> None:
        self.check({"a": 1}, {"op": "replace", "path": "/a", "value": [2]}, {"a": [2]})
        self.check([1, 2], {"op": "replace", "path": "/1", "value": 3}, [1, 3])
        self.check({"a": 1}, {"op": "replace", "path": "", "value": []}, [])

    def test_move(self) -> None:
        self.check(
            {"a": {"x": 1}, "b": {}}, {"op": "move", "from": "/a/x", "path": "/b/y"},
            {"a": {}, "b": {"y": 1}},
        )
        self.check([1, 2, 3], {"op": "move", "from": "/0", "path": "/2"}, [2, 3, 1])
        self.check([1, 2, 3], {"op": "move", "from": "/0", "path": "/-"}, [2, 3, 1])
        self.check({"a": {"b": 1}}, {"op": "move", "from": "/a/b", "path": "/a"}, {"a": 1})
        self.check({"a": {"b": 1}}, {"op": "move", "from": "/a", "path": ""}, {"b": 1})

    def test_move_to_same_location_is_a_no_op(self) -> None:
        self.check([1, 2], {"op": "move", "from": "/1", "path": "/1"}, [1, 2])
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/a"}])

    def test_move_rejects_own_descendant(self) -> None:
        document = {"a": {"b": {}}}
        for source, path in (("/a", "/a/b"), ("/a", "/a/b/c"), ("", "/a")):
            with self.subTest(source=source, path=path):
                with self.assertRaisesRegex(JsonPatchError, "descendant"):
                    apply_patch(document, [{"op": "move", "from": source, "path": path}])
        self.assertEqual(document, {"a": {"b": {}}})

    def test_move_compares_whole_tokens(self) -> None:
        self.check(
            {"a": 1, "ab": {}}, {"op": "move", "from": "/a", "path": "/ab/c"}, {"ab": {"c": 1}}
        )

    def test_copy(self) -> None:
        self.check(
            {"a": [1]}, {"op": "copy", "from": "/a", "path": "/b"}, {"a": [1], "b": [1]}
        )
        self.check({"a": 1}, {"op": "copy", "from": "", "path": "/b"}, {"a": 1, "b": {"a": 1}})

    def test_copied_value_is_independent(self) -> None:
        patch = [
            {"op": "copy", "from": "/a", "path": "/b"},
            {"op": "add", "path": "/b/-", "value": 2},
        ]
        self.assertEqual(apply_patch({"a": [1]}, patch), {"a": [1], "b": [1, 2]})

    def test_test_accepts_equal_values(self) -> None:
        document = {"n": 1, "o": {"a": [1, None], "b": "x"}, "t": True}
        for path, value in (
            ("/n", 1.0),
            ("/o", {"b": "x", "a": [1, None]}),
            ("/t", True),
            ("", document),
        ):
            with self.subTest(path=path):
                self.check(document, {"op": "test", "path": path, "value": value}, document)

    def test_test_rejects_different_values(self) -> None:
        for actual, value in (
            (1, "1"),
            (1, True),
            (False, 0),
            (None, False),
            ([1, 2], [2, 1]),
            ([1], [1, 2]),
            ([1], [True]),
            ({"a": 1}, {"a": True}),
            ({"a": 1}, {"a": 1, "b": 2}),
            ({}, []),
        ):
            with self.subTest(actual=actual, value=value), self.assertRaises(JsonPatchTestError):
                apply_patch({"v": actual}, [{"op": "test", "path": "/v", "value": value}])


class TestAtomicity(unittest.TestCase):
    def test_failed_test_rolls_back_every_operation(self) -> None:
        document = {"a": [1, {"x": 1}], "b": {"c": 2}, "d": 3}
        original = copy.deepcopy(document)
        patch = [
            {"op": "add", "path": "/a/1/y", "value": 2},
            {"op": "remove", "path": "/d"},
            {"op": "replace", "path": "/b/c", "value": 5},
            {"op": "move", "from": "/a/0", "path": "/moved"},
            {"op": "copy", "from": "/b", "path": "/copied"},
            {"op": "test", "path": "/b/c", "value": 2},
        ]
        with self.assertRaises(JsonPatchTestError) as ctx:
            apply_patch(document, patch)
        self.assertEqual(ctx.exception.operation_index, 5)
        self.assertIn("operation 5", str(ctx.exception))
        self.assertEqual(document, original)
        self.assertEqual(
            apply_patch(document, patch[:-1]),
            {"a": [{"x": 1, "y": 2}], "b": {"c": 5}, "moved": 1, "copied": {"c": 5}},
        )

    def test_any_failing_operation_rolls_back(self) -> None:
        for failing in (
            {"op": "add", "path": "/no/x", "value": 1},
            {"op": "remove", "path": "/no"},
            {"op": "replace", "path": "/no", "value": 1},
            {"op": "move", "from": "/a", "path": "/no/x"},
            {"op": "copy", "from": "/no", "path": "/x"},
            {"op": "bogus", "path": "/a"},
        ):
            with self.subTest(failing=failing):
                document = {"a": [1]}
                with self.assertRaises(JsonPatchError) as ctx:
                    apply_patch(document, [{"op": "add", "path": "/a/-", "value": 2}, failing])
                self.assertEqual(ctx.exception.operation_index, 1)
                self.assertEqual(document, {"a": [1]})

    def test_result_shares_nothing_with_inputs(self) -> None:
        document = {"a": []}
        patch = [
            {"op": "add", "path": "/b", "value": []},
            {"op": "add", "path": "/b/-", "value": 1},
        ]
        result = apply_patch(document, patch)
        result["a"].append(2)
        result["b"].append(3)
        self.assertEqual(document, {"a": []})
        self.assertEqual(patch[0]["value"], [])

    def test_aliased_containers_are_patched_separately(self) -> None:
        shared = [1]
        result = apply_patch(
            {"a": shared, "b": shared}, [{"op": "add", "path": "/a/-", "value": 2}]
        )
        self.assertEqual(result, {"a": [1, 2], "b": [1]})

    def test_empty_patch_returns_a_copy(self) -> None:
        document = {"a": [1]}
        result = apply_patch(document, [])
        self.assertEqual(result, document)
        self.assertIsNot(result["a"], document["a"])


class TestErrors(unittest.TestCase):
    def test_invalid_locations(self) -> None:
        document = {"list": [1, 2], "text": "abc"}
        for operation in (
            {"op": "add", "path": "/list/3", "value": 0},
            {"op": "add", "path": "/list/-1", "value": 0},
            {"op": "add", "path": "/list/01", "value": 0},
            {"op": "add", "path": "/list/x", "value": 0},
            {"op": "add", "path": "/list/-/x", "value": 0},
            {"op": "add", "path": "/missing/x", "value": 0},
            {"op": "add", "path": "/text/0", "value": 0},
            {"op": "remove", "path": "/list/2"},
            {"op": "remove", "path": "/list/-"},
            {"op": "remove", "path": "/text/0"},
            {"op": "replace", "path": "/list/2", "value": 0},
            {"op": "replace", "path": "/list/-", "value": 0},
            {"op": "replace", "path": "/text/0", "value": 0},
            {"op": "move", "from": "/list/-", "path": "/x"},
            {"op": "move", "from": "/list/0", "path": "/list/2"},
            {"op": "copy", "from": "/list/2", "path": "/x"},
            {"op": "test", "path": "/missing", "value": None},
        ):
            with self.subTest(operation=operation), self.assertRaises(JsonPointerError):
                apply_patch(document, [operation])
        self.assertEqual(document, {"list": [1, 2], "text": "abc"})

    def test_malformed_operations(self) -> None:
        for operation in (
            None,
            "add",
            {},
            {"path": "/a"},
            {"op": "ADD", "path": "/a", "value": 1},
            {"op": ["add"], "path": "/a", "value": 1},
            {"op": "remove"},
            {"op": "remove", "path": None},
            {"op": "remove", "path": "a"},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "move", "path": "/a"},
            {"op": "copy", "path": "/a"},
            {"op": "copy", "from": 1, "path": "/a"},
        ):
            with self.subTest(operation=operation), self.assertRaises(JsonPatchError):
                apply_patch({"a": 1}, [operation])

    def test_patch_must_be_a_list(self) -> None:
        for patch in (None, {"op": "remove", "path": "/a"}, "[]"):
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError) as ctx:
                apply_patch({"a": 1}, patch)
            self.assertIsNone(ctx.exception.operation_index)

    def test_root_cannot_be_removed(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "document root"):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_error_hierarchy(self) -> None:
        self.assertTrue(issubclass(JsonPatchError, ValueError))
        self.assertTrue(issubclass(JsonPointerError, JsonPatchError))
        self.assertTrue(issubclass(JsonPatchTestError, JsonPatchError))


if __name__ == "__main__":
    unittest.main()
