import copy
import unittest

from repo_ready.json_patch_engine_m23_a07 import (
    JSONPatchError,
    JSONPatchTestError,
    JSONPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class PatchTestCase(unittest.TestCase):
    def assert_patch(self, document: object, patch: list, expected: object) -> None:
        original_document = copy.deepcopy(document)
        original_patch = copy.deepcopy(patch)
        self.assertEqual(apply_patch(document, patch), expected)
        self.assertEqual(document, original_document)
        self.assertEqual(patch, original_patch)

    def assert_fails(self, document: object, patch: list, error: type = JSONPatchError) -> None:
        original = copy.deepcopy(document)
        with self.assertRaises(error):
            apply_patch(document, patch)
        self.assertEqual(document, original)


class TestPointer(unittest.TestCase):
    def test_unescaping(self) -> None:
        self.assertEqual(unescape_token("a~1b"), "a/b")
        self.assertEqual(unescape_token("m~0n"), "m~n")
        self.assertEqual(unescape_token("~01"), "~1")
        self.assertEqual(parse_pointer("/a~1b/~0/"), ["a/b", "~", ""])
        self.assertEqual(parse_pointer(""), [])

    def test_traversal(self) -> None:
        document = {"a/b": [{"~": 1}], "": 2}

        self.assertEqual(resolve_pointer(document, "/a~1b/0/~0"), 1)
        self.assertEqual(resolve_pointer(document, "/"), 2)
        self.assertIs(resolve_pointer(document, ""), document)
        self.assertEqual(document, {"a/b": [{"~": 1}], "": 2})

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/~", "/~2", "/a~", None, 1):
            with self.subTest(pointer=pointer), self.assertRaises(JSONPointerError):
                parse_pointer(pointer)

    def test_unresolvable_pointers(self) -> None:
        document = {"list": [1, 2], "scalar": "text"}
        pointers = (
            "/missing",
            "/list/2",
            "/list/-",
            "/list/01",
            "/list/-1",
            "/list/+1",
            "/list/1.0",
            "/list/",
            "/list/\u0661",
            "/list/" + "9" * 5000,
            "/scalar/0",
        )
        for pointer in pointers:
            with self.subTest(pointer=pointer[:20]), self.assertRaises(JSONPointerError):
                resolve_pointer(document, pointer)


class TestOperations(PatchTestCase):
    def test_add(self) -> None:
        self.assert_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}], {"a": 1, "b": 2})
        self.assert_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}], {"a": 2})
        self.assert_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}], [1, 2, 3])
        self.assert_patch([1], [{"op": "add", "path": "/1", "value": 2}], [1, 2])
        self.assert_patch([1], [{"op": "add", "path": "/-", "value": 2}], [1, 2])
        self.assert_patch({"a": 1}, [{"op": "add", "path": "", "value": [0]}], [0])

    def test_remove(self) -> None:
        self.assert_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}], {"b": 2})
        self.assert_patch([1, 2, 3], [{"op": "remove", "path": "/1"}], [1, 3])

    def test_replace(self) -> None:
        self.assert_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 2}], {"a": 2})
        self.assert_patch([1, 2], [{"op": "replace", "path": "/0", "value": 9}], [9, 2])
        self.assert_patch({"a": 1}, [{"op": "replace", "path": "", "value": None}], None)

    def test_move(self) -> None:
        self.assert_patch(
            {"a": {"x": 1}, "b": {}},
            [{"op": "move", "from": "/a/x", "path": "/b/y"}],
            {"a": {}, "b": {"y": 1}},
        )
        self.assert_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/-"}], [2, 3, 1])
        self.assert_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a/b", "path": "/a"}], {"a": 1})
        self.assert_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}], {"ab": 1})
        self.assert_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}], {"a": 1})
        self.assert_patch({"a": 1}, [{"op": "move", "from": "", "path": ""}], {"a": 1})

    def test_copy(self) -> None:
        self.assert_patch(
            {"a": [1]},
            [
                {"op": "copy", "from": "/a", "path": "/b"},
                {"op": "add", "path": "/b/-", "value": 2},
            ],
            {"a": [1], "b": [1, 2]},
        )
        self.assert_patch(
            {"a": 1}, [{"op": "copy", "from": "", "path": "/b"}], {"a": 1, "b": {"a": 1}}
        )

    def test_test(self) -> None:
        document = {"a": [1, {"b": None}], "t": True}
        self.assert_patch(
            document,
            [
                {"op": "test", "path": "/a", "value": [1.0, {"b": None}]},
                {"op": "test", "path": "/t", "value": True},
                {"op": "test", "path": "", "value": document},
            ],
            document,
        )

    def test_test_mismatches(self) -> None:
        cases = (
            (True, 1),
            (1, True),
            (0, False),
            (1, "1"),
            (None, 0),
            ([1, 2], [2, 1]),
            ([1], [1, 1]),
            ({"a": 1}, {"a": 1, "b": 2}),
            ([True], [1]),
        )
        for actual, expected in cases:
            with self.subTest(actual=actual, expected=expected):
                self.assert_fails(
                    {"v": actual},
                    [{"op": "test", "path": "/v", "value": expected}],
                    JSONPatchTestError,
                )


class TestIsolationAndRollback(PatchTestCase):
    def test_rollback_after_failed_test(self) -> None:
        document = {"a": [1], "b": {"c": 2}}
        patch = [
            {"op": "add", "path": "/a/-", "value": 2},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]

        with self.assertRaisesRegex(JSONPatchTestError, "^operation 2: "):
            apply_patch(document, patch)

        self.assertEqual(document, {"a": [1], "b": {"c": 2}})

    def test_rollback_after_half_finished_move(self) -> None:
        self.assert_fails(
            {"a": 1}, [{"op": "move", "from": "/a", "path": "/no/parent"}], JSONPointerError
        )

    def test_result_shares_nothing_with_inputs(self) -> None:
        shared: list = []
        document = {"a": shared, "b": shared}
        value = {"k": []}

        result = apply_patch(document, [{"op": "add", "path": "/v", "value": value}])
        result["a"].append(1)
        result["v"]["k"].append(1)

        self.assertEqual(result["b"], [])
        self.assertEqual(shared, [])
        self.assertEqual(value, {"k": []})


class TestErrors(PatchTestCase):
    def test_bad_targets(self) -> None:
        document = {"list": [1], "scalar": 5}
        operations = (
            {"op": "add", "path": "/list/2", "value": 0},
            {"op": "add", "path": "/list/01", "value": 0},
            {"op": "add", "path": "/no/parent", "value": 0},
            {"op": "add", "path": "/scalar/x", "value": 0},
            {"op": "remove", "path": "/list/-"},
            {"op": "remove", "path": "/missing"},
            {"op": "replace", "path": "/missing", "value": 0},
            {"op": "replace", "path": "/list/1", "value": 0},
            {"op": "test", "path": "/missing", "value": None},
            {"op": "copy", "from": "/missing", "path": "/x"},
            {"op": "move", "from": "/missing", "path": "/missing"},
        )
        for operation in operations:
            with self.subTest(operation=operation):
                self.assert_fails(document, [operation], JSONPointerError)

    def test_move_into_own_descendant(self) -> None:
        for source, target in (("/a", "/a/b"), ("", "/a"), ("/l/0", "/l/0/x")):
            with self.subTest(source=source, target=target):
                with self.assertRaisesRegex(JSONPatchError, "descendant"):
                    apply_patch(
                        {"a": {}, "l": [{}]}, [{"op": "move", "from": source, "path": target}]
                    )

    def test_remove_root(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_malformed_operations(self) -> None:
        operations = (
            "add",
            {"path": "/a"},
            {"op": "merge", "path": "/a"},
            {"op": "remove"},
            {"op": "add", "path": "/b"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "move", "path": "/b"},
            {"op": "copy", "path": "/b"},
        )
        for operation in operations:
            with self.subTest(operation=operation):
                self.assert_fails({"a": 1}, [operation])

    def test_patch_must_be_a_list(self) -> None:
        for patch in (None, {}, "[]"):
            with self.subTest(patch=patch), self.assertRaises(JSONPatchError):
                apply_patch({}, patch)


if __name__ == "__main__":
    unittest.main()
