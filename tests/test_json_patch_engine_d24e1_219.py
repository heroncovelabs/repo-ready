import copy
import unittest

from repo_ready.json_patch_engine_d24e1_219 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_parse_root_and_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0"), ["a", "0"])

    def test_unescapes_tilde_sequences(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        # ~01 decodes to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a", "/bad~2", "/trailing~"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolve_over_dicts_and_lists(self) -> None:
        doc = {"a/b": [{"m~n": 1}], "": 2}
        self.assertEqual(resolve_pointer(doc, "/a~1b/0/m~0n"), 1)
        self.assertEqual(resolve_pointer(doc, "/"), 2)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_errors(self) -> None:
        doc = {"a": [1, 2], "s": "x"}
        for pointer in ("/missing", "/a/2", "/a/01", "/a/-", "/a/x", "/s/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.doc = {"foo": "bar", "list": [1, 2, 3], "nested": {"x": {"y": 1}}}
        self.original = copy.deepcopy(self.doc)

    def tearDown(self) -> None:
        self.assertEqual(self.doc, self.original)

    def test_add_member_and_array_positions(self) -> None:
        result = apply_patch(
            self.doc,
            [
                {"op": "add", "path": "/baz", "value": "qux"},
                {"op": "add", "path": "/list/0", "value": 0},
                {"op": "add", "path": "/list/-", "value": 4},
                {"op": "add", "path": "/list/5", "value": 5},
            ],
        )
        self.assertEqual(result["baz"], "qux")
        self.assertEqual(result["list"], [0, 1, 2, 3, 4, 5])

    def test_add_replaces_root(self) -> None:
        self.assertEqual(apply_patch(self.doc, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_value_is_copied(self) -> None:
        value = {"k": []}
        result = apply_patch(self.doc, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["k"].append(1)
        self.assertEqual(value, {"k": []})

    def test_remove(self) -> None:
        result = apply_patch(
            self.doc,
            [{"op": "remove", "path": "/foo"}, {"op": "remove", "path": "/list/1"}],
        )
        self.assertNotIn("foo", result)
        self.assertEqual(result["list"], [1, 3])

    def test_replace(self) -> None:
        result = apply_patch(
            self.doc,
            [
                {"op": "replace", "path": "/foo", "value": "baz"},
                {"op": "replace", "path": "/list/2", "value": 30},
            ],
        )
        self.assertEqual(result["foo"], "baz")
        self.assertEqual(result["list"], [1, 2, 30])
        self.assertEqual(apply_patch(self.doc, [{"op": "replace", "path": "", "value": 7}]), 7)

    def test_move(self) -> None:
        result = apply_patch(
            self.doc,
            [
                {"op": "move", "from": "/foo", "path": "/nested/foo"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
            ],
        )
        self.assertNotIn("foo", result)
        self.assertEqual(result["nested"]["foo"], "bar")
        self.assertEqual(result["list"], [2, 3, 1])

    def test_move_to_same_location_is_noop(self) -> None:
        result = apply_patch(self.doc, [{"op": "move", "from": "/nested", "path": "/nested"}])
        self.assertEqual(result, self.original)

    def test_copy(self) -> None:
        result = apply_patch(self.doc, [{"op": "copy", "from": "/nested", "path": "/clone"}])
        self.assertEqual(result["clone"], self.original["nested"])
        self.assertIsNot(result["clone"], result["nested"])

    def test_test_op(self) -> None:
        patch = [
            {"op": "test", "path": "/foo", "value": "bar"},
            {"op": "test", "path": "/list", "value": [1, 2.0, 3]},
            {"op": "test", "path": "/nested", "value": {"x": {"y": 1}}},
        ]
        self.assertEqual(apply_patch(self.doc, patch), self.original)

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_escaped_paths(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        result = apply_patch(
            doc,
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "move", "from": "/m~0n", "path": "/x~1y"},
            ],
        )
        self.assertEqual(result, {"a/b": 10, "x/y": 2})
        self.assertEqual(doc, {"a/b": 1, "m~n": 2})


class RollbackAndErrorTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.doc = {"a": {"b": [1, 2]}, "c": 3}
        self.original = copy.deepcopy(self.doc)

    def assert_fails(self, patch: list) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(self.doc, patch)
        self.assertEqual(self.doc, self.original)

    def test_failed_test_rolls_back_earlier_operations(self) -> None:
        self.assert_fails(
            [
                {"op": "add", "path": "/new", "value": 1},
                {"op": "remove", "path": "/c"},
                {"op": "replace", "path": "/a/b/0", "value": 9},
                {"op": "test", "path": "/new", "value": 2},
            ]
        )

    def test_error_reports_operation_position(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "operation 1"):
            apply_patch(
                self.doc,
                [{"op": "test", "path": "/c", "value": 3}, {"op": "remove", "path": "/zzz"}],
            )

    def test_invalid_array_indices(self) -> None:
        for path in ("/a/b/3", "/a/b/01", "/a/b/-1", "/a/b/x"):
            with self.subTest(path=path):
                self.assert_fails([{"op": "add", "path": path, "value": 0}])
        self.assert_fails([{"op": "remove", "path": "/a/b/-"}])
        self.assert_fails([{"op": "replace", "path": "/a/b/2", "value": 0}])

    def test_missing_parent(self) -> None:
        self.assert_fails([{"op": "add", "path": "/missing/child", "value": 0}])
        self.assert_fails([{"op": "add", "path": "/c/child", "value": 0}])

    def test_missing_targets(self) -> None:
        self.assert_fails([{"op": "remove", "path": "/missing"}])
        self.assert_fails([{"op": "replace", "path": "/missing", "value": 0}])
        self.assert_fails([{"op": "copy", "from": "/missing", "path": "/x"}])
        self.assert_fails([{"op": "move", "from": "/missing", "path": "/missing"}])
        self.assert_fails([{"op": "remove", "path": ""}])

    def test_move_into_own_descendant(self) -> None:
        self.assert_fails([{"op": "move", "from": "/a", "path": "/a/b/0"}])
        self.assert_fails([{"op": "move", "from": "", "path": "/a"}])

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        doc = {"a": 1}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/ab"}]), {"ab": 1})

    def test_malformed_operations(self) -> None:
        for operation in (
            "add",
            {"path": "/c"},
            {"op": "frobnicate", "path": "/c"},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/c"},
            {"op": "test", "path": "/c"},
            {"op": "move", "path": "/c"},
            {"op": "copy", "from": 5, "path": "/c"},
        ):
            with self.subTest(operation=operation):
                self.assert_fails([operation])
        with self.assertRaises(JsonPatchError):
            apply_patch(self.doc, {"op": "remove", "path": "/c"})


if __name__ == "__main__":
    unittest.main()
