import copy
import unittest

from repo_ready.json_patch_engine_m23_b07 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0/"), ["a", "0", ""])

    def test_unescaping_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~2", "/a~", 5):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)

    def test_resolve_dicts_and_lists(self) -> None:
        doc = {"a/b": [1, {"m~n": "x"}], "": 0}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/m~0n"), "x")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_errors(self) -> None:
        doc = {"a": [1, 2], "s": "text"}
        for pointer in ("/missing", "/a/2", "/a/01", "/a/-", "/a/-1", "/s/0"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/a/4", "value": 5},
                {"op": "add", "path": "/b", "value": {"c": None}},
                {"op": "add", "path": "/a", "value": "replaced-member"},
            ],
        )
        self.assertEqual(result, {"a": "replaced-member", "b": {"c": None}})
        self.assertEqual(doc, {"a": [1, 3]})

    def test_add_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": [1, 2, 3], "b": 1},
            [{"op": "remove", "path": "/a/1"}, {"op": "remove", "path": "/b"}],
        )
        self.assertEqual(result, {"a": [1, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": [1, 2], "b": 1},
            [{"op": "replace", "path": "/a/0", "value": 9}, {"op": "replace", "path": "/b", "value": "x"}],
        )
        self.assertEqual(result, {"a": [9, 2], "b": "x"})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 2}]), 2)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
                {"op": "move", "from": "/c", "path": "/c"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"b": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/c"},
                {"op": "add", "path": "/c/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": 2.0}], "t": True, "~/": "esc"}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": 2}]},
            {"op": "test", "path": "/t", "value": True},
            {"op": "test", "path": "/~0~1", "value": "esc"},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_op_distinguishes_bool_and_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [0]}, [{"op": "test", "path": "/a", "value": [False]}])

    def test_value_is_copied_not_aliased(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "remove", "path": "/a/0"},
            {"op": "add", "path": "/b/d", "value": 2},
            {"op": "test", "path": "/b/c", "value": 99},
            {"op": "add", "path": "/z", "value": 1},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.op_index, 2)
        self.assertEqual(doc, snapshot)

    def test_failure_mid_patch_leaves_input_untouched(self) -> None:
        doc = [1, 2, 3]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "remove", "path": "/0"}, {"op": "remove", "path": "/5"}])
        self.assertEqual(doc, [1, 2, 3])


class TestErrors(unittest.TestCase):
    def assertPatchFails(self, doc, patch) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for path in ("/a/3", "/a/01", "/a/-1", "/a/x", "/a/1.0"):
            with self.subTest(path=path):
                self.assertPatchFails(doc, [{"op": "add", "path": path, "value": 0}])
        for op in ("remove", "replace"):
            for path in ("/a/2", "/a/-"):
                with self.subTest(op=op, path=path):
                    self.assertPatchFails(doc, [{"op": op, "path": path, "value": 0}])

    def test_missing_parent(self) -> None:
        self.assertPatchFails({"a": {}}, [{"op": "add", "path": "/x/y", "value": 1}])
        self.assertPatchFails({"a": "s"}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.assertPatchFails({"a": {}}, [{"op": "copy", "from": "/a", "path": "/x/y"}])

    def test_missing_targets(self) -> None:
        self.assertPatchFails({}, [{"op": "remove", "path": "/a"}])
        self.assertPatchFails({}, [{"op": "replace", "path": "/a", "value": 1}])
        self.assertPatchFails({}, [{"op": "move", "from": "/a", "path": "/b"}])
        self.assertPatchFails({}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertPatchFails({}, [{"op": "test", "path": "/a", "value": 1}])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "", "path": "/a/x"}])

    def test_move_to_sibling_with_shared_string_prefix(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_remove_root_rejected(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_malformed_operations(self) -> None:
        bad = [
            "not-an-object",
            {"path": "/a"},
            {"op": "frobnicate", "path": "/a"},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "add", "path": 3, "value": 1},
            {"op": "move", "path": "/b"},
            {"op": "test", "path": "/a"},
        ]
        for operation in bad:
            with self.subTest(operation=operation):
                self.assertPatchFails({"a": 1}, [operation])
        self.assertPatchFails({"a": 1}, {"op": "remove", "path": "/a"})


if __name__ == "__main__":
    unittest.main()
