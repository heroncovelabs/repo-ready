import copy
import unittest

from repo_ready.json_patch_engine_d25o6b_125 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_unescaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])
        self.assertEqual(parse_pointer("/~10"), ["/0"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/~", "/~2", "/a~b"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)

    def test_resolve_over_dicts_and_lists(self) -> None:
        doc = {"a/b": [1, {"m~n": "x"}], "": 0}
        before = copy.deepcopy(doc)
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/m~0n"), "x")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(doc, before)

    def test_resolve_errors(self) -> None:
        doc = {"a": [1, 2], "s": "text"}
        for pointer in ("/missing", "/a/2", "/a/-", "/a/01", "/a/x", "/s/0"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/b", "value": {"c": None}},
                {"op": "add", "path": "/a/4", "value": 5},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4, 5], "b": {"c": None}})
        self.assertEqual(doc, {"a": [1, 3]})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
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
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 7}]), 7)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
                {"op": "move", "from": "/a", "path": "/a"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_sibling_with_shared_prefix_name(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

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
        doc = {"a": [1, {"b": 2.0}], "t": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": 2}]},
            {"op": "test", "path": "/t", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        for value in (1, [1], {"b": 2}):
            with self.subTest(value=value):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "test", "path": "/t", "value": value}])

    def test_values_are_not_aliased(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class RollbackTestCase(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2"):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_failure_mid_patch_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": 1}}
        before = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [{"op": "replace", "path": "/a/b", "value": 2}, {"op": "remove", "path": "/zzz"}],
            )
        self.assertEqual(doc, before)


class EdgeErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, doc: object, operation: dict) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [operation])

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        self.assertPatchFails(doc, {"op": "add", "path": "/a/3", "value": 0})
        self.assertPatchFails(doc, {"op": "add", "path": "/a/01", "value": 0})
        self.assertPatchFails(doc, {"op": "add", "path": "/a/-1", "value": 0})
        self.assertPatchFails(doc, {"op": "add", "path": "/a/x", "value": 0})
        self.assertPatchFails(doc, {"op": "remove", "path": "/a/2"})
        self.assertPatchFails(doc, {"op": "remove", "path": "/a/-"})
        self.assertPatchFails(doc, {"op": "replace", "path": "/a/2", "value": 0})

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {}}
        self.assertPatchFails(doc, {"op": "add", "path": "/x/y", "value": 0})
        self.assertPatchFails(doc, {"op": "add", "path": "/a/b/c", "value": 0})
        self.assertPatchFails(doc, {"op": "remove", "path": "/a/b"})
        self.assertPatchFails(doc, {"op": "replace", "path": "/b", "value": 0})
        self.assertPatchFails(doc, {"op": "copy", "from": "/b", "path": "/c"})
        self.assertPatchFails(doc, {"op": "move", "from": "/b", "path": "/c"})
        self.assertPatchFails(doc, {"op": "test", "path": "/b", "value": None})

    def test_add_into_scalar_fails(self) -> None:
        self.assertPatchFails({"a": 1}, {"op": "add", "path": "/a/b", "value": 0})

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, {"op": "move", "from": "/a", "path": "/a/b"})
        self.assertPatchFails(doc, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assertPatchFails(doc, {"op": "move", "from": "", "path": "/x"})

    def test_remove_root_fails(self) -> None:
        self.assertPatchFails({"a": 1}, {"op": "remove", "path": ""})

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        self.assertPatchFails(doc, {"op": "nope", "path": "/a"})
        self.assertPatchFails(doc, {"path": "/a"})
        self.assertPatchFails(doc, {"op": "add", "value": 1})
        self.assertPatchFails(doc, {"op": "add", "path": "/b"})
        self.assertPatchFails(doc, {"op": "replace", "path": "/a"})
        self.assertPatchFails(doc, {"op": "test", "path": "/a"})
        self.assertPatchFails(doc, {"op": "move", "path": "/b"})
        self.assertPatchFails(doc, {"op": "add", "path": 1, "value": 1})
        self.assertPatchFails(doc, {"op": "add", "path": "a", "value": 1})
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, ["add"])
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, {"op": "add"})


if __name__ == "__main__":
    unittest.main()
