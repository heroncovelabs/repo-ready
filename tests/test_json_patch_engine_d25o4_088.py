import copy
import unittest

from repo_ready.json_patch_engine_d25o4_088 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_parse_root_and_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0/"), ["a", "0", ""])

    def test_unescape_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/bad~2", "/trailing~"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolve_over_dicts_and_lists(self) -> None:
        doc = {"a/b": [10, {"m~n": "x"}]}
        snapshot = copy.deepcopy(doc)
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/m~0n"), "x")
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(doc, snapshot)

    def test_resolve_errors(self) -> None:
        doc = {"list": [1, 2], "n": 5}
        for pointer in ("/missing", "/list/2", "/list/01", "/list/-", "/list/x", "/n/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/b", "value": {"c": 1}},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4], "b": {"c": 1}})
        self.assertEqual(doc, {"a": [1, 3]})

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2, 3]},
            [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}],
        )
        self.assertEqual(result, {"b": [1, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2]},
            [{"op": "replace", "path": "/a", "value": 9}, {"op": "replace", "path": "/b/0", "value": 0}],
        )
        self.assertEqual(result, {"a": 9, "b": [0, 2]})

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"x": 1}, "b": [1, 2, 3]},
            [{"op": "move", "from": "/a/x", "path": "/c"}, {"op": "move", "from": "/b/0", "path": "/b/-"}],
        )
        self.assertEqual(result, {"a": {}, "b": [2, 3, 1], "c": 1})

    def test_move_to_same_path_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        self.assertIsNot(result["a"], result["b"])

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": True}], "s": "v"}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": True}]},
            {"op": "test", "path": "/s", "value": "v"},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_op_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_escaped_paths_in_operations(self) -> None:
        result = apply_patch({"a/b": 1}, [{"op": "move", "from": "/a~1b", "path": "/c~0d"}])
        self.assertEqual(result, {"c~d": 1})

    def test_added_value_is_not_aliased(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class AtomicityTestCase(unittest.TestCase):
    def test_failed_test_op_rolls_back(self) -> None:
        doc = {"a": 1, "b": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "remove", "path": "/b/0"},
            {"op": "test", "path": "/a", "value": 3},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, snapshot)

    def test_failure_midway_leaves_input_untouched(self) -> None:
        doc = {"list": [1]}
        patch = [{"op": "add", "path": "/list/-", "value": 2}, {"op": "remove", "path": "/nope"}]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, {"list": [1]})


class EdgeErrorTestCase(unittest.TestCase):
    def assert_fails(self, doc, patch) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for patch in (
            [{"op": "add", "path": "/a/3", "value": 0}],
            [{"op": "add", "path": "/a/01", "value": 0}],
            [{"op": "add", "path": "/a/-1", "value": 0}],
            [{"op": "remove", "path": "/a/2"}],
            [{"op": "remove", "path": "/a/-"}],
            [{"op": "replace", "path": "/a/x", "value": 0}],
        ):
            with self.subTest(patch=patch):
                self.assert_fails(doc, patch)

    def test_missing_parents(self) -> None:
        doc = {"a": {}}
        for patch in (
            [{"op": "add", "path": "/missing/child", "value": 1}],
            [{"op": "add", "path": "/a/b/c", "value": 1}],
            [{"op": "copy", "from": "/a", "path": "/x/y"}],
        ):
            with self.subTest(patch=patch):
                self.assert_fails(doc, patch)

    def test_missing_targets(self) -> None:
        doc = {"a": 1}
        for patch in (
            [{"op": "remove", "path": "/b"}],
            [{"op": "replace", "path": "/b", "value": 1}],
            [{"op": "move", "from": "/b", "path": "/c"}],
            [{"op": "copy", "from": "/b", "path": "/c"}],
            [{"op": "test", "path": "/b", "value": 1}],
            [{"op": "remove", "path": ""}],
        ):
            with self.subTest(patch=patch):
                self.assert_fails(doc, patch)

    def test_move_into_own_descendant(self) -> None:
        self.assert_fails({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_add_into_scalar(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        for patch in (
            [{"op": "frobnicate", "path": "/a"}],
            [{"op": "add", "path": "/b"}],
            [{"op": "move", "path": "/b"}],
            [{"op": "remove"}],
            [{"op": "remove", "path": 5}],
            ["not an object"],
        ):
            with self.subTest(patch=patch):
                self.assert_fails(doc, patch)

    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})


if __name__ == "__main__":
    unittest.main()
