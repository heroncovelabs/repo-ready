import copy
import unittest

from repo_ready.json_patch_engine_d27o9a_076 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0/"), ["a", "0", ""])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_rejects_invalid_syntax(self) -> None:
        for pointer in ("a", "/bad~2", "/trailing~", "/~~01"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolves_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8}
        self.assertEqual(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/1"), "baz")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)

    def test_resolve_rejects_bad_indices_and_missing(self) -> None:
        doc = {"list": [1, 2], "n": 3}
        for pointer in ("/list/01", "/list/-", "/list/2", "/list/x", "/missing", "/n/0"):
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
                {"op": "add", "path": "/a~1b", "value": "escaped"},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4], "b": {"c": 1}, "a/b": "escaped"})
        self.assertEqual(doc, {"a": [1, 3]})

    def test_add_replaces_root(self) -> None:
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
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"x": 1}, "b": [1, 2, 3]},
            [{"op": "move", "from": "/a/x", "path": "/c"}, {"op": "move", "from": "/b/0", "path": "/b/-"}],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "b": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": 2.0}], "t": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": 2}]},
            {"op": "test", "path": "/t", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_op_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_added_value_is_not_aliased(self) -> None:
        value = {"x": 1}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"] = 2
        self.assertEqual(value, {"x": 1})


class AtomicityTestCase(unittest.TestCase):
    def test_failed_test_op_rolls_back(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2: test failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failure_midway_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "replace", "path": "/a/b", "value": 2}, {"op": "remove", "path": "/zz"}])
        self.assertEqual(doc, {"a": {"b": 1}})


class EdgeErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, doc: object, patch: list) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/3", "value": 0}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/01", "value": 0}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/-1", "value": 0}])
        self.assertPatchFails(doc, [{"op": "remove", "path": "/a/2"}])
        self.assertPatchFails(doc, [{"op": "remove", "path": "/a/-"}])
        self.assertPatchFails(doc, [{"op": "replace", "path": "/a/-", "value": 0}])

    def test_add_at_end_index_is_allowed(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": 1}
        self.assertPatchFails(doc, [{"op": "add", "path": "/x/y", "value": 0}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/b", "value": 0}])
        self.assertPatchFails(doc, [{"op": "remove", "path": "/missing"}])
        self.assertPatchFails(doc, [{"op": "replace", "path": "/missing", "value": 0}])
        self.assertPatchFails(doc, [{"op": "copy", "from": "/missing", "path": "/b"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "/missing", "path": "/b"}])
        self.assertPatchFails(doc, [{"op": "test", "path": "/missing", "value": 1}])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "", "path": "/a"}])
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_move_to_sibling_with_shared_string_prefix(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}]), {"ab": 1})

    def test_malformed_operations(self) -> None:
        self.assertPatchFails({}, [{"op": "frobnicate", "path": "/a"}])
        self.assertPatchFails({}, [{"path": "/a", "value": 1}])
        self.assertPatchFails({}, [{"op": "add", "value": 1}])
        self.assertPatchFails({}, [{"op": "add", "path": "/a"}])
        self.assertPatchFails({}, [{"op": "move", "path": "/a"}])
        self.assertPatchFails({}, [{"op": "add", "path": "a", "value": 1}])
        self.assertPatchFails({}, ["not an op"])
        self.assertPatchFails({}, {"op": "add"})

    def test_remove_root_fails(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": ""}])


if __name__ == "__main__":
    unittest.main()
