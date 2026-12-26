import copy
import unittest

from repo_ready.json_patch_engine_d26o7c_088 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
)


class ParsePointerTestCase(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_unescapes_tilde_sequences(self) -> None:
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])
        # ~01 must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a", "/a~", "/a~2", "/~x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)
        with self.assertRaises(JsonPatchError):
            parse_pointer(5)


class OperationsTestCase(unittest.TestCase):
    def test_add_to_object_array_and_end(self) -> None:
        doc = {"a": {}, "list": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/b", "value": 1},
                {"op": "add", "path": "/list/1", "value": 2},
                {"op": "add", "path": "/list/-", "value": 4},
            ],
        )
        self.assertEqual(result, {"a": {"b": 1}, "list": [1, 2, 3, 4]})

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
            [
                {"op": "replace", "path": "/a", "value": "x"},
                {"op": "replace", "path": "/b/1", "value": 9},
            ],
        )
        self.assertEqual(result, {"a": "x", "b": [1, 9]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 2}]), 2)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "c": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/d"},
                {"op": "move", "from": "/c/0", "path": "/c/-"},
            ],
        )
        self.assertEqual(result, {"a": {}, "d": 1, "c": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        doc = {"a": {"b": 1}}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"b": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/c"},
                {"op": "add", "path": "/c/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": "x"}], "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": True}])

    def test_escaped_keys(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        result = apply_patch(
            doc,
            [
                {"op": "test", "path": "/a~1b", "value": 1},
                {"op": "replace", "path": "/m~0n", "value": 3},
            ],
        )
        self.assertEqual(result, {"a/b": 1, "m~n": 3})


class AtomicityTestCase(unittest.TestCase):
    def test_input_is_not_mutated(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        value = {"nested": []}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/-", "value": value},
                {"op": "remove", "path": "/b/c"},
            ],
        )
        self.assertEqual(doc, snapshot)
        result["a"][-1]["nested"].append(1)
        self.assertEqual(value, {"nested": []})

    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": 1, "list": [1]}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(
                doc,
                [
                    {"op": "replace", "path": "/a", "value": 2},
                    {"op": "add", "path": "/list/-", "value": 2},
                    {"op": "test", "path": "/a", "value": 1},
                ],
            )
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, snapshot)


class ErrorTestCase(unittest.TestCase):
    def assert_fails(self, doc: object, operation: dict) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [operation])

    def test_invalid_array_indices(self) -> None:
        doc = {"list": [1, 2]}
        for path in ("/list/01", "/list/-1", "/list/x", "/list/1.0", "/list/3"):
            with self.subTest(path=path):
                self.assert_fails(doc, {"op": "add", "path": path, "value": 0})
        for op in ({"op": "remove", "path": "/list/2"}, {"op": "remove", "path": "/list/-"}):
            with self.subTest(op=op):
                self.assert_fails(doc, op)
        self.assert_fails(doc, {"op": "replace", "path": "/list/-", "value": 0})
        self.assert_fails(doc, {"op": "test", "path": "/list/-", "value": 0})

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {}, "s": "text"}
        self.assert_fails(doc, {"op": "add", "path": "/missing/b", "value": 1})
        self.assert_fails(doc, {"op": "add", "path": "/s/b", "value": 1})
        self.assert_fails(doc, {"op": "remove", "path": "/a/b"})
        self.assert_fails(doc, {"op": "replace", "path": "/a/b", "value": 1})
        self.assert_fails(doc, {"op": "copy", "from": "/a/b", "path": "/c"})
        self.assert_fails(doc, {"op": "move", "from": "/nope", "path": "/nope"})
        self.assert_fails(doc, {"op": "test", "path": "/zzz", "value": None})

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_fails(doc, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assert_fails(doc, {"op": "move", "from": "", "path": "/a/x"})

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_remove_root_rejected(self) -> None:
        self.assert_fails({"a": 1}, {"op": "remove", "path": ""})

    def test_malformed_operations(self) -> None:
        self.assert_fails({}, {"op": "frobnicate", "path": "/a"})
        self.assert_fails({}, {"path": "/a", "value": 1})
        self.assert_fails({}, {"op": "add", "value": 1})
        self.assert_fails({}, {"op": "add", "path": "/a"})
        self.assert_fails({"a": 1}, {"op": "move", "path": "/b"})
        self.assert_fails({}, {"op": "add", "path": "a", "value": 1})
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})


if __name__ == "__main__":
    unittest.main()
