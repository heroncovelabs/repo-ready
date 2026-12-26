import copy
import unittest

from repo_ready.json_patch_engine_d26o7c_125 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class JsonPointerTestCase(unittest.TestCase):
    def test_parse_root_and_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        # ~01 must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a", "/a~2", "/a~", "/~x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    parse_pointer(pointer)
        with self.assertRaises(JsonPointerError):
            parse_pointer(None)  # type: ignore[arg-type]

    def test_resolve_over_dicts_and_lists(self) -> None:
        doc = {"a/b": [10, {"m~n": "x"}], "": 1}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/m~0n"), "x")
        self.assertEqual(resolve_pointer(doc, "/"), 1)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_errors(self) -> None:
        doc = {"list": [1, 2], "scalar": 3}
        for pointer in ("/missing", "/list/2", "/list/-", "/list/01", "/list/-1", "/scalar/x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    resolve_pointer(doc, pointer)


class ApplyPatchOperationsTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/a/4", "value": 5},
                {"op": "add", "path": "/b", "value": {"c": True}},
                {"op": "add", "path": "/a~1b", "value": "esc"},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4, 5], "b": {"c": True}, "a/b": "esc"})
        self.assertEqual(doc, {"a": [1, 3]})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        doc = {"a": [1, 2, 3], "b": 1}
        result = apply_patch(doc, [{"op": "remove", "path": "/a/0"}, {"op": "remove", "path": "/b"}])
        self.assertEqual(result, {"a": [2, 3]})

    def test_replace(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}, "d": 0}
        result = apply_patch(
            doc,
            [
                {"op": "replace", "path": "/a/1", "value": 9},
                {"op": "replace", "path": "/b/c", "value": [1]},
            ],
        )
        self.assertEqual(result, {"a": [1, 9], "b": {"c": [1]}, "d": 0})
        self.assertEqual(list(result), ["a", "b", "d"])
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": 7}]), 7)

    def test_move(self) -> None:
        doc = {"a": {"b": 1}, "list": [1, 2, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
                {"op": "move", "from": "/a", "path": "/a"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_copy_is_independent(self) -> None:
        doc = {"a": {"b": [1]}}
        result = apply_patch(
            doc,
            [
                {"op": "copy", "from": "/a", "path": "/c"},
                {"op": "add", "path": "/c/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_operation(self) -> None:
        doc = {"a": {"x": 1, "y": [1, "s"]}, "f": 1.0}
        patch = [
            {"op": "test", "path": "/a", "value": {"y": [1, "s"], "x": 1}},
            {"op": "test", "path": "/f", "value": 1},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [0]}, [{"op": "test", "path": "/a", "value": [False]}])

    def test_values_are_copied_from_patch(self) -> None:
        value = {"n": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["n"].append(2)
        self.assertEqual(value, {"n": [1]})


class AtomicRollbackTestCase(unittest.TestCase):
    def test_failed_test_op_leaves_input_untouched(self) -> None:
        doc = {"a": [1, 2], "b": {"c": "d"}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "replace", "path": "/a/0", "value": 0},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 3", str(ctx.exception))
        self.assertEqual(doc, snapshot)

    def test_failed_later_op_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "move", "from": "/a/b", "path": "/z"},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(JsonPointerError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)


class EdgeErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, doc: object, operation: dict) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [operation])
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for operation in (
            {"op": "add", "path": "/a/3", "value": 0},
            {"op": "add", "path": "/a/01", "value": 0},
            {"op": "add", "path": "/a/-1", "value": 0},
            {"op": "add", "path": "/a/x", "value": 0},
            {"op": "remove", "path": "/a/2"},
            {"op": "remove", "path": "/a/-"},
            {"op": "replace", "path": "/a/2", "value": 0},
            {"op": "copy", "from": "/a/5", "path": "/b"},
        ):
            with self.subTest(operation=operation):
                self.assertPatchFails(doc, operation)

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {"b": 1}, "s": "text"}
        for operation in (
            {"op": "add", "path": "/x/y", "value": 0},
            {"op": "add", "path": "/s/y", "value": 0},
            {"op": "add", "path": "/a/b/c", "value": 0},
            {"op": "remove", "path": "/a/missing"},
            {"op": "remove", "path": ""},
            {"op": "replace", "path": "/a/missing", "value": 0},
            {"op": "move", "from": "/missing", "path": "/a/c"},
            {"op": "test", "path": "/missing", "value": None},
        ):
            with self.subTest(operation=operation):
                self.assertPatchFails(doc, operation)

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assertPatchFails(doc, {"op": "move", "from": "", "path": "/a"})
        # A sibling sharing a textual prefix is not a descendant.
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}]),
            {"ab": 1},
        )

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        for operation in (
            "not-an-object",
            {"path": "/a"},
            {"op": "bogus", "path": "/a"},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/b"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "move", "path": "/b"},
            {"op": "copy", "path": "/b", "from": 3},
            {"op": "add", "path": "b", "value": 1},
        ):
            with self.subTest(operation=operation):
                self.assertPatchFails(doc, operation)  # type: ignore[arg-type]

    def test_patch_must_be_a_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
