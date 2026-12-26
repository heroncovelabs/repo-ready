import copy
import unittest

from repo_ready.json_patch_engine_d26o7b_088 import (
    JsonPatchError,
    JsonPatchTestFailed,
    JsonPointerError,
    apply_patch,
    escape_token,
    parse_pointer,
    resolve_pointer,
)


class TestJsonPointer(unittest.TestCase):
    def test_parses_root_and_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), ())
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("/a/0/b"), ("a", "0", "b"))

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ("a/b", "m~n"))
        # ~01 is "~" followed by "1", not "/".
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_escape_round_trips(self) -> None:
        self.assertEqual(escape_token("a/b~c"), "a~1b~0c")
        self.assertEqual(parse_pointer("/" + escape_token("~1/")), ("~1/",))

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a/b", "/a~", "/a~2", 5):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)  # type: ignore[arg-type]

    def test_resolves_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertEqual(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_resolve_errors(self) -> None:
        doc = {"a": [1, 2], "s": "text"}
        for pointer in ("/missing", "/a/2", "/a/01", "/a/-", "/a/x", "/s/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add_object_member_and_array_positions(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/b", "value": {"c": None}},
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/a/4", "value": 5},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4, 5], "b": {"c": None}})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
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
            [{"op": "replace", "path": "/a", "value": "x"}, {"op": "replace", "path": "/b/0", "value": 9}],
        )
        self.assertEqual(result, {"a": "x", "b": [9, 2]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_path_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"b": [1]}},
            [{"op": "copy", "from": "/a", "path": "/c"}, {"op": "add", "path": "/c/b/-", "value": 2}],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_passes_on_equal_values(self) -> None:
        doc = {"a": [1, {"b": 2.0}], "t": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": 2}]},
            {"op": "test", "path": "/t", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_does_not_mutate_inputs_or_alias_patch_values(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        value = {"nested": [1]}
        patch = [{"op": "add", "path": "/d", "value": value}, {"op": "remove", "path": "/a/0"}]
        snapshot_doc, snapshot_patch = copy.deepcopy(doc), copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        self.assertEqual(doc, snapshot_doc)
        self.assertEqual(patch, snapshot_patch)
        result["d"]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaises(JsonPatchTestFailed) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, snapshot)

    def test_failure_mid_patch_leaves_document_untouched(self) -> None:
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPointerError):
            apply_patch(doc, [{"op": "add", "path": "/a/c", "value": 2}, {"op": "remove", "path": "/zz"}])
        self.assertEqual(doc, {"a": {"b": 1}})


class TestEdgeErrors(unittest.TestCase):
    def assert_fails(self, doc: object, operation: dict, error: type = JsonPatchError) -> None:
        with self.assertRaises(error):
            apply_patch(doc, [operation])

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        self.assert_fails(doc, {"op": "add", "path": "/a/3", "value": 0}, JsonPointerError)
        self.assert_fails(doc, {"op": "add", "path": "/a/01", "value": 0}, JsonPointerError)
        self.assert_fails(doc, {"op": "add", "path": "/a/-1", "value": 0}, JsonPointerError)
        self.assert_fails(doc, {"op": "remove", "path": "/a/2"}, JsonPointerError)
        self.assert_fails(doc, {"op": "remove", "path": "/a/-"}, JsonPointerError)
        self.assert_fails(doc, {"op": "replace", "path": "/a/-", "value": 0}, JsonPointerError)

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {}, "s": "text"}
        self.assert_fails(doc, {"op": "add", "path": "/x/y", "value": 0}, JsonPointerError)
        self.assert_fails(doc, {"op": "add", "path": "/s/y", "value": 0}, JsonPointerError)
        self.assert_fails(doc, {"op": "remove", "path": "/a/b"}, JsonPointerError)
        self.assert_fails(doc, {"op": "replace", "path": "/a/b", "value": 0}, JsonPointerError)
        self.assert_fails(doc, {"op": "copy", "from": "/nope", "path": "/c"}, JsonPointerError)
        self.assert_fails(doc, {"op": "move", "from": "/nope", "path": "/nope"}, JsonPointerError)
        self.assert_fails(doc, {"op": "test", "path": "/nope", "value": 0}, JsonPointerError)

    def test_cannot_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_fails(doc, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assert_fails(doc, {"op": "move", "from": "", "path": "/a"})
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_move_to_sibling_with_shared_name_prefix_is_allowed(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}]), {"ab": 1})

    def test_cannot_remove_root(self) -> None:
        self.assert_fails({"a": 1}, {"op": "remove", "path": ""}, JsonPointerError)

    def test_malformed_operations(self) -> None:
        for operation in (
            "not an object",
            {"path": "/a"},
            {"op": "frobnicate", "path": "/a"},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "copy", "path": "/a"},
            {"op": "add", "path": "a", "value": 1},
        ):
            with self.subTest(operation=operation):
                self.assert_fails({}, operation)  # type: ignore[arg-type]

    def test_patch_must_be_a_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
