import copy
import unittest

from repo_ready.json_patch_engine_d27o9b_125 import (
    JsonPatchError,
    JsonPatchTestError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class JsonPointerTestCase(unittest.TestCase):
    def test_parse_root_and_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0/"), ["a", "0", ""])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        # ~01 must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a", "/a~", "/a~2", 5):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)  # type: ignore[arg-type]

    def test_resolve_over_dicts_and_lists(self) -> None:
        doc = {"a/b": [1, {"m~n": "x"}], "": 0}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/m~0n"), "x")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_errors(self) -> None:
        doc = {"a": [1, 2], "s": "text"}
        for pointer in ("/missing", "/a/2", "/a/-", "/a/01", "/a/-1", "/s/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(doc, pointer)


class ApplyPatchTestCase(unittest.TestCase):
    def apply(self, doc: object, patch: list) -> object:
        original = copy.deepcopy(doc)
        result = apply_patch(doc, patch)
        self.assertEqual(doc, original, "input document was mutated")
        return result

    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        result = self.apply(
            doc,
            [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/b", "value": None},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4], "b": None})

    def test_add_replaces_root_and_existing_member(self) -> None:
        self.assertEqual(self.apply({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])
        self.assertEqual(self.apply({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})

    def test_add_value_is_copied(self) -> None:
        value = {"nested": []}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["nested"].append(1)
        self.assertEqual(value, {"nested": []})

    def test_remove(self) -> None:
        result = self.apply(
            {"a": [1, 2, 3], "b": 1},
            [{"op": "remove", "path": "/a/0"}, {"op": "remove", "path": "/b"}],
        )
        self.assertEqual(result, {"a": [2, 3]})

    def test_replace(self) -> None:
        result = self.apply(
            {"a": [1, 2], "b": 1},
            [{"op": "replace", "path": "/a/1", "value": 9}, {"op": "replace", "path": "/b", "value": "x"}],
        )
        self.assertEqual(result, {"a": [1, 9], "b": "x"})
        self.assertEqual(self.apply({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)

    def test_move(self) -> None:
        result = self.apply(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(self.apply({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy(self) -> None:
        result = self.apply({"a": {"b": [1]}}, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        self.assertIsNot(result["a"], result["c"])

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": "x"}], "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(self.apply(doc, patch), doc)

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_escaped_paths(self) -> None:
        result = self.apply(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "move", "from": "/m~0n", "path": "/x~1y"},
            ],
        )
        self.assertEqual(result, {"a/b": 10, "x/y": 2})

    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
            {"op": "add", "path": "/z", "value": 1},
        ]
        with self.assertRaises(JsonPatchTestError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, original)

    def test_rollback_after_failed_pointer(self) -> None:
        doc = {"a": [1]}
        with self.assertRaises(JsonPointerError):
            apply_patch(doc, [{"op": "add", "path": "/a/0", "value": 0}, {"op": "remove", "path": "/missing"}])
        self.assertEqual(doc, {"a": [1]})

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        patches = [
            {"op": "add", "path": "/a/3", "value": 0},
            {"op": "add", "path": "/a/01", "value": 0},
            {"op": "add", "path": "/a/x", "value": 0},
            {"op": "remove", "path": "/a/2"},
            {"op": "remove", "path": "/a/-"},
            {"op": "replace", "path": "/a/-", "value": 0},
        ]
        for operation in patches:
            with self.subTest(operation=operation), self.assertRaises(JsonPointerError):
                apply_patch(doc, [operation])

    def test_missing_parents(self) -> None:
        doc = {"a": 1, "list": []}
        patches = [
            {"op": "add", "path": "/missing/child", "value": 0},
            {"op": "add", "path": "/a/child", "value": 0},
            {"op": "copy", "from": "/a", "path": "/list/0/x"},
            {"op": "replace", "path": "/missing", "value": 0},
            {"op": "move", "from": "/missing", "path": "/b"},
        ]
        for operation in patches:
            with self.subTest(operation=operation), self.assertRaises(JsonPointerError):
                apply_patch(doc, [operation])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        for source, target in (("/a", "/a/b/c"), ("", "/a")):
            with self.subTest(source=source), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "move", "from": source, "path": target}])
        self.assertEqual(doc, {"a": {"b": {}}})
        # A sibling sharing a textual prefix is not a descendant.
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_malformed_operations(self) -> None:
        patches = [
            "not-a-list",
            ["not-an-object"],
            [{"op": "bogus", "path": "/a"}],
            [{"op": "add", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            [{"path": "/a"}],
            [{"op": "remove", "path": ""}],
            [{"op": "add", "path": "a", "value": 1}],
        ]
        for patch in patches:
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                apply_patch({"a": 1}, patch)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
