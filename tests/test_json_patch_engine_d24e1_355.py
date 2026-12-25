import copy
import unittest

from repo_ready.json_patch_engine_d24e1_355 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class ParsePointerTestCase(unittest.TestCase):
    def test_root_and_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        # ~01 must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a", "/a~", "/a~2", "/~x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)
        with self.assertRaises(JsonPatchError):
            parse_pointer(5)  # type: ignore[arg-type]

    def test_resolve_over_dicts_and_lists(self) -> None:
        doc = {"a/b": [10, {"m~n": "x"}], "": 1}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/m~0n"), "x")
        self.assertEqual(resolve_pointer(doc, "/"), 1)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_errors(self) -> None:
        doc = {"a": [1, 2], "s": "text"}
        for pointer in ("/missing", "/a/2", "/a/01", "/a/-", "/a/-1", "/s/0"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(doc, pointer)


class ApplyPatchOperationsTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/b", "value": {"c": 1}},
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/a/4", "value": 5},
                {"op": "add", "path": "/b/c", "value": 9},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4, 5], "b": {"c": 9}})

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
            [
                {"op": "replace", "path": "/a", "value": "x"},
                {"op": "replace", "path": "/b/0", "value": 0},
            ],
        )
        self.assertEqual(result, {"a": "x", "b": [0, 2]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 2}]), 2)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"x": 1}, "b": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/x", "path": "/y"},
                {"op": "move", "from": "/b/0", "path": "/b/-"},
                {"op": "move", "from": "/a", "path": "/a"},
            ],
        )
        self.assertEqual(result, {"a": {}, "b": [2, 3, 1], "y": 1})

    def test_move_to_sibling_with_shared_prefix(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"x": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/b"},
                {"op": "add", "path": "/b/x/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1, 2]}})

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": None}], "t": True, "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": None}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/t", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        for path, value in (("/t", 1), ("/n", True), ("/a", [1])):
            with self.subTest(path=path):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_escaped_paths(self) -> None:
        result = apply_patch(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "move", "from": "/m~0n", "path": "/~0~1"},
            ],
        )
        self.assertEqual(result, {"a/b": 10, "~/": 2})


class AtomicityTestCase(unittest.TestCase):
    def test_failed_test_rolls_back_earlier_operations(self) -> None:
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

    def test_success_does_not_mutate_input_or_alias_values(self) -> None:
        doc = {"a": [1]}
        value = {"nested": [1]}
        patch = [{"op": "add", "path": "/v", "value": value}]
        snapshot = copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        result["v"]["nested"].append(2)
        result["a"].append(2)
        self.assertEqual(doc, {"a": [1]})
        self.assertEqual(patch, snapshot)


class EdgeErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, doc: object, patch: list, message: str) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaisesRegex(JsonPatchError, message):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        cases = [
            ({"op": "add", "path": "/a/3", "value": 0}, "out of range"),
            ({"op": "add", "path": "/a/01", "value": 0}, "invalid array index"),
            ({"op": "add", "path": "/a/-1", "value": 0}, "invalid array index"),
            ({"op": "remove", "path": "/a/2"}, "out of range"),
            ({"op": "remove", "path": "/a/-"}, "invalid array index"),
            ({"op": "replace", "path": "/a/x", "value": 0}, "invalid array index"),
        ]
        for operation, message in cases:
            with self.subTest(operation=operation):
                self.assertPatchFails(doc, [operation], message)

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {"b": 1}, "s": "text"}
        cases = [
            ({"op": "add", "path": "/x/y", "value": 0}, "not found"),
            ({"op": "add", "path": "/s/0", "value": 0}, "not a container"),
            ({"op": "remove", "path": "/a/missing"}, "not found"),
            ({"op": "replace", "path": "/missing", "value": 0}, "not found"),
            ({"op": "copy", "from": "/missing", "path": "/c"}, "not found"),
            ({"op": "move", "from": "/a/b", "path": "/x/y"}, "not found"),
        ]
        for operation, message in cases:
            with self.subTest(operation=operation):
                self.assertPatchFails(doc, [operation], message)

    def test_move_into_own_descendant(self) -> None:
        self.assertPatchFails(
            {"a": {"b": {}}},
            [{"op": "move", "from": "/a", "path": "/a/b/c"}],
            "own child",
        )

    def test_remove_root(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": ""}], "root")

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        cases = [
            ("not an op", "must be an object"),
            ({"op": "frobnicate", "path": "/a"}, "unknown op"),
            ({"path": "/a"}, "unknown op"),
            ({"op": "add", "value": 1}, "requires 'path'"),
            ({"op": "add", "path": "/b"}, "requires 'value'"),
            ({"op": "copy", "path": "/b"}, "requires 'from'"),
            ({"op": "add", "path": "b", "value": 1}, "start with '/'"),
            ({"op": "add", "path": "/b~2", "value": 1}, "invalid '~' escape"),
        ]
        for operation, message in cases:
            with self.subTest(operation=operation):
                self.assertPatchFails(doc, [operation], message)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, {"op": "add"})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
