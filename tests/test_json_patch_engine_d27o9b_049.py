import copy
import unittest

from repo_ready.json_patch_engine_d27o9b_049 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_root_pointer_has_no_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_rejects_pointer_without_leading_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_rejects_invalid_escape(self) -> None:
        for pointer in ("/a~2", "/a~", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolves_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertEqual(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_resolve_errors(self) -> None:
        doc = {"list": [1, 2], "n": 3}
        for pointer in ("/missing", "/list/2", "/list/01", "/list/-", "/n/x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add_member_and_array_elements(self) -> None:
        doc = {"foo": ["bar", "baz"]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/new", "value": {"x": 1}},
                {"op": "add", "path": "/foo/1", "value": "qux"},
                {"op": "add", "path": "/foo/-", "value": "end"},
                {"op": "add", "path": "/foo/4", "value": "tail"},
            ],
        )
        self.assertEqual(result, {"foo": ["bar", "qux", "baz", "end", "tail"], "new": {"x": 1}})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        doc = {"a": 1, "b": [1, 2, 3]}
        result = apply_patch(
            doc, [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}]
        )
        self.assertEqual(result, {"b": [1, 3]})

    def test_replace(self) -> None:
        doc = {"a": 1, "b": [1, 2]}
        result = apply_patch(
            doc,
            [
                {"op": "replace", "path": "/a", "value": "x"},
                {"op": "replace", "path": "/b/0", "value": 9},
            ],
        )
        self.assertEqual(result, {"a": "x", "b": [9, 2]})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_move(self) -> None:
        doc = {"foo": {"bar": "baz", "waldo": "fred"}, "qux": {"corge": "grault"}}
        result = apply_patch(doc, [{"op": "move", "from": "/foo/waldo", "path": "/qux/thud"}])
        self.assertEqual(
            result, {"foo": {"bar": "baz"}, "qux": {"corge": "grault", "thud": "fred"}}
        )

    def test_move_array_element(self) -> None:
        doc = {"foo": ["all", "grass", "cows", "eat"]}
        result = apply_patch(doc, [{"op": "move", "from": "/foo/1", "path": "/foo/3"}])
        self.assertEqual(result, {"foo": ["all", "cows", "eat", "grass"]})

    def test_move_to_same_path_is_noop(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1}
        )

    def test_copy_is_independent(self) -> None:
        doc = {"a": {"x": [1]}}
        result = apply_patch(
            doc,
            [
                {"op": "copy", "from": "/a", "path": "/b"},
                {"op": "add", "path": "/b/x/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1, 2]}})

    def test_test_operation(self) -> None:
        doc = {"a": {"b": [1, 2.0]}, "c": "s"}
        patch = [
            {"op": "test", "path": "/a", "value": {"b": [1.0, 2]}},
            {"op": "test", "path": "/c", "value": "s"},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_escaped_paths(self) -> None:
        doc = {"a/b": {"m~n": 1}}
        result = apply_patch(
            doc,
            [
                {"op": "replace", "path": "/a~1b/m~0n", "value": 2},
                {"op": "add", "path": "/~0~1", "value": 3},
            ],
        )
        self.assertEqual(result, {"a/b": {"m~n": 2}, "~/": 3})


class TestAtomicity(unittest.TestCase):
    def test_input_is_not_mutated(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        result = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 3}])
        self.assertEqual(doc, snapshot)
        self.assertEqual(result["a"], [1, 2, 3])

    def test_failed_test_rolls_back_earlier_operations(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/0", "value": 0},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, snapshot)

    def test_value_is_copied_into_result(self) -> None:
        value = {"x": 1}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"] = 2
        self.assertEqual(value, {"x": 1})


class TestErrors(unittest.TestCase):
    def assert_fails(self, doc: object, patch: list) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for path in ("/a/3", "/a/01", "/a/-1", "/a/x", "/a/1.0"):
            with self.subTest(path=path):
                self.assert_fails(doc, [{"op": "add", "path": path, "value": 0}])
        for op in ("remove", "replace"):
            for path in ("/a/2", "/a/-"):
                with self.subTest(op=op, path=path):
                    self.assert_fails(doc, [{"op": op, "path": path, "value": 0}])

    def test_missing_parent(self) -> None:
        self.assert_fails({"a": {}}, [{"op": "add", "path": "/missing/child", "value": 1}])
        self.assert_fails({"a": 1}, [{"op": "add", "path": "/a/child", "value": 1}])

    def test_missing_target(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "remove", "path": "/b"}])
        self.assert_fails({"a": 1}, [{"op": "replace", "path": "/b", "value": 2}])
        self.assert_fails({"a": 1}, [{"op": "test", "path": "/b", "value": 1}])
        self.assert_fails({"a": 1}, [{"op": "copy", "from": "/b", "path": "/c"}])
        self.assert_fails({"a": 1}, [{"op": "move", "from": "/b", "path": "/c"}])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_fails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assert_fails(doc, [{"op": "move", "from": "", "path": "/a/x"}])

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_remove_root_is_rejected(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        for operation in (
            {"op": "frobnicate", "path": "/a"},
            {"path": "/a"},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/b"},
            {"op": "copy", "path": "/b"},
            {"op": "add", "path": "b", "value": 1},
            {"op": "add", "path": 5, "value": 1},
            "not an operation",
        ):
            with self.subTest(operation=operation):
                self.assert_fails(doc, [operation])

    def test_patch_must_be_a_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})


if __name__ == "__main__":
    unittest.main()
