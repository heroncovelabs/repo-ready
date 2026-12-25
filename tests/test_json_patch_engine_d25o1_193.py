import copy
import unittest

from repo_ready.json_patch_engine_d25o1_193 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_parse_root_and_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        # ~01 decodes to "~1", not "/": ~0 is applied without re-scanning.
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_rejects_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~", "/a~2", "/~x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)

    def test_resolve_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertEqual(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_resolve_errors(self) -> None:
        doc = {"foo": ["bar"], "n": 1}
        for pointer in ("/missing", "/foo/1", "/foo/-", "/foo/01", "/foo/x", "/n/0"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(doc, pointer)


class OperationsTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"foo": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/bar", "value": {"x": 1}},
                {"op": "add", "path": "/foo/1", "value": 2},
                {"op": "add", "path": "/foo/-", "value": 4},
                {"op": "add", "path": "/foo/4", "value": 5},
            ],
        )
        self.assertEqual(result, {"foo": [1, 2, 3, 4, 5], "bar": {"x": 1}})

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
            [
                {"op": "replace", "path": "/a", "value": "x"},
                {"op": "replace", "path": "/b/0", "value": 9},
            ],
        )
        self.assertEqual(result, {"a": "x", "b": [9, 2]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)

    def test_move(self) -> None:
        result = apply_patch(
            {"foo": {"bar": "baz", "waldo": "fred"}, "qux": {"corge": "grault"}},
            [{"op": "move", "from": "/foo/waldo", "path": "/qux/thud"}],
        )
        self.assertEqual(
            result,
            {"foo": {"bar": "baz"}, "qux": {"corge": "grault", "thud": "fred"}},
        )
        result = apply_patch(
            {"foo": ["all", "grass", "cows", "eat"]},
            [{"op": "move", "from": "/foo/1", "path": "/foo/3"}],
        )
        self.assertEqual(result, {"foo": ["all", "cows", "eat", "grass"]})

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a"}]),
            {"a": {"b": 1}},
        )

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"x": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/b"},
                {"op": "add", "path": "/b/x/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1, 2]}})

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": None}], "n": 1, "t": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": None}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/t", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        for path, value in (("/n", True), ("/t", 1), ("/n", "1"), ("/a", [1])):
            with self.subTest(path=path, value=value):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_escaped_paths_in_operations(self) -> None:
        result = apply_patch(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "move", "from": "/m~0n", "path": "/x~1y"},
            ],
        )
        self.assertEqual(result, {"a/b": 10, "x/y": 2})

    def test_input_and_values_not_mutated(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        value = {"nested": [1]}
        snapshot = copy.deepcopy(doc)
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/-", "value": value},
                {"op": "remove", "path": "/b/c"},
            ],
        )
        result["a"][2]["nested"].append(2)
        self.assertEqual(doc, snapshot)
        self.assertEqual(value, {"nested": [1]})


class AtomicityTestCase(unittest.TestCase):
    def test_rollback_after_failed_test_op(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 3: test failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_rollback_after_failed_later_op(self) -> None:
        doc = {"a": {"b": 1}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [
                    {"op": "remove", "path": "/a/b"},
                    {"op": "add", "path": "/missing/child", "value": 1},
                ],
            )
        self.assertEqual(doc, snapshot)


class EdgeErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, doc: object, patch: list) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for patch in (
            [{"op": "add", "path": "/a/3", "value": 0}],
            [{"op": "add", "path": "/a/01", "value": 0}],
            [{"op": "add", "path": "/a/-1", "value": 0}],
            [{"op": "add", "path": "/a/x", "value": 0}],
            [{"op": "remove", "path": "/a/2"}],
            [{"op": "remove", "path": "/a/-"}],
            [{"op": "replace", "path": "/a/2", "value": 0}],
            [{"op": "copy", "from": "/a/-", "path": "/b"}],
        ):
            with self.subTest(patch=patch):
                self.assertPatchFails(doc, patch)

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {"b": 1}, "s": "text"}
        for patch in (
            [{"op": "add", "path": "/x/y", "value": 0}],
            [{"op": "add", "path": "/s/0", "value": 0}],
            [{"op": "remove", "path": "/a/missing"}],
            [{"op": "replace", "path": "/missing", "value": 0}],
            [{"op": "move", "from": "/missing", "path": "/z"}],
            [{"op": "copy", "from": "/a/b", "path": "/x/y"}],
            [{"op": "test", "path": "/missing", "value": None}],
        ):
            with self.subTest(patch=patch):
                self.assertPatchFails(doc, patch)

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {"c": 1}}}
        self.assertPatchFails(doc, [{"op": "move", "from": "/a", "path": "/a/b/d"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "", "path": "/a/x"}])
        # A sibling sharing a string prefix is not a descendant.
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        for patch in (
            [{"op": "bogus", "path": "/a"}],
            [{"path": "/a"}],
            [{"op": "add", "value": 1}],
            [{"op": "add", "path": "/b"}],
            [{"op": "move", "path": "/b"}],
            [{"op": "add", "path": "b", "value": 1}],
            ["not an object"],
            [{"op": "remove", "path": ""}],
        ):
            with self.subTest(patch=patch):
                self.assertPatchFails(doc, patch)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, {"op": "remove", "path": "/a"})


if __name__ == "__main__":
    unittest.main()
