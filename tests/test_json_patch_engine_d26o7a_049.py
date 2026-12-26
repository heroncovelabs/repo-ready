import copy
import unittest

from repo_ready.json_patch_engine_d26o7a_049 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class ParsePointerTestCase(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_empty_tokens_are_kept(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a//b"), ["a", "", "b"])

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_rejects_invalid_escape(self) -> None:
        for pointer in ("/a~2", "/a~", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer(None)  # type: ignore[arg-type]


class ResolvePointerTestCase(unittest.TestCase):
    def setUp(self) -> None:
        # Document from RFC 6901 section 5.
        self.doc = {
            "foo": ["bar", "baz"],
            "": 0,
            "a/b": 1,
            "m~n": 8,
            " ": 7,
        }

    def test_rfc_6901_examples(self) -> None:
        snapshot = copy.deepcopy(self.doc)
        self.assertEqual(resolve_pointer(self.doc, ""), self.doc)
        self.assertEqual(resolve_pointer(self.doc, "/foo"), ["bar", "baz"])
        self.assertEqual(resolve_pointer(self.doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(self.doc, "/"), 0)
        self.assertEqual(resolve_pointer(self.doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(self.doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(self.doc, "/ "), 7)
        self.assertEqual(self.doc, snapshot)

    def test_invalid_references(self) -> None:
        for pointer in ("/missing", "/foo/2", "/foo/-", "/foo/01", "/foo/-1", "/foo/x", "/a~1b/c"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(self.doc, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add_object_member_and_array_element(self) -> None:
        doc = {"foo": ["bar", "baz"]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/qux", "value": 1},
                {"op": "add", "path": "/foo/1", "value": "mid"},
                {"op": "add", "path": "/foo/-", "value": "end"},
                {"op": "add", "path": "/foo/4", "value": "last"},
            ],
        )
        self.assertEqual(result, {"foo": ["bar", "mid", "baz", "end", "last"], "qux": 1})
        self.assertEqual(doc, {"foo": ["bar", "baz"]})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_value_is_copied(self) -> None:
        value = {"nested": []}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["nested"].append(1)
        self.assertEqual(value, {"nested": []})

    def test_remove(self) -> None:
        doc = {"a": 1, "b": [1, 2, 3]}
        result = apply_patch(
            doc, [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}]
        )
        self.assertEqual(result, {"b": [1, 3]})
        self.assertEqual(doc, {"a": 1, "b": [1, 2, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2]},
            [
                {"op": "replace", "path": "/a", "value": "x"},
                {"op": "replace", "path": "/b/0", "value": 9},
            ],
        )
        self.assertEqual(result, {"a": "x", "b": [9, 2]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_move(self) -> None:
        result = apply_patch(
            {"foo": {"bar": "baz", "waldo": "fred"}, "qux": {"corge": "grault"}},
            [{"op": "move", "from": "/foo/waldo", "path": "/qux/thud"}],
        )
        self.assertEqual(
            result,
            {"foo": {"bar": "baz"}, "qux": {"corge": "grault", "thud": "fred"}},
        )

    def test_move_array_element(self) -> None:
        result = apply_patch(
            {"foo": ["all", "grass", "cows", "eat"]},
            [{"op": "move", "from": "/foo/1", "path": "/foo/3"}],
        )
        self.assertEqual(result, {"foo": ["all", "cows", "eat", "grass"]})

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(
            apply_patch({"a": [1]}, [{"op": "move", "from": "/a", "path": "/a"}]),
            {"a": [1]},
        )

    def test_move_to_sibling_with_shared_prefix(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}]),
            {"ab": 1},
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

    def test_test_operation_passes(self) -> None:
        doc = {"baz": "qux", "foo": ["a", 2, "c"], "n": 1}
        patch = [
            {"op": "test", "path": "/baz", "value": "qux"},
            {"op": "test", "path": "/foo/1", "value": 2},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "", "value": copy.deepcopy(doc)},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_operation_fails(self) -> None:
        cases = [
            ({"a": "x"}, "/a", "y"),
            ({"a": 1}, "/a", True),
            ({"a": False}, "/a", 0),
            ({"a": [1, 2]}, "/a", [1]),
            ({"a": {"k": 1}}, "/a", {"k": 1, "j": 2}),
            ({"a": "1"}, "/a", 1),
        ]
        for doc, path, value in cases:
            with self.subTest(doc=doc, value=value), self.assertRaises(JsonPatchError):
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
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 3: test failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failed_later_operation_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": 1}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [
                    {"op": "move", "from": "/a/b", "path": "/c"},
                    {"op": "remove", "path": "/missing"},
                ],
            )
        self.assertEqual(doc, snapshot)

    def test_patch_is_not_mutated(self) -> None:
        patch = [{"op": "add", "path": "/a", "value": {"k": []}}]
        snapshot = copy.deepcopy(patch)
        result = apply_patch({}, patch)
        result["a"]["k"].append(1)
        self.assertEqual(patch, snapshot)


class EdgeErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, doc, patch) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for op in (
            {"op": "add", "path": "/a/3", "value": 0},
            {"op": "add", "path": "/a/01", "value": 0},
            {"op": "add", "path": "/a/-1", "value": 0},
            {"op": "add", "path": "/a/x", "value": 0},
            {"op": "remove", "path": "/a/2"},
            {"op": "remove", "path": "/a/-"},
            {"op": "replace", "path": "/a/2", "value": 0},
            {"op": "replace", "path": "/a/-", "value": 0},
            {"op": "copy", "from": "/a/-", "path": "/b"},
        ):
            with self.subTest(op=op):
                self.assertPatchFails(doc, [op])

    def test_missing_parents(self) -> None:
        doc = {"a": {"b": 1}, "s": "text"}
        for op in (
            {"op": "add", "path": "/missing/child", "value": 0},
            {"op": "add", "path": "/s/child", "value": 0},
            {"op": "add", "path": "/a/b/c", "value": 0},
            {"op": "remove", "path": "/missing/child"},
            {"op": "replace", "path": "/missing", "value": 0},
            {"op": "copy", "from": "/a/b", "path": "/missing/child"},
            {"op": "move", "from": "/a/b", "path": "/missing/child"},
            {"op": "move", "from": "/missing", "path": "/x"},
        ):
            with self.subTest(op=op):
                self.assertPatchFails(doc, [op])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {"c": 1}}, "list": [[0]]}
        self.assertPatchFails(doc, [{"op": "move", "from": "/a", "path": "/a/b/x"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "/a/b", "path": "/a/b/c"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "/list/0", "path": "/list/0/-"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "", "path": "/a"}])

    def test_remove_root_is_rejected(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        for patch in (
            [{"op": "bogus", "path": "/a"}],
            [{"path": "/a"}],
            [{"op": "add", "path": "/b"}],
            [{"op": "replace", "path": "/a"}],
            [{"op": "test", "path": "/a"}],
            [{"op": "move", "path": "/b"}],
            [{"op": "copy", "path": "/b"}],
            [{"op": "remove"}],
            [{"op": "add", "path": "b", "value": 1}],
            [{"op": "remove", "path": 3}],
            ["remove"],
        ):
            with self.subTest(patch=patch):
                self.assertPatchFails(doc, patch)

    def test_patch_must_be_a_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
