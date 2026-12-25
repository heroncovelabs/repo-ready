import copy
import unittest

from repo_ready.json_patch_engine_d25o1_117 import (
    JsonPatchError,
    JsonPatchTestError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


def _op(op, path, **members):
    # "from" is a keyword, so it is passed as "from_".
    return {"op": op, "path": path, **{k.rstrip("_"): v for k, v in members.items()}}


class TestPointer(unittest.TestCase):
    def test_rfc6901_examples(self):
        document = {
            "foo": ["bar", "baz"],
            "": 0,
            "a/b": 1,
            "c%d": 2,
            "e^f": 3,
            "g|h": 4,
            "i\\j": 5,
            'k"l': 6,
            " ": 7,
            "m~n": 8,
        }
        original = copy.deepcopy(document)
        self.assertIs(resolve_pointer(document, ""), document)
        expected = {
            "/foo": ["bar", "baz"],
            "/foo/0": "bar",
            "/": 0,
            "/a~1b": 1,
            "/c%d": 2,
            "/e^f": 3,
            "/g|h": 4,
            "/i\\j": 5,
            '/k"l': 6,
            "/ ": 7,
            "/m~0n": 8,
        }
        for pointer, value in expected.items():
            with self.subTest(pointer=pointer):
                self.assertEqual(resolve_pointer(document, pointer), value)
        self.assertEqual(document, original)

    def test_unescaping_order(self):
        self.assertEqual(parse_pointer("/~01/~10/~00"), ("~1", "/0", "~0"))
        self.assertEqual(parse_pointer(""), ())
        self.assertEqual(parse_pointer("/a//"), ("a", "", ""))

    def test_malformed_pointers(self):
        for pointer in ("a", "a/b", "#/a", "/~", "/a~", "/~2", "/~/a", None, 1, ["a"]):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_unresolvable_pointers(self):
        document = {"a": [1, 2], "s": "text", "n": None}
        for pointer in ("/x", "/x/y", "/a/2", "/a/-", "/a/0/b", "/s/0", "/n/a"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(document, pointer)

    def test_numeric_tokens_are_plain_keys_in_objects(self):
        self.assertEqual(resolve_pointer({"01": {"-": 5}}, "/01/-"), 5)


class TestOperations(unittest.TestCase):
    def _check(self, document, patch, expected):
        original = copy.deepcopy(document)
        self.assertEqual(apply_patch(document, patch), expected)
        self.assertEqual(document, original)

    def test_add(self):
        cases = [
            ({"a": 1}, "/b", {"a": 1, "b": 9}),
            ({"a": 1}, "/a", {"a": 9}),
            ([1, 2], "/0", [9, 1, 2]),
            ([1, 2], "/1", [1, 9, 2]),
            ([1, 2], "/2", [1, 2, 9]),
            ([1, 2], "/-", [1, 2, 9]),
            ([], "/0", [9]),
            ({"a": 1}, "", 9),
            ({}, "/a~1b", {"a/b": 9}),
            ({}, "/m~0n", {"m~n": 9}),
        ]
        for document, path, expected in cases:
            with self.subTest(document=document, path=path):
                self._check(document, [_op("add", path, value=9)], expected)

    def test_add_null_value(self):
        self._check({}, [_op("add", "/a", value=None)], {"a": None})

    def test_remove(self):
        self._check({"a": 1, "b": 2}, [_op("remove", "/a")], {"b": 2})
        self._check({"a": [1, 2, 3]}, [_op("remove", "/a/1")], {"a": [1, 3]})

    def test_replace(self):
        self._check({"a": 1}, [_op("replace", "/a", value=[2])], {"a": [2]})
        self._check([1, 2], [_op("replace", "/1", value=3)], [1, 3])
        self._check({"a": 1}, [_op("replace", "", value=[])], [])

    def test_move(self):
        self._check(
            {"a": {"x": 1}, "b": {}}, [_op("move", "/b/y", from_="/a/x")], {"a": {}, "b": {"y": 1}}
        )
        self._check([1, 2, 3], [_op("move", "/2", from_="/0")], [2, 3, 1])
        self._check([1, 2, 3], [_op("move", "/-", from_="/0")], [2, 3, 1])
        self._check({"a": {"b": 1}}, [_op("move", "", from_="/a")], {"b": 1})
        self._check({"a": {"b": 1}}, [_op("move", "/a", from_="/a/b")], {"a": 1})

    def test_move_target_index_is_checked_after_removal(self):
        with self.assertRaises(JsonPointerError):
            apply_patch([1, 2, 3], [_op("move", "/3", from_="/0")])

    def test_move_onto_itself(self):
        self._check({"a": 1}, [_op("move", "/a", from_="/a")], {"a": 1})
        self._check({"a": 1}, [_op("move", "", from_="")], {"a": 1})
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [_op("move", "/a", from_="/a")])

    def test_copy_is_independent_of_its_source(self):
        self._check(
            {"a": [1]},
            [_op("copy", "/b", from_="/a"), _op("add", "/b/-", value=2)],
            {"a": [1], "b": [1, 2]},
        )

    def test_copy_into_own_descendant_is_allowed(self):
        self._check({"a": {}}, [_op("copy", "/a/b", from_="/a")], {"a": {"b": {}}})

    def test_test_success(self):
        document = {"a": {"x": [1, None], "y": "s"}}
        self._check(document, [_op("test", "/a", value={"y": "s", "x": [1.0, None]})], document)
        self._check(document, [_op("test", "", value=document)], document)

    def test_test_failure(self):
        cases = [
            (1, 2),
            (1, "1"),
            (1, True),
            (False, 0),
            (None, False),
            ([1], [True]),
            ([1, 2], [2, 1]),
            ([1], [1, 2]),
            ({"k": 0}, {"k": False}),
            ({"k": 0}, {"j": 0}),
            ({}, []),
        ]
        for actual, expected in cases:
            with self.subTest(actual=actual, expected=expected):
                with self.assertRaises(JsonPatchTestError):
                    apply_patch({"a": actual}, [_op("test", "/a", value=expected)])

    def test_operations_apply_in_order(self):
        self._check(
            {"a": 1},
            [
                _op("add", "/list", value=[]),
                _op("add", "/list/-", value="x"),
                _op("move", "/list/0", from_="/a"),
                _op("test", "/list", value=[1, "x"]),
            ],
            {"list": [1, "x"]},
        )

    def test_unknown_members_are_ignored(self):
        self._check({"a": 1}, [_op("remove", "/a", value=1, from_=3, xyz=2)], {})


class TestIsolationAndRollback(unittest.TestCase):
    def test_failed_test_rolls_back_every_operation(self):
        document = {"a": {"b": [1, 2]}, "c": 3}
        original = copy.deepcopy(document)
        patch = [
            _op("add", "/a/b/-", value=3),
            _op("replace", "/c", value=4),
            _op("copy", "/d", from_="/a"),
            _op("move", "/e", from_="/c"),
            _op("remove", "/a/b/0"),
            _op("test", "/e", value="wrong"),
        ]
        original_patch = copy.deepcopy(patch)
        with self.assertRaises(JsonPatchTestError) as caught:
            apply_patch(document, patch)
        self.assertEqual(caught.exception.index, 5)
        self.assertIn("operation 5", str(caught.exception))
        self.assertEqual(document, original)
        self.assertEqual(patch, original_patch)

    def test_any_failing_operation_rolls_back(self):
        failures = [
            _op("add", "/x/y", value=1),
            _op("remove", "/x"),
            _op("replace", "/x", value=1),
            _op("move", "/y", from_="/x"),
            _op("move", "/x/y", from_="/a"),
            _op("copy", "/y", from_="/x"),
            _op("test", "/x", value=1),
        ]
        for failure in failures:
            with self.subTest(failure=failure):
                document = {"a": [1]}
                with self.assertRaises(JsonPatchError) as caught:
                    apply_patch(document, [_op("add", "/a/-", value=2), failure])
                self.assertEqual(caught.exception.index, 1)
                self.assertEqual(document, {"a": [1]})

    def test_result_shares_nothing_with_inputs(self):
        document = {"a": [1]}
        patch = [_op("add", "/b", value=[2]), _op("add", "/b/-", value=3)]
        result = apply_patch(document, patch)
        result["a"].append("x")
        result["b"].append("y")
        self.assertEqual(document, {"a": [1]})
        self.assertEqual(patch[0]["value"], [2])

    def test_empty_patch_returns_a_copy(self):
        document = {"a": [1]}
        result = apply_patch(document, [])
        self.assertEqual(result, document)
        self.assertIsNot(result, document)
        self.assertIsNot(result["a"], document["a"])

    def test_containers_shared_within_the_document_are_patched_separately(self):
        shared = [1]
        result = apply_patch({"a": shared, "b": shared}, [_op("add", "/a/-", value=2)])
        self.assertEqual(result, {"a": [1, 2], "b": [1]})


class TestEdgeErrors(unittest.TestCase):
    def test_invalid_array_indices(self):
        tokens = ("-1", "01", "00", "+1", "1.0", "1e0", " 1", "1\n", "", "x", "\u0661", "9", "9" * 5000)
        for token in tokens:
            for operation in (
                _op("add", f"/a/{token}", value=0),
                _op("remove", f"/a/{token}"),
                _op("replace", f"/a/{token}", value=0),
                _op("test", f"/a/{token}", value=0),
                _op("copy", "/b", from_=f"/a/{token}"),
                _op("move", "/b", from_=f"/a/{token}"),
            ):
                with self.subTest(token=token[:10], op=operation["op"]):
                    with self.assertRaises(JsonPointerError):
                        apply_patch({"a": [1, 2]}, [operation])

    def test_index_bounds(self):
        for operation in (
            _op("add", "/3", value=0),
            _op("remove", "/2"),
            _op("replace", "/2", value=0),
            _op("remove", "/-"),
            _op("replace", "/-", value=0),
        ):
            with self.subTest(operation=operation), self.assertRaises(JsonPointerError):
                apply_patch([1, 2], [operation])

    def test_missing_or_scalar_parent(self):
        for path in ("/x/y", "/a/b/c", "/s/0", "/n/k"):
            with self.subTest(path=path), self.assertRaises(JsonPointerError):
                apply_patch({"a": {}, "s": "text", "n": None}, [_op("add", path, value=1)])

    def test_move_into_own_descendant(self):
        for source, path in (("/a", "/a/b"), ("/a", "/a/b/c"), ("", "/a"), ("/a~1b", "/a~1b/c")):
            with self.subTest(source=source, path=path):
                with self.assertRaisesRegex(JsonPatchError, "own descendant"):
                    apply_patch({"a": {"b": {}}, "a/b": {}}, [_op("move", path, from_=source)])

    def test_move_to_sibling_with_common_text_prefix(self):
        self.assertEqual(
            apply_patch({"a": 1, "ab": {}}, [_op("move", "/ab/c", from_="/a")]), {"ab": {"c": 1}}
        )

    def test_remove_whole_document(self):
        with self.assertRaisesRegex(JsonPatchError, "whole document"):
            apply_patch({"a": 1}, [_op("remove", "")])

    def test_malformed_operations(self):
        operations = [
            "remove",
            None,
            {},
            {"path": "/a"},
            {"op": "remove"},
            _op("merge", "/a"),
            _op("ADD", "/a", value=1),
            _op(["add"], "/a", value=1),
            _op("add", "/a"),
            _op("replace", "/a"),
            _op("test", "/a"),
            _op("move", "/b"),
            _op("copy", "/b"),
            _op("remove", None),
            _op("remove", "a"),
            _op("copy", "/b", from_="a"),
            _op("remove", "/~2"),
        ]
        for operation in operations:
            with self.subTest(operation=operation):
                with self.assertRaises(JsonPatchError) as caught:
                    apply_patch({"a": 1}, [operation])
                self.assertEqual(caught.exception.index, 0)

    def test_patch_must_be_an_array(self):
        for patch in (None, "[]", {"op": "remove", "path": "/a"}):
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError) as caught:
                apply_patch({"a": 1}, patch)
            self.assertIsNone(caught.exception.index)


if __name__ == "__main__":
    unittest.main()
