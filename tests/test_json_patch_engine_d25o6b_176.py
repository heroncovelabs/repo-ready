import copy
import unittest
from typing import Any

from repo_ready.json_patch_engine_d25o6b_176 import (
    JsonPatchError,
    JsonPatchTestError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class JsonPatchTestCase(unittest.TestCase):
    def check(self, document: Any, patch: list, expected: Any) -> None:
        """Apply *patch*, checking the result and that the inputs are untouched."""
        before = copy.deepcopy((document, patch))
        self.assertEqual(apply_patch(document, patch), expected)
        self.assertEqual((document, patch), before)

    def check_error(
        self,
        document: Any,
        patch: list,
        message: str,
        error: type[JsonPatchError] = JsonPatchError,
    ) -> JsonPatchError:
        before = copy.deepcopy((document, patch))
        with self.assertRaisesRegex(error, message) as caught:
            apply_patch(document, patch)
        self.assertEqual((document, patch), before)
        return caught.exception


class TestPointer(unittest.TestCase):
    def test_rfc6901_examples(self) -> None:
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
        cases = {
            "": document,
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
        for pointer, expected in cases.items():
            with self.subTest(pointer=pointer):
                self.assertEqual(resolve_pointer(document, pointer), expected)

    def test_unescaping_order(self) -> None:
        self.assertEqual(parse_pointer("/~01/~10/~0~1"), ("~1", "/0", "~/"))

    def test_empty_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), ())
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("/a//"), ("a", "", ""))

    def test_malformed_pointers(self) -> None:
        for pointer in ("a", "a/b", "#/a", "/~", "/a~", "/~2", "/~/a", None, 1):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    parse_pointer(pointer)  # type: ignore[arg-type]

    def test_unresolvable_pointers(self) -> None:
        document = {"list": [1, 2], "text": "abc", "none": None}
        for pointer in (
            "/missing",
            "/missing/child",
            "/list/2",
            "/list/-",
            "/list/-1",
            "/text/0",
            "/none/a",
        ):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    resolve_pointer(document, pointer)


class TestAdd(JsonPatchTestCase):
    def test_object_member(self) -> None:
        self.check({}, [{"op": "add", "path": "/a", "value": None}], {"a": None})

    def test_existing_member_is_replaced(self) -> None:
        self.check({"a": 1}, [{"op": "add", "path": "/a", "value": 2}], {"a": 2})

    def test_array_positions(self) -> None:
        for token, expected in (
            ("0", ["x", 1, 2]),
            ("1", [1, "x", 2]),
            ("2", [1, 2, "x"]),
            ("-", [1, 2, "x"]),
        ):
            with self.subTest(token=token):
                patch = [{"op": "add", "path": f"/{token}", "value": "x"}]
                self.check([1, 2], patch, expected)

    def test_dash_and_digits_are_plain_object_keys(self) -> None:
        self.check(
            {},
            [
                {"op": "add", "path": "/-", "value": 1},
                {"op": "add", "path": "/01", "value": 2},
            ],
            {"-": 1, "01": 2},
        )

    def test_root(self) -> None:
        self.check({"a": 1}, [{"op": "add", "path": "", "value": [1]}], [1])

    def test_missing_or_scalar_parent(self) -> None:
        for path in ("/missing/b", "/a/b"):
            with self.subTest(path=path):
                patch = [{"op": "add", "path": path, "value": 1}]
                self.check_error({"a": 1}, patch, "", JsonPointerError)


class TestRemove(JsonPatchTestCase):
    def test_member_and_element(self) -> None:
        self.check(
            {"a": 1, "b": [1, 2, 3]},
            [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}],
            {"b": [1, 3]},
        )

    def test_missing_target(self) -> None:
        self.check_error({}, [{"op": "remove", "path": "/a"}], "does not exist")

    def test_scalar_parent(self) -> None:
        self.check_error({"a": 1}, [{"op": "remove", "path": "/a/b"}], "neither")

    def test_root(self) -> None:
        self.check_error({}, [{"op": "remove", "path": ""}], "whole document")


class TestReplace(JsonPatchTestCase):
    def test_member_element_and_root(self) -> None:
        self.check(
            {"a": 1, "b": [1, 2]},
            [
                {"op": "replace", "path": "/a", "value": {"x": 1}},
                {"op": "replace", "path": "/b/1", "value": 9},
            ],
            {"a": {"x": 1}, "b": [1, 9]},
        )
        self.check({"a": 1}, [{"op": "replace", "path": "", "value": 5}], 5)

    def test_missing_target(self) -> None:
        for path in ("/x", "/b/1", "/b/-"):
            with self.subTest(path=path):
                patch = [{"op": "replace", "path": path, "value": 1}]
                self.check_error({"b": [1]}, patch, "", JsonPointerError)


class TestMove(JsonPatchTestCase):
    def test_between_objects(self) -> None:
        self.check(
            {"foo": {"bar": 1, "baz": 2}, "qux": {}},
            [{"op": "move", "from": "/foo/baz", "path": "/qux/thud"}],
            {"foo": {"bar": 1}, "qux": {"thud": 2}},
        )

    def test_array_target_is_resolved_after_removal(self) -> None:
        document = ["a", "b", "c"]
        self.check(
            document, [{"op": "move", "from": "/0", "path": "/2"}], ["b", "c", "a"]
        )
        self.check_error(
            document, [{"op": "move", "from": "/0", "path": "/3"}], "out of range"
        )

    def test_into_own_descendant(self) -> None:
        for source, path in (("/a", "/a/b"), ("/a", "/a/b/c"), ("", "/a")):
            with self.subTest(source=source, path=path):
                self.check_error(
                    {"a": {"b": {}}},
                    [{"op": "move", "from": source, "path": path}],
                    "own descendant",
                )

    def test_shared_name_prefix_is_not_a_descendant(self) -> None:
        self.check(
            {"a": 1, "ab": {}},
            [{"op": "move", "from": "/a", "path": "/ab/c"}],
            {"ab": {"c": 1}},
        )

    def test_onto_ancestor_and_root(self) -> None:
        document = {"a": {"b": 1}}
        self.check(document, [{"op": "move", "from": "/a/b", "path": "/a"}], {"a": 1})
        self.check(document, [{"op": "move", "from": "/a", "path": ""}], {"b": 1})

    def test_onto_itself(self) -> None:
        self.check({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}], {"a": 1})
        self.check_error(
            {}, [{"op": "move", "from": "/a", "path": "/a"}], "does not exist"
        )

    def test_missing_source(self) -> None:
        self.check_error(
            {}, [{"op": "move", "from": "/a", "path": "/b"}], "does not exist"
        )


class TestCopy(JsonPatchTestCase):
    def test_copy_is_independent(self) -> None:
        self.check(
            {"a": [1]},
            [
                {"op": "copy", "from": "/a", "path": "/b"},
                {"op": "add", "path": "/b/-", "value": 2},
            ],
            {"a": [1], "b": [1, 2]},
        )

    def test_into_own_descendant_is_allowed(self) -> None:
        self.check(
            {"a": {"x": 1}},
            [{"op": "copy", "from": "/a", "path": "/a/b"}],
            {"a": {"x": 1, "b": {"x": 1}}},
        )

    def test_missing_source(self) -> None:
        self.check_error(
            {}, [{"op": "copy", "from": "/a", "path": "/b"}], "does not exist"
        )


class TestTest(JsonPatchTestCase):
    def test_equal_values(self) -> None:
        for actual, expected in (
            (1, 1.0),
            ("a", "a"),
            (None, None),
            (True, True),
            ([1, {"a": 2}], [1, {"a": 2}]),
            ({"a": 1, "b": 2}, {"b": 2, "a": 1}),
        ):
            with self.subTest(actual=actual, expected=expected):
                patch = [{"op": "test", "path": "/v", "value": expected}]
                self.check({"v": actual}, patch, {"v": actual})

    def test_different_values(self) -> None:
        for actual, expected in (
            (1, "1"),
            (1, True),
            (False, 0),
            (None, False),
            ([1], [True]),
            ([1, 2], [2, 1]),
            ([1], [1, 2]),
            ({"a": 0}, {"a": False}),
            ({"a": 1}, {"a": 1, "b": 2}),
            ([], {}),
        ):
            with self.subTest(actual=actual, expected=expected):
                patch = [{"op": "test", "path": "/v", "value": expected}]
                self.check_error(
                    {"v": actual}, patch, "test failed", JsonPatchTestError
                )

    def test_missing_target(self) -> None:
        self.check_error(
            {}, [{"op": "test", "path": "/a", "value": None}], "does not exist"
        )


class TestAtomicity(JsonPatchTestCase):
    def test_rollback_after_failed_test(self) -> None:
        document = {"a": {"b": [1, 2]}, "c": 3, "d": 4}
        error = self.check_error(
            document,
            [
                {"op": "add", "path": "/a/b/-", "value": 3},
                {"op": "remove", "path": "/c"},
                {"op": "replace", "path": "/a/b/0", "value": 0},
                {"op": "move", "from": "/d", "path": "/a/d"},
                {"op": "copy", "from": "/a", "path": "/e"},
                {"op": "test", "path": "/a/b/0", "value": 1},
            ],
            "^operation 5: test failed",
            JsonPatchTestError,
        )
        self.assertEqual(error.index, 5)
        self.assertEqual(document, {"a": {"b": [1, 2]}, "c": 3, "d": 4})

    def test_rollback_when_move_fails_after_removal(self) -> None:
        self.check_error(
            {"a": 1}, [{"op": "move", "from": "/a", "path": "/x/y"}], "does not exist"
        )

    def test_result_shares_nothing_with_inputs(self) -> None:
        document = {"kept": []}
        patch = [{"op": "add", "path": "/new", "value": []}]
        result = apply_patch(document, patch)
        result["kept"].append(1)
        result["new"].append(1)
        self.assertEqual(document, {"kept": []})
        self.assertEqual(patch[0]["value"], [])

    def test_aliased_containers_are_patched_separately(self) -> None:
        shared: list = []
        self.check(
            {"a": shared, "b": shared},
            [{"op": "add", "path": "/a/-", "value": 1}],
            {"a": [1], "b": []},
        )

    def test_empty_patch_returns_a_copy(self) -> None:
        document = {"a": [1]}
        result = apply_patch(document, [])
        self.assertEqual(result, document)
        self.assertIsNot(result, document)
        self.assertIsNot(result["a"], document["a"])


class TestEdgeErrors(JsonPatchTestCase):
    def test_escaped_paths_in_operations(self) -> None:
        self.check(
            {"a/b": 1, "m~n": 2, "~1": 3},
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "remove", "path": "/m~0n"},
                {"op": "move", "from": "/~01", "path": "/x~1~0"},
            ],
            {"a/b": 10, "x/~": 3},
        )

    def test_invalid_array_indices(self) -> None:
        for token in (
            "01", "00", "-1", "+1", "1.0", "1e0", " 1", "1\n", "", "x", "\u0661",
        ):
            for name in ("add", "remove", "replace", "test"):
                with self.subTest(token=token, op=name):
                    self.check_error(
                        [1, 2, 3],
                        [{"op": name, "path": f"/{token}", "value": 0}],
                        "invalid array index",
                        JsonPointerError,
                    )

    def test_out_of_range_array_indices(self) -> None:
        for name, token in (
            ("add", "3"),
            ("remove", "2"),
            ("replace", "2"),
            ("test", "2"),
            ("add", "9" * 5000),
        ):
            with self.subTest(op=name, token=token[:5]):
                self.check_error(
                    [1, 2],
                    [{"op": name, "path": f"/{token}", "value": 0}],
                    "out of range",
                    JsonPointerError,
                )
        self.check_error([], [{"op": "remove", "path": "/0"}], "out of range")

    def test_malformed_operations(self) -> None:
        for operation, message in (
            ("add", "must be an object"),
            ({"path": "/a"}, "missing required member 'op'"),
            ({"op": "add", "value": 1}, "missing required member 'path'"),
            ({"op": "add", "path": "/b"}, "missing required member 'value'"),
            ({"op": "replace", "path": "/a"}, "missing required member 'value'"),
            ({"op": "test", "path": "/a"}, "missing required member 'value'"),
            ({"op": "move", "path": "/b"}, "missing required member 'from'"),
            ({"op": "copy", "path": "/b"}, "missing required member 'from'"),
            ({"op": "ADD", "path": "/b", "value": 1}, "unknown op"),
            ({"op": ["add"], "path": "/b", "value": 1}, "unknown op"),
            ({"op": "remove", "path": "a"}, "must start with '/'"),
            ({"op": "remove", "path": None}, "must be a string"),
            ({"op": "copy", "from": "/~2", "path": "/b"}, "must be followed by"),
        ):
            with self.subTest(operation=operation):
                error = self.check_error({"a": 1}, [operation], message)
                self.assertEqual(error.index, 0)

    def test_unknown_members_are_ignored(self) -> None:
        self.check({"a": 1}, [{"op": "remove", "path": "/a", "note": "x"}], {})

    def test_patch_must_be_a_list(self) -> None:
        for patch in ({"op": "remove", "path": "/a"}, "[]", None):
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError) as caught:
                    apply_patch({"a": 1}, patch)  # type: ignore[arg-type]
                self.assertIsNone(caught.exception.index)


if __name__ == "__main__":
    unittest.main()
