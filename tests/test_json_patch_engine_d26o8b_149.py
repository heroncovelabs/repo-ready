import copy
import unittest

from repo_ready.json_patch_engine_d26o8b_149 import (
    JsonPatchError,
    JsonPatchTestError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


def nested_list(depth: int) -> list[object]:
    value: list[object] = []
    for _ in range(depth):
        value = [value]
    return value


class TestParsePointer(unittest.TestCase):
    def test_splits_and_unescapes_tokens(self) -> None:
        cases = {
            "": (),
            "/": ("",),
            "/a/0/-": ("a", "0", "-"),
            "/a//b/": ("a", "", "b", ""),
            "/a~1b": ("a/b",),
            "/m~0n": ("m~n",),
            "/~01": ("~1",),
            "/~10": ("/0",),
            "/~0~1": ("~/",),
            "/ключ/日本": ("ключ", "日本"),
            "/ /%25": (" ", "%25"),
        }
        for pointer, tokens in cases.items():
            with self.subTest(pointer=pointer):
                self.assertEqual(parse_pointer(pointer), tokens)

    def test_rejects_missing_leading_slash(self) -> None:
        for pointer in ("a", "a/b", "#/a", " /a"):
            with self.subTest(pointer=pointer):
                with self.assertRaisesRegex(JsonPointerError, "start with '/'"):
                    parse_pointer(pointer)

    def test_rejects_invalid_escapes(self) -> None:
        for pointer in ("/~", "/a~2b", "/~~0", "/a~/b"):
            with self.subTest(pointer=pointer):
                with self.assertRaisesRegex(JsonPointerError, "not followed by"):
                    parse_pointer(pointer)

    def test_rejects_non_string(self) -> None:
        for pointer in (None, 0, ["a"]):
            with self.subTest(pointer=pointer):
                with self.assertRaisesRegex(JsonPointerError, "must be a string"):
                    parse_pointer(pointer)


class TestResolvePointer(unittest.TestCase):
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

    def test_traverses_mixed_containers(self) -> None:
        document = {"a": [{"b": [10, {"0": None}]}]}
        self.assertEqual(resolve_pointer(document, "/a/0/b/0"), 10)
        self.assertIsNone(resolve_pointer(document, "/a/0/b/1/0"))

    def test_multi_digit_index(self) -> None:
        self.assertEqual(resolve_pointer(list(range(11)), "/10"), 10)

    def test_rejects_invalid_indices(self) -> None:
        for token in ("-1", "+1", "01", "00", "1.0", "1e0", " 1", "1\n", "", "x", "١"):
            with self.subTest(token=token):
                with self.assertRaisesRegex(JsonPointerError, "invalid array index"):
                    resolve_pointer([1, 2], f"/{token}")

    def test_rejects_out_of_range_indices(self) -> None:
        for token in ("2", "10", "9" * 5000):
            with self.subTest(digits=len(token)):
                with self.assertRaisesRegex(JsonPointerError, "out of range"):
                    resolve_pointer([1, 2], f"/{token}")
        with self.assertRaisesRegex(JsonPointerError, "out of range"):
            resolve_pointer([], "/0")

    def test_rejects_dash_missing_member_and_scalar(self) -> None:
        cases = (
            ([1], "/-", "nonexistent array element"),
            ({"a": 1}, "/b", "'b' does not exist"),
            ({"a": 1}, "/a/b", "in a int value"),
            ({"a": "text"}, "/a/0", "in a str value"),
            (None, "/a", "in a NoneType value"),
        )
        for document, pointer, message in cases:
            with self.subTest(pointer=pointer):
                with self.assertRaisesRegex(JsonPointerError, message):
                    resolve_pointer(document, pointer)


class PatchTestCase(unittest.TestCase):
    """Helpers that also check that inputs are never mutated."""

    def assert_patched(
        self, document: object, patch: list[dict[str, object]], expected: object
    ) -> None:
        before = copy.deepcopy((document, patch))
        self.assertEqual(apply_patch(document, patch), expected)
        self.assertEqual((document, patch), before)

    def assert_rejected(
        self,
        document: object,
        patch: list[dict[str, object]],
        message: str,
        error: type[JsonPatchError] = JsonPointerError,
    ) -> JsonPatchError:
        before = copy.deepcopy((document, patch))
        with self.assertRaisesRegex(error, message) as caught:
            apply_patch(document, patch)
        self.assertIs(type(caught.exception), error)
        self.assertEqual((document, patch), before)
        return caught.exception


class TestAdd(PatchTestCase):
    def test_adds_values(self) -> None:
        cases = (
            ({}, "/a", {"a": 9}),
            ({"a": 1}, "/a", {"a": 9}),
            ({"a": {}}, "/a/", {"a": {"": 9}}),
            ({}, "/-", {"-": 9}),
            ({}, "/01", {"01": 9}),
            ({}, "/x~1y~0z", {"x/y~z": 9}),
            ([], "/0", [9]),
            ([], "/-", [9]),
            ([1, 2], "/0", [9, 1, 2]),
            ([1, 2], "/1", [1, 9, 2]),
            ([1, 2], "/2", [1, 2, 9]),
            ([1, 2], "/-", [1, 2, 9]),
            ({"a": [[1]]}, "/a/0/1", {"a": [[1, 9]]}),
            ({"a": 1}, "", 9),
        )
        for document, path, expected in cases:
            with self.subTest(document=document, path=path):
                self.assert_patched(
                    document, [{"op": "add", "path": path, "value": 9}], expected
                )

    def test_index_past_the_end_in_ten_element_boundary(self) -> None:
        nine = list(range(9))
        self.assert_patched(nine, [{"op": "add", "path": "/9", "value": 9}], [*nine, 9])
        self.assert_rejected(
            nine, [{"op": "add", "path": "/10", "value": 9}], "out of range"
        )

    def test_null_value_is_a_value(self) -> None:
        self.assert_patched({}, [{"op": "add", "path": "/a", "value": None}], {"a": None})

    def test_rejects_bad_targets(self) -> None:
        cases = (
            ({}, "/a/b", "'a' does not exist"),
            ([1], "/2", "out of range"),
            ([1], "/-1", "invalid array index"),
            ([1], "/00", "invalid array index"),
            ([1], "/x", "invalid array index"),
            ([[1]], "/-/0", "nonexistent array element"),
            ({"a": 1}, "/a/b", "in a int value"),
        )
        for document, path, message in cases:
            with self.subTest(path=path):
                self.assert_rejected(
                    document, [{"op": "add", "path": path, "value": 9}], message
                )


class TestRemoveAndReplace(PatchTestCase):
    def test_remove(self) -> None:
        cases = (
            ({"a": 1, "b": 2}, "/a", {"b": 2}),
            ([1, 2, 3], "/1", [1, 3]),
            ([1], "/0", []),
            ({"a/b": [{"~": 1}]}, "/a~1b/0/~0", {"a/b": [{}]}),
        )
        for document, path, expected in cases:
            with self.subTest(path=path):
                self.assert_patched(document, [{"op": "remove", "path": path}], expected)

    def test_replace(self) -> None:
        cases = (
            ({"a": 1, "b": 2}, "/a", {"a": 9, "b": 2}),
            ([1, 2, 3], "/2", [1, 2, 9]),
            ({"a": [{"b": 1}]}, "/a/0/b", {"a": [{"b": 9}]}),
            ({"a": 1}, "", 9),
        )
        for document, path, expected in cases:
            with self.subTest(path=path):
                self.assert_patched(
                    document, [{"op": "replace", "path": path, "value": 9}], expected
                )

    def test_target_must_exist(self) -> None:
        cases = (
            ({"a": 1}, "/b", "'b' does not exist"),
            ({"a": 1}, "/b/c", "'b' does not exist"),
            ([1], "/1", "out of range"),
            ([1], "/-", "nonexistent array element"),
            ([1], "/-1", "invalid array index"),
            ("text", "/0", "in a str value"),
        )
        for op in ("remove", "replace"):
            for document, path, message in cases:
                with self.subTest(op=op, path=path):
                    self.assert_rejected(
                        document, [{"op": op, "path": path, "value": 9}], message
                    )

    def test_rejects_removing_root(self) -> None:
        self.assert_rejected({"a": 1}, [{"op": "remove", "path": ""}], "document root")


class TestMoveAndCopy(PatchTestCase):
    def test_move(self) -> None:
        cases = (
            ({"a": {"b": 1}, "c": {}}, "/a/b", "/c/d", {"a": {}, "c": {"d": 1}}),
            ({"a": 1, "b": 2}, "/a", "/b", {"b": 1}),
            ([1, 2, 3], "/0", "/2", [2, 3, 1]),
            ([1, 2, 3], "/2", "/0", [3, 1, 2]),
            ([1, 2, 3], "/0", "/-", [2, 3, 1]),
            ({"a": {"b": [1]}}, "/a/b", "/a", {"a": [1]}),
            ({"a": {"b": [1]}}, "/a/b", "", [1]),
        )
        for document, source, path, expected in cases:
            with self.subTest(source=source, path=path):
                self.assert_patched(
                    document, [{"op": "move", "from": source, "path": path}], expected
                )

    def test_move_to_same_location_is_a_no_op(self) -> None:
        for document, path in (({"a": 1, "b": 2}, "/a"), ([1, 2], "/1"), ({"a": 1}, "")):
            with self.subTest(path=path):
                self.assert_patched(
                    document, [{"op": "move", "from": path, "path": path}], document
                )

    def test_move_target_is_evaluated_after_removal(self) -> None:
        self.assert_rejected(
            [1, 2], [{"op": "move", "from": "/0", "path": "/2"}], "out of range"
        )

    def test_rejects_move_into_own_descendant(self) -> None:
        cases = (
            ({"a": {"b": {}}}, "/a", "/a/b"),
            ({"a": {"b": {}}}, "/a", "/a/b/c"),
            ([[1], [2]], "/0", "/0/0"),
            ({"x/y": {}}, "/x~1y", "/x~1y/z"),
            ({"a": 1}, "", "/a"),
        )
        for document, source, path in cases:
            with self.subTest(source=source, path=path):
                self.assert_rejected(
                    document,
                    [{"op": "move", "from": source, "path": path}],
                    "own descendant",
                )

    def test_textual_prefix_is_not_a_descendant(self) -> None:
        self.assert_patched(
            {"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}], {"ab": 1}
        )

    def test_copy(self) -> None:
        cases = (
            ({"a": 1}, "/a", "/b", {"a": 1, "b": 1}),
            ([1, 2], "/1", "/0", [2, 1, 2]),
            ([1, 2], "/0", "/-", [1, 2, 1]),
            ({"a": {"b": 1}}, "/a", "/a/c", {"a": {"b": 1, "c": {"b": 1}}}),
            ({"a": 1}, "", "/b", {"a": 1, "b": {"a": 1}}),
        )
        for document, source, path, expected in cases:
            with self.subTest(source=source, path=path):
                self.assert_patched(
                    document, [{"op": "copy", "from": source, "path": path}], expected
                )

    def test_copy_is_independent_of_its_source(self) -> None:
        self.assert_patched(
            {"a": [1]},
            [
                {"op": "copy", "from": "/a", "path": "/b"},
                {"op": "add", "path": "/b/-", "value": 2},
            ],
            {"a": [1], "b": [1, 2]},
        )

    def test_missing_source_or_target_parent(self) -> None:
        for op in ("move", "copy"):
            for source, path, message in (
                ("/x", "/b", "'x' does not exist"),
                ("/x", "/x", "'x' does not exist"),
                ("/a/-", "/b", "nonexistent array element"),
                ("/a/1", "/b", "out of range"),
                ("/a", "/x/y", "'x' does not exist"),
            ):
                with self.subTest(op=op, source=source, path=path):
                    self.assert_rejected(
                        {"a": [1]}, [{"op": op, "from": source, "path": path}], message
                    )


class TestTestOperation(PatchTestCase):
    def test_equal_values(self) -> None:
        cases = (
            (1, 1.0),
            (10**30, 10**30),
            ("é", "\u00e9"),
            (None, None),
            (True, True),
            ([], []),
            ({"a": [1, {"b": None}], "c": 2}, {"c": 2.0, "a": [1, {"b": None}]}),
        )
        for actual, value in cases:
            with self.subTest(actual=actual):
                document = {"x": actual}
                self.assert_patched(
                    document, [{"op": "test", "path": "/x", "value": value}], document
                )

    def test_different_values(self) -> None:
        cases = (
            (1, "1"),
            (1, True),
            (0, False),
            ([0], [False]),
            ({"a": 1}, {"a": True}),
            ({"a": 1}, {"b": 1}),
            ({"a": 1}, {"a": 1, "b": 1}),
            ([1, 2], [2, 1]),
            ([1, 2], [1]),
            ([], {}),
            (None, False),
            ("é", "e\u0301"),
        )
        for actual, value in cases:
            with self.subTest(actual=actual, value=value):
                self.assert_rejected(
                    {"x": actual},
                    [{"op": "test", "path": "/x", "value": value}],
                    "value at '/x' differs",
                    JsonPatchTestError,
                )

    def test_missing_target_is_a_pointer_error(self) -> None:
        self.assert_rejected(
            {}, [{"op": "test", "path": "/x", "value": None}], "'x' does not exist"
        )

    def test_whole_document(self) -> None:
        self.assert_patched([1], [{"op": "test", "path": "", "value": [1]}], [1])


class TestAtomicity(PatchTestCase):
    def test_failed_test_rolls_back_all_operations(self) -> None:
        document = {"a": [1, 2], "b": {"c": 3}, "d": 4}
        error = self.assert_rejected(
            document,
            [
                {"op": "add", "path": "/a/-", "value": 3},
                {"op": "remove", "path": "/d"},
                {"op": "replace", "path": "/b/c", "value": 0},
                {"op": "move", "from": "/a/0", "path": "/b/m"},
                {"op": "copy", "from": "/b", "path": "/e"},
                {"op": "test", "path": "/b/c", "value": 3},
            ],
            "^operation 5: test failed",
            JsonPatchTestError,
        )
        self.assertEqual(error.operation_index, 5)
        self.assertEqual(document, {"a": [1, 2], "b": {"c": 3}, "d": 4})

    def test_every_failing_operation_rolls_back(self) -> None:
        failing: tuple[dict[str, object], ...] = (
            {"op": "add", "path": "/x/y", "value": 1},
            {"op": "remove", "path": "/x"},
            {"op": "replace", "path": "/x", "value": 1},
            {"op": "move", "from": "/a", "path": "/x/y"},
            {"op": "copy", "from": "/x", "path": "/y"},
        )
        for operation in failing:
            with self.subTest(op=operation["op"]):
                error = self.assert_rejected(
                    {"a": [1]},
                    [{"op": "add", "path": "/a/0", "value": 0}, operation],
                    "^operation 1: ",
                )
                self.assertEqual(error.operation_index, 1)

    def test_operations_apply_in_order(self) -> None:
        self.assert_patched(
            {},
            [
                {"op": "add", "path": "/a", "value": []},
                {"op": "add", "path": "/a/-", "value": {"b": 1}},
                {"op": "test", "path": "/a/0/b", "value": 1},
                {"op": "replace", "path": "/a/0/b", "value": 2},
            ],
            {"a": [{"b": 2}]},
        )

    def test_empty_patch_returns_an_independent_copy(self) -> None:
        document = {"a": [1]}
        result = apply_patch(document, [])
        self.assertEqual(result, document)
        result["a"].append(2)
        self.assertEqual(document, {"a": [1]})

    def test_result_does_not_share_patch_values(self) -> None:
        patch = [{"op": "add", "path": "/a", "value": [1]}]
        apply_patch({}, patch)["a"].append(2)
        self.assertEqual(patch, [{"op": "add", "path": "/a", "value": [1]}])

    def test_aliased_containers_are_patched_independently(self) -> None:
        shared = [1]
        self.assert_patched(
            {"a": shared, "b": shared},
            [{"op": "add", "path": "/a/-", "value": 2}],
            {"a": [1, 2], "b": [1]},
        )


class TestValidation(PatchTestCase):
    def test_patch_must_be_a_list(self) -> None:
        for patch in (None, {}, "[]", 1):
            with self.subTest(patch=patch):
                with self.assertRaisesRegex(JsonPatchError, "patch must be a list"):
                    apply_patch({}, patch)

    def test_malformed_operations(self) -> None:
        cases = (
            ("add", "must be an object"),
            ({"path": "/a"}, "missing required member 'op'"),
            ({"op": "merge", "path": "/a"}, "unknown op 'merge'"),
            ({"op": "ADD", "path": "/a", "value": 1}, "unknown op 'ADD'"),
            ({"op": ["add"], "path": "/a"}, "unknown op"),
            ({"op": "remove"}, "missing required member 'path'"),
            ({"op": "add", "path": "/a"}, "missing required member 'value'"),
            ({"op": "replace", "path": "/a"}, "missing required member 'value'"),
            ({"op": "test", "path": "/a"}, "missing required member 'value'"),
            ({"op": "move", "path": "/a"}, "missing required member 'from'"),
            ({"op": "copy", "path": "/a"}, "missing required member 'from'"),
        )
        for operation, message in cases:
            with self.subTest(operation=operation):
                error = self.assert_rejected(
                    {"a": 1}, [operation], message, JsonPatchError
                )
                self.assertEqual(error.operation_index, 0)

    def test_malformed_pointers(self) -> None:
        cases = (
            ({"op": "remove", "path": None}, "member 'path' must be a string"),
            ({"op": "copy", "from": 1, "path": "/b"}, "member 'from' must be a string"),
            ({"op": "remove", "path": "a"}, "start with '/'"),
            ({"op": "move", "from": "/a~", "path": "/b"}, "not followed by"),
        )
        for operation, message in cases:
            with self.subTest(operation=operation):
                self.assert_rejected({"a": 1}, [operation], message)

    def test_patch_is_validated_before_any_operation_runs(self) -> None:
        error = self.assert_rejected(
            {"a": 1},
            [{"op": "test", "path": "/a", "value": 2}, {"op": "bogus", "path": ""}],
            "unknown op 'bogus'",
            JsonPatchError,
        )
        self.assertEqual(error.operation_index, 1)

    def test_unrecognized_members_are_ignored(self) -> None:
        self.assert_patched(
            {"a": 1}, [{"op": "remove", "path": "/a", "from": 5, "note": "x"}], {}
        )

    def test_rejects_non_json_document(self) -> None:
        cases = (
            ({1: "a"}, "member name 1 is not a string"),
            ([(1, 2)], "tuple is not a JSON value"),
            ({"a": {1}}, "set is not a JSON value"),
            ([float("inf")], "inf is not a JSON number"),
        )
        for document, message in cases:
            with self.subTest(message=message):
                error = self.assert_rejected(document, [], message, JsonPatchError)
                self.assertIsNone(error.operation_index)

    def test_rejects_non_json_value(self) -> None:
        for value, message in ((float("nan"), "nan"), (b"x", "bytes is not a JSON value")):
            with self.subTest(message=message):
                with self.assertRaisesRegex(JsonPatchError, message) as caught:
                    apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
                self.assertEqual(caught.exception.operation_index, 0)

    def test_rejects_circular_and_too_deep_values(self) -> None:
        circular: list[object] = []
        circular.append(circular)
        for document in (circular, nested_list(100_000)):
            with self.assertRaisesRegex(JsonPatchError, "circular or nested too deeply"):
                apply_patch(document, [])

    def test_errors_are_value_errors(self) -> None:
        for error in (JsonPatchError, JsonPointerError, JsonPatchTestError):
            self.assertTrue(issubclass(error, ValueError))


if __name__ == "__main__":
    unittest.main()
