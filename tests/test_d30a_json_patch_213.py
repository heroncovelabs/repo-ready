import copy
import unittest

from repo_ready.d30a_json_patch_213 import (
    MAX_DEPTH,
    JsonPatchError,
    JsonPatchTestFailed,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


def op(name: str, path: str, *value: object) -> dict:
    result = {"op": name, "path": path}
    if value:
        result["value"] = value[0]
    return result


def nested(depth: int) -> list:
    value: list = []
    for _ in range(depth - 1):
        value = [value]
    return value


class TestApply(unittest.TestCase):
    def test_add_remove_replace_test(self) -> None:
        document = {"a": [1, 3], "b": 2}
        patch = [
            op("add", "/a/1", 2),
            op("add", "/a/-", 4),
            op("add", "/a/4", 5),
            op("remove", "/a/0"),
            op("replace", "/b", None),
            op("test", "/b", None),
        ]
        self.assertEqual(apply_patch(document, patch), {"a": [2, 3, 4, 5], "b": None})
        self.assertEqual(document, {"a": [1, 3], "b": 2})

    def test_member_order(self) -> None:
        result = apply_patch(
            {"z": 1, "a": 2},
            [op("add", "/m", 3), op("add", "/z", 4), op("replace", "/a", 5)],
        )
        self.assertEqual(list(result.items()), [("z", 4), ("a", 5), ("m", 3)])

    def test_empty_inputs_and_root(self) -> None:
        for document in ({}, [], "", 0, None):
            self.assertEqual(apply_patch(document, []), document)
        self.assertEqual(apply_patch({}, [op("add", "", [1])]), [1])
        self.assertEqual(apply_patch([1], [op("replace", "", None)]), None)
        self.assertEqual(apply_patch(1, [op("test", "", 1.0)]), 1)
        self.assertEqual(apply_patch({}, [op("add", "/", 1)]), {"": 1})

    def test_escaped_pointer(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/~0/~01"), ("a/b", "~", "~1"))
        result = apply_patch({"a/b": 1}, [op("remove", "/a~1b")])
        self.assertEqual(result, {})

    def test_failure_is_atomic(self) -> None:
        document = {"a": [{"b": 1}]}
        original = copy.deepcopy(document)
        patch = [op("replace", "/a/0/b", 2), op("remove", "/missing")]
        with self.assertRaisesRegex(JsonPatchError, "operation 1"):
            apply_patch(document, patch)
        self.assertEqual(document, original)

    def test_inputs_are_never_shared(self) -> None:
        shared: list = []
        value: list = []
        patch = [op("add", "/c", value), op("add", "/c/-", 1), op("add", "/a/-", 2)]
        result = apply_patch({"a": shared, "b": shared}, patch)
        self.assertEqual(result, {"a": [2], "b": [], "c": [1]})
        self.assertEqual((shared, value), ([], []))

    def test_test_uses_json_equality(self) -> None:
        apply_patch({"a": {"x": 1, "y": [2]}}, [op("test", "/a", {"y": [2.0], "x": 1})])
        for actual, expected in (
            (1, True), (False, 0), ([1], [True]), ("1", 1), (None, False),
            ([1, 2], [2, 1]), ({"a": 1}, {"a": 1, "b": 2}),
        ):
            with self.subTest(actual=actual, expected=expected):
                with self.assertRaisesRegex(JsonPatchTestFailed, "operation 0"):
                    apply_patch([actual], [op("test", "/0", expected)])


class TestInvalid(unittest.TestCase):
    def test_bad_targets(self) -> None:
        document = {"a": [1], "s": "text"}
        for operation in (
            op("remove", "/x"), op("replace", "/x", 1), op("test", "/x", 1),
            op("add", "/x/y", 1), op("add", "/s/0", 1), op("remove", "/s/0"),
            op("add", "/a/2", 1), op("remove", "/a/1"), op("remove", "/a/-"),
            op("replace", "/a/-", 1), op("add", "/a/01", 1), op("add", "/a/-1", 1),
            op("add", "/a/\u0661", 1), op("add", "/a/" + "9" * 5000, 1),
        ):
            with self.subTest(operation=operation):
                with self.assertRaises(JsonPatchError):
                    apply_patch(document, [operation])
        with self.assertRaises(JsonPatchError):
            apply_patch([], [op("remove", "/0")])

    def test_malformed_patches(self) -> None:
        for patch in (
            None, {}, "", [None], [{}], [{"op": "add"}], [{"path": "/a"}],
            [op("move", "/a", 1)], [op("ADD", "/a", 1)], [op(1, "/a", 1)],
            [op("add", "a", 1)], [op("add", "/~2", 1)], [op("add", "/~", 1)],
            [op("add", None, 1)], [op("add", "/a")], [op("test", "/a")],
            [op("remove", "/a", None)], [op("remove", "")],
            [{**op("remove", "/a"), "from": "/b"}],
        ):
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError):
                    parse_patch(patch)

    def test_whole_patch_is_validated_first(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "operation 1: unsupported"):
            apply_patch({}, [op("test", "/x", 1), op("copy", "/a", 1)])

    def test_non_json_values(self) -> None:
        cycle: list = []
        cycle.append(cycle)
        for value in (float("nan"), float("inf"), (1,), {1}, b"x", {1: 2}, cycle):
            with self.subTest(type=type(value)):
                with self.assertRaises(JsonPatchError):
                    apply_patch(value, [])
                with self.assertRaises(JsonPatchError):
                    apply_patch({}, [op("add", "/a", value)])

    def test_depth_limit(self) -> None:
        apply_patch(nested(MAX_DEPTH), [])
        apply_patch({}, [op("add", "/a", nested(MAX_DEPTH - 1))])
        with self.assertRaises(JsonPatchError):
            apply_patch(nested(MAX_DEPTH + 1), [])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [op("add", "/a", nested(MAX_DEPTH))])

    def test_operation_objects(self) -> None:
        operation = PatchOperation("add", "/a", [])
        self.assertEqual(apply_patch({}, (operation,)), {"a": []})
        operation.value.append(float("nan"))
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [operation])


if __name__ == "__main__":
    unittest.main()
