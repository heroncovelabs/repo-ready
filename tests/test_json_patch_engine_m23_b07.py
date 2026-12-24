import copy
import unittest

from repo_ready.json_patch_engine_m23_b07 import (
    JsonPatchError,
    JsonPatchTestError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


def op(name: str, path: str, **members: object) -> dict:
    return {"op": name, "path": path, **members}


class TestPointer(unittest.TestCase):
    def test_unescape_order(self) -> None:
        self.assertEqual(unescape_token("a~1b~0c"), "a/b~c")
        self.assertEqual(unescape_token("~01"), "~1")

    def test_parse(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b//0"), ["a/b", "", "0"])

    def test_malformed(self) -> None:
        for pointer in ("a", "/~", "/~2", "/a~", None, 1):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_resolve(self) -> None:
        document = {"a/b": [{"~": 1}], "": 2}
        original = copy.deepcopy(document)

        self.assertIs(resolve_pointer(document, ""), document)
        self.assertEqual(resolve_pointer(document, "/a~1b/0/~0"), 1)
        self.assertEqual(resolve_pointer(document, "/"), 2)
        self.assertEqual(document, original)

    def test_resolve_errors(self) -> None:
        document = {"list": [1, 2], "text": "abc"}
        pointers = (
            "/missing",
            "/list/2",
            "/list/-",
            "/list/-1",
            "/list/01",
            "/list/+1",
            "/list/1.0",
            "/list/",
            "/list/\u0661",
            "/list/" + "9" * 5000,
            "/text/0",
        )
        for pointer in pointers:
            with self.subTest(pointer=pointer[:20]), self.assertRaises(JsonPointerError):
                resolve_pointer(document, pointer)


class TestOperations(unittest.TestCase):
    def test_add(self) -> None:
        result = apply_patch(
            {"a": [1, 3]},
            [
                op("add", "/a/1", value=2),
                op("add", "/a/-", value=5),
                op("add", "/a/4", value=6),
                op("add", "/b", value=None),
                op("add", "/a~1b", value="slash"),
                op("add", "/m~0n", value="tilde"),
            ],
        )

        self.assertEqual(
            result, {"a": [1, 2, 3, 5, 6], "b": None, "a/b": "slash", "m~n": "tilde"}
        )

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [op("add", "/a", value=2)]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [op("add", "", value=[1])]), [1])

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": [1, 2], "b": 3}, [op("remove", "/a/0"), op("remove", "/b")]
        )

        self.assertEqual(result, {"a": [2]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": [1, 2]}, [op("replace", "/a/1", value={"c": 1})]
        )

        self.assertEqual(result, {"a": [1, {"c": 1}]})
        self.assertEqual(apply_patch({}, [op("replace", "", value=7)]), 7)

    def test_move(self) -> None:
        self.assertEqual(
            apply_patch({"a": {"x": 1}, "b": {}}, [op("move", "/b/y", **{"from": "/a/x"})]),
            {"a": {}, "b": {"y": 1}},
        )
        self.assertEqual(
            apply_patch([1, 2, 3], [op("move", "/2", **{"from": "/0"})]), [2, 3, 1]
        )

    def test_move_to_same_location_and_to_ancestor(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [op("move", "/a", **{"from": "/a"})]), {"a": 1})
        self.assertEqual(apply_patch({"a": 1}, [op("move", "", **{"from": ""})]), {"a": 1})
        self.assertEqual(apply_patch({"a": {"b": 1}}, [op("move", "/a", **{"from": "/a/b"})]), {"a": 1})

    def test_move_sibling_with_shared_text_prefix(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [op("move", "/ab", **{"from": "/a"})]), {"ab": 1}
        )

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"x": []}},
            [op("copy", "/b", **{"from": "/a"}), op("add", "/b/x/-", value=1)],
        )

        self.assertEqual(result, {"a": {"x": []}, "b": {"x": [1]}})

    def test_copy_into_own_descendant_is_allowed(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [op("copy", "/b", **{"from": ""})]),
            {"a": 1, "b": {"a": 1}},
        )

    def test_test(self) -> None:
        document = {"a": [1, {"b": None}], "t": True}
        patch = [
            op("test", "/a", value=[1.0, {"b": None}]),
            op("test", "/t", value=True),
            op("test", "", value=document),
        ]

        self.assertEqual(apply_patch(document, patch), document)

    def test_test_mismatches(self) -> None:
        cases = (
            (True, 1),
            (0, False),
            ([True], [1]),
            ({"a": 1}, {"a": 1, "b": 2}),
            ([1, 2], [2, 1]),
            ("1", 1),
            (None, 0),
        )
        for actual, expected in cases:
            with self.subTest(actual=actual), self.assertRaises(JsonPatchTestError):
                apply_patch({"v": actual}, [op("test", "/v", value=expected)])


class TestAtomicity(unittest.TestCase):
    def test_failed_test_rolls_back(self) -> None:
        document = {"a": [1], "b": {"c": 2}}
        original = copy.deepcopy(document)
        patch = [
            op("add", "/a/-", value=2),
            op("remove", "/b/c"),
            op("test", "/a/0", value=99),
        ]

        with self.assertRaises(JsonPatchTestError) as caught:
            apply_patch(document, patch)

        self.assertEqual(caught.exception.index, 2)
        self.assertEqual(document, original)

    def test_failed_move_rolls_back(self) -> None:
        document = {"a": 1}

        with self.assertRaises(JsonPointerError):
            apply_patch(document, [op("move", "/x/y", **{"from": "/a"})])

        self.assertEqual(document, {"a": 1})

    def test_inputs_are_not_mutated_or_shared(self) -> None:
        document = {"a": []}
        patch = [op("add", "/v", value=[]), op("add", "/v/-", value=1)]
        original = copy.deepcopy(patch)

        result = apply_patch(document, patch)
        result["a"].append(1)

        self.assertEqual(document, {"a": []})
        self.assertEqual(patch, original)

    def test_shared_containers_are_patched_independently(self) -> None:
        shared: list = []

        result = apply_patch({"a": shared, "b": shared}, [op("add", "/a/-", value=1)])

        self.assertEqual(result, {"a": [1], "b": []})


class TestErrors(unittest.TestCase):
    def test_pointer_failures(self) -> None:
        cases = (
            op("add", "/missing/child", value=1),
            op("add", "/list/3", value=1),
            op("add", "/list/01", value=1),
            op("add", "/text/0", value=1),
            op("remove", "/list/-"),
            op("remove", "/list/2"),
            op("remove", "/missing"),
            op("replace", "/missing", value=1),
            op("replace", "/list/-", value=1),
            op("test", "/missing", value=None),
            op("copy", "/x", **{"from": "/missing"}),
            op("move", "/missing", **{"from": "/missing"}),
        )
        for operation in cases:
            with self.subTest(operation=operation), self.assertRaises(JsonPointerError):
                apply_patch({"list": [1, 2], "text": "abc"}, [operation])

    def test_move_into_descendant(self) -> None:
        cases = (
            ({"a": {"b": {}}}, "/a", "/a/b/c"),
            ([[1], [2]], "/0", "/0/0"),
            ({"a": 1}, "", "/b"),
        )
        for document, source, path in cases:
            with self.subTest(path=path), self.assertRaisesRegex(JsonPatchError, "descendant"):
                apply_patch(document, [op("move", path, **{"from": source})])

    def test_malformed_operations(self) -> None:
        cases = (
            "add",
            {"path": "/a"},
            {"op": "add", "value": 1},
            op("merge", "/a"),
            op("add", "/a"),
            op("replace", "/a"),
            op("test", "/a"),
            op("move", "/a"),
            op("copy", "/a"),
            op("remove", ""),
        )
        for operation in cases:
            with self.subTest(operation=operation), self.assertRaises(JsonPatchError) as caught:
                apply_patch({"a": 1}, [operation])
            self.assertEqual(caught.exception.index, 0)

    def test_patch_must_be_a_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "remove", "path": "/a"})


if __name__ == "__main__":
    unittest.main()
