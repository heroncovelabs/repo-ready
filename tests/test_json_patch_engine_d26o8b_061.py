import copy
import unittest

from repo_ready.json_patch_engine_d26o8b_061 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTests(unittest.TestCase):
    def test_parse_root_and_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_unescape(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~2", "/a~", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)
        with self.assertRaises(JsonPointerError):
            parse_pointer(5)  # type: ignore[arg-type]

    def test_resolve_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_resolve_errors(self) -> None:
        doc = {"list": [1, 2], "n": 3}
        for pointer in ("/missing", "/list/2", "/list/-", "/list/01", "/list/-1", "/n/x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(doc, pointer)


class OperationTests(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/b", "value": {"c": 1}}]),
            {"a": [1, 3], "b": {"c": 1}},
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/a/1", "value": 2}]), {"a": [1, 2, 3]}
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 4}]), {"a": [1, 3, 4]}
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/a/2", "value": 4}]), {"a": [1, 3, 4]}
        )
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_value_is_copied(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})

    def test_remove(self) -> None:
        doc = {"a": 1, "b": [1, 2, 3]}
        self.assertEqual(apply_patch(doc, [{"op": "remove", "path": "/a"}]), {"b": [1, 2, 3]})
        self.assertEqual(
            apply_patch(doc, [{"op": "remove", "path": "/b/1"}]), {"a": 1, "b": [1, 3]}
        )

    def test_replace(self) -> None:
        doc = {"a": 1, "b": [1, 2]}
        self.assertEqual(
            apply_patch(doc, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5, "b": [1, 2]}
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "replace", "path": "/b/0", "value": 9}]),
            {"a": 1, "b": [9, 2]},
        )
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": 7}]), 7)

    def test_move(self) -> None:
        doc = {"a": {"b": 1}, "c": [1, 2, 3]}
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a/b", "path": "/d"}]),
            {"a": {}, "c": [1, 2, 3], "d": 1},
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/c/0", "path": "/c/2"}]),
            {"a": {"b": 1}, "c": [2, 3, 1]},
        )
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy(self) -> None:
        doc = {"a": {"b": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        result["c"]["b"].append(2)
        self.assertEqual(result["a"], {"b": [1]})

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": "x"}], "t": True, "n": 1}
        apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "x"}]}])
        apply_patch(doc, [{"op": "test", "path": "/n", "value": 1.0}])
        for path, value in (("/a/0", 2), ("/t", 1), ("/n", True), ("/a/1", {"b": "y"})):
            with self.subTest(path=path), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_escaped_paths(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        result = apply_patch(
            doc,
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "move", "from": "/m~0n", "path": "/x~1y"},
            ],
        )
        self.assertEqual(result, {"a/b": 10, "x/y": 2})


class AtomicityTests(unittest.TestCase):
    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        original = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(
                doc,
                [
                    {"op": "add", "path": "/b", "value": 2},
                    {"op": "remove", "path": "/list/0"},
                    {"op": "test", "path": "/a", "value": 99},
                ],
            )
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, original)

    def test_successful_patch_does_not_mutate_input(self) -> None:
        doc = {"a": {"b": [1]}}
        original = copy.deepcopy(doc)
        apply_patch(doc, [{"op": "add", "path": "/a/b/-", "value": 2}])
        self.assertEqual(doc, original)


class EdgeErrorTests(unittest.TestCase):
    def assertFails(self, doc, patch, error=JsonPatchError) -> None:
        original = copy.deepcopy(doc)
        with self.assertRaises(error):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for path in ("/a/3", "/a/01", "/a/-1", "/a/x", "/a/1.0"):
            with self.subTest(path=path):
                self.assertFails(doc, [{"op": "add", "path": path, "value": 0}], JsonPointerError)
        self.assertFails(doc, [{"op": "remove", "path": "/a/2"}], JsonPointerError)
        self.assertFails(doc, [{"op": "remove", "path": "/a/-"}], JsonPointerError)
        self.assertFails(doc, [{"op": "replace", "path": "/a/-", "value": 0}], JsonPointerError)

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {}, "s": "text"}
        self.assertFails(doc, [{"op": "add", "path": "/x/y", "value": 1}], JsonPointerError)
        self.assertFails(doc, [{"op": "add", "path": "/s/y", "value": 1}], JsonPointerError)
        self.assertFails(doc, [{"op": "remove", "path": "/a/missing"}], JsonPointerError)
        self.assertFails(doc, [{"op": "replace", "path": "/b", "value": 1}], JsonPointerError)
        self.assertFails(doc, [{"op": "copy", "from": "/b", "path": "/c"}], JsonPointerError)
        self.assertFails(doc, [{"op": "move", "from": "/b", "path": "/c"}], JsonPointerError)
        self.assertFails(doc, [{"op": "remove", "path": ""}], JsonPointerError)

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertFails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a/b", "path": "/ab"}]),
            {"a": {}, "ab": {}},
        )

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        self.assertFails(doc, {"op": "add"})  # type: ignore[arg-type]
        self.assertFails(doc, ["add"])
        self.assertFails(doc, [{"op": "frobnicate", "path": "/a"}])
        self.assertFails(doc, [{"path": "/a"}])
        self.assertFails(doc, [{"op": "add", "path": "/b"}])
        self.assertFails(doc, [{"op": "move", "path": "/b"}])
        self.assertFails(doc, [{"op": "add", "path": "b", "value": 1}], JsonPointerError)


if __name__ == "__main__":
    unittest.main()
