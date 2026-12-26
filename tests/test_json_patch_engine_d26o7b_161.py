import copy
import unittest

from repo_ready.json_patch_engine_d26o7b_161 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_parse_root_and_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_unescaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])
        self.assertEqual(parse_pointer("/~10"), ["/0"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~", "/a~2", "/~x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    parse_pointer(pointer)
        with self.assertRaises(JsonPointerError):
            parse_pointer(None)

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
        for pointer in ("/missing", "/foo/1", "/foo/01", "/foo/-", "/foo/x", "/n/0"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/b", "value": 2}]), {"a": [1, 3], "b": 2})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/a/1", "value": 2}]), {"a": [1, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/a/2", "value": 4}]), {"a": [1, 3, 4]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 4}]), {"a": [1, 3, 4]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "", "value": [0]}]), [0])

    def test_add_escaped_key(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}])
        self.assertEqual(result, {"a/b~c": 1})

    def test_remove(self) -> None:
        doc = {"a": [1, 2, 3], "b": 1}
        self.assertEqual(apply_patch(doc, [{"op": "remove", "path": "/b"}]), {"a": [1, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "remove", "path": "/a/1"}]), {"a": [1, 3], "b": 1})

    def test_replace(self) -> None:
        doc = {"a": [1, 2], "b": 1}
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "/b", "value": 9}]), {"a": [1, 2], "b": 9})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "/a/0", "value": 0}]), {"a": [0, 2], "b": 1})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": None}]), None)

    def test_move(self) -> None:
        doc = {"a": {"x": 1}, "b": [1, 2, 3]}
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a/x", "path": "/y"}]),
            {"a": {}, "b": [1, 2, 3], "y": 1},
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/b/0", "path": "/b/2"}]),
            {"a": {"x": 1}, "b": [2, 3, 1]},
        )
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy(self) -> None:
        doc = {"a": {"x": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})

    def test_test(self) -> None:
        doc = {"a": [1, {"b": "c"}], "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "c"}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        for value in (True, "1", [1]):
            with self.subTest(value=value):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "test", "path": "/n", "value": value}])

    def test_input_is_not_mutated(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        original = copy.deepcopy(doc)
        value = {"v": []}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/-", "value": value},
                {"op": "remove", "path": "/b/c"},
            ],
        )
        self.assertEqual(doc, original)
        result["a"][2]["v"].append(1)
        self.assertEqual(value, {"v": []})


class AtomicityTestCase(unittest.TestCase):
    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": 1, "list": [1]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 2},
            {"op": "add", "path": "/c", "value": 3},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, original)

    def test_rollback_after_failed_pointer(self) -> None:
        doc = {"a": [1]}
        with self.assertRaises(JsonPointerError):
            apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}, {"op": "remove", "path": "/zz"}])
        self.assertEqual(doc, {"a": [1]})


class EdgeErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, doc, patch, error=JsonPatchError) -> None:
        with self.assertRaises(error):
            apply_patch(doc, patch)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/3", "value": 0}], JsonPointerError)
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/01", "value": 0}], JsonPointerError)
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/-1", "value": 0}], JsonPointerError)
        self.assertPatchFails(doc, [{"op": "remove", "path": "/a/2"}], JsonPointerError)
        self.assertPatchFails(doc, [{"op": "remove", "path": "/a/-"}], JsonPointerError)
        self.assertPatchFails(doc, [{"op": "replace", "path": "/a/2", "value": 0}], JsonPointerError)

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {}, "s": "text"}
        self.assertPatchFails(doc, [{"op": "add", "path": "/x/y", "value": 0}], JsonPointerError)
        self.assertPatchFails(doc, [{"op": "add", "path": "/s/y", "value": 0}], JsonPointerError)
        self.assertPatchFails(doc, [{"op": "remove", "path": "/a/b"}], JsonPointerError)
        self.assertPatchFails(doc, [{"op": "replace", "path": "/a/b", "value": 0}], JsonPointerError)
        self.assertPatchFails(doc, [{"op": "copy", "from": "/nope", "path": "/b"}], JsonPointerError)
        self.assertPatchFails(doc, [{"op": "move", "from": "/nope", "path": "/b"}], JsonPointerError)

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "", "path": "/x"}])
        result = apply_patch({"a": 1, "ab": 2}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        self.assertPatchFails(doc, {"op": "add"})
        self.assertPatchFails(doc, ["add"])
        self.assertPatchFails(doc, [{"path": "/a"}])
        self.assertPatchFails(doc, [{"op": "add", "value": 1}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/b"}])
        self.assertPatchFails(doc, [{"op": "copy", "path": "/b"}])
        self.assertPatchFails(doc, [{"op": "frobnicate", "path": "/a"}])
        self.assertPatchFails(doc, [{"op": "remove", "path": ""}])


if __name__ == "__main__":
    unittest.main()
