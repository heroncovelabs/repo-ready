import copy
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30a_json_patch_243 import (
    MISSING,
    JsonPatchError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_root_and_simple_paths(self) -> None:
        self.assertEqual(parse_pointer(""), ())
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("/a/0/b"), ("a", "0", "b"))
        self.assertEqual(parse_pointer("/a//b"), ("a", "", "b"))

    def test_escapes_are_decoded_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ("a/b", "m~n"))
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ["a", "a/b", " /a", "/~", "/~2", "/a~", "/~a", "/ok/~x"]:
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)

    def test_rejects_non_string(self) -> None:
        for pointer in [None, 0, ["/a"], b"/a"]:
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)


class TestParsePatch(unittest.TestCase):
    def test_parses_operations_in_order(self) -> None:
        ops = parse_patch(
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/b"},
                {"op": "replace", "path": "/c", "value": None},
                {"op": "test", "path": "", "value": {}},
            ]
        )
        self.assertEqual([op.op for op in ops], ["add", "remove", "replace", "test"])
        self.assertEqual(ops[1].value, MISSING)
        self.assertIsNone(ops[2].value)
        self.assertEqual(ops[0].tokens, ("a",))

    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_rejects_non_list_patch(self) -> None:
        for raw in [None, {}, "[]", b"[]", 3, {"op": "add"}]:
            with self.subTest(raw=raw):
                with self.assertRaises(JsonPatchError):
                    parse_patch(raw)

    def test_rejects_malformed_operations(self) -> None:
        cases = [
            "add",
            None,
            ["op", "add"],
            {},
            {"path": "/a", "value": 1},
            {"op": "move", "path": "/a", "from": "/b"},
            {"op": "copy", "path": "/a", "from": "/b"},
            {"op": "ADD", "path": "/a", "value": 1},
            {"op": ["add"], "path": "/a", "value": 1},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "remove", "path": "/a", "value": 1},
            {"op": "add", "path": "/a", "value": 1, "extra": True},
            {"op": "add", "path": "a", "value": 1},
            {"op": "add", "path": 1, "value": 1},
            {"op": "add", "path": "/a", "value": float("nan")},
            {"op": "add", "path": "/a", "value": float("inf")},
            {"op": "add", "path": "/a", "value": {1: "x"}},
            {"op": "add", "path": "/a", "value": (1, 2)},
            {"op": "add", "path": "/a", "value": {"x": [object()]}},
        ]
        for item in cases:
            with self.subTest(item=item):
                with self.assertRaises(JsonPatchError):
                    parse_patch([item])

    def test_error_names_failing_position(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "operation 1"):
            parse_patch([{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}])


class TestPatchOperation(unittest.TestCase):
    def test_is_frozen(self) -> None:
        op = PatchOperation("remove", "/a")
        with self.assertRaises(FrozenInstanceError):
            op.path = "/b"  # type: ignore[misc]

    def test_validates_on_construction(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation("add", "/a")
        with self.assertRaises(JsonPatchError):
            PatchOperation("remove", "/a", 1)
        with self.assertRaises(JsonPatchError):
            PatchOperation("swap", "/a", 1)

    def test_apply_accepts_operation_objects(self) -> None:
        ops = [PatchOperation("add", "/a", 1), PatchOperation("test", "/a", 1)]
        self.assertEqual(apply_patch({}, ops), {"a": 1})


class TestAdd(unittest.TestCase):
    def test_adds_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": [1]}]), {"a": [1]})

    def test_adds_empty_and_escaped_keys(self) -> None:
        patch = [
            {"op": "add", "path": "/", "value": "empty"},
            {"op": "add", "path": "/a~1b", "value": "slash"},
            {"op": "add", "path": "/m~0n", "value": "tilde"},
        ]
        self.assertEqual(apply_patch({}, patch), {"": "empty", "a/b": "slash", "m~n": "tilde"})

    def test_inserts_into_array_at_boundaries(self) -> None:
        doc = {"xs": [1, 2]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/xs/0", "value": 0}]), {"xs": [0, 1, 2]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/xs/1", "value": 9}]), {"xs": [1, 9, 2]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/xs/2", "value": 3}]), {"xs": [1, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/xs/-", "value": 3}]), {"xs": [1, 2, 3]})

    def test_add_into_empty_array(self) -> None:
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": "x"}]), ["x"])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/-", "value": "x"}]), ["x"])

    def test_add_at_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_rejects_bad_array_indices(self) -> None:
        for path in ["/3", "/01", "/-1", "/+1", "/1.0", "/ 1", "/1 ", "/a", "/", "/1\n"]:
            with self.subTest(path=path):
                with self.assertRaises(JsonPatchError):
                    apply_patch([1, 2], [{"op": "add", "path": path, "value": 0}])

    def test_add_requires_existing_parent(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_inside_scalar_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_added_value_is_copied(self) -> None:
        value = {"nested": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})


class TestRemove(unittest.TestCase):
    def test_removes_member_and_element(self) -> None:
        doc = {"a": 1, "xs": [1, 2, 3]}
        patch = [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/xs/1"}]
        self.assertEqual(apply_patch(doc, patch), {"xs": [1, 3]})

    def test_removes_last_element(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "remove", "path": "/1"}]), [1])

    def test_remove_failures(self) -> None:
        cases = [
            ({"a": 1}, "/b"),
            ([1, 2], "/2"),
            ([1, 2], "/-"),
            ([], "/0"),
            ({"a": 1}, ""),
            ({"a": 1}, "/a/b"),
        ]
        for doc, path in cases:
            with self.subTest(doc=doc, path=path):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "remove", "path": path}])


class TestReplace(unittest.TestCase):
    def test_replaces_member_element_and_root(self) -> None:
        doc = {"a": 1, "xs": [1, 2]}
        patch = [
            {"op": "replace", "path": "/a", "value": "one"},
            {"op": "replace", "path": "/xs/1", "value": None},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": "one", "xs": [1, None]})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_replace_failures(self) -> None:
        cases = [({"a": 1}, "/b"), ([1], "/1"), ([1], "/-"), ({"a": [1]}, "/a/x")]
        for doc, path in cases:
            with self.subTest(doc=doc, path=path):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "replace", "path": path, "value": 0}])


class TestTest(unittest.TestCase):
    def test_passing_tests(self) -> None:
        doc = {"a": {"b": [1, 2.5, "x", None, True]}, "n": 1}
        patch = [
            {"op": "test", "path": "/a/b/0", "value": 1},
            {"op": "test", "path": "/a/b", "value": [1, 2.5, "x", None, True]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "", "value": copy.deepcopy(doc)},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_failing_tests(self) -> None:
        doc = {"t": True, "one": 1, "zero": 0, "s": "1", "xs": [1, 2], "o": {"a": 1}}
        cases = [
            ("/t", 1),
            ("/one", True),
            ("/zero", False),
            ("/s", 1),
            ("/xs", [2, 1]),
            ("/xs", [1]),
            ("/o", {"a": 1, "b": 2}),
            ("/o", {"a": True}),
            ("/missing", None),
            ("/xs/2", 1),
        ]
        for path, value in cases:
            with self.subTest(path=path, value=value):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "test", "path": path, "value": value}])


class TestAtomicity(unittest.TestCase):
    def test_failure_leaves_input_untouched(self) -> None:
        doc = {"a": 1, "xs": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/xs/0"},
            {"op": "test", "path": "/a", "value": 2},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_success_does_not_mutate_input(self) -> None:
        doc = {"xs": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/xs/-", "value": 2}])
        self.assertEqual(doc, {"xs": [1]})
        self.assertEqual(result, {"xs": [1, 2]})

    def test_validation_error_runs_nothing(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "remove", "path": "/a"}, {"op": "add", "path": "/b"}])
        self.assertEqual(doc, {"a": 1})

    def test_operations_apply_sequentially(self) -> None:
        patch = [
            {"op": "add", "path": "/xs", "value": []},
            {"op": "add", "path": "/xs/-", "value": "a"},
            {"op": "add", "path": "/xs/0", "value": "b"},
            {"op": "test", "path": "/xs", "value": ["b", "a"]},
            {"op": "remove", "path": "/xs/1"},
        ]
        self.assertEqual(apply_patch({}, patch), {"xs": ["b"]})

    def test_empty_patch_returns_equal_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)


class TestDocumentValidation(unittest.TestCase):
    def test_rejects_non_json_documents(self) -> None:
        for doc in [{1: "a"}, {"a": (1,)}, {"a": float("nan")}, {"a": {1, 2}}, object()]:
            with self.subTest(doc=doc):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [])

    def test_accepts_scalar_documents(self) -> None:
        for doc in [None, True, 0, -1.5, "", "text"]:
            with self.subTest(doc=doc):
                self.assertEqual(apply_patch(doc, [{"op": "test", "path": "", "value": doc}]), doc)

    def test_scalar_document_has_no_children(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch("text", [{"op": "add", "path": "/0", "value": "x"}])


if __name__ == "__main__":
    unittest.main()
