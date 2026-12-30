import copy
import unittest

from repo_ready.d30b_json_patch_243 import (
    OPERATIONS,
    JsonPatchError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


class ParsePointerTests(unittest.TestCase):
    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), ())

    def test_splits_and_unescapes_tokens(self):
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ("a/b", "m~n", "~1"))

    def test_empty_tokens_are_kept(self):
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("/a//b/"), ("a", "", "b", ""))

    def test_rejects_malformed_pointers(self):
        for pointer in ["a", "a/b", "/a~", "/a~2", "/~x", "/a~/b", " /a", "\n"]:
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)

    def test_rejects_non_string_pointer(self):
        for pointer in [None, 0, ["a"], b"/a"]:
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)


class ParsePatchTests(unittest.TestCase):
    def test_supported_operations(self):
        self.assertEqual(OPERATIONS, ("add", "remove", "replace", "test"))

    def test_empty_patch(self):
        self.assertEqual(parse_patch([]), ())

    def test_builds_records_in_order(self):
        patch = parse_patch(
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/b~1c"},
            ]
        )
        self.assertEqual(
            patch,
            (
                PatchOperation(op="add", path="/a", tokens=("a",), value=1),
                PatchOperation(op="remove", path="/b~1c", tokens=("b/c",)),
            ),
        )

    def test_value_is_copied(self):
        value = {"x": [1]}
        patch = parse_patch([{"op": "add", "path": "/a", "value": value}])
        value["x"].append(2)
        self.assertEqual(patch[0].value, {"x": [1]})

    def test_rejects_non_sequence_patch(self):
        for patch in [None, "add", b"add", {"op": "add"}, 5]:
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError):
                    parse_patch(patch)

    def test_rejects_malformed_operations(self):
        cases = [
            None,
            ["op", "add"],
            {},
            {"path": "/a", "value": 1},
            {"op": "move", "path": "/a", "from": "/b"},
            {"op": "copy", "path": "/a", "from": "/b"},
            {"op": "ADD", "path": "/a", "value": 1},
            {"op": "add ", "path": "/a", "value": 1},
            {"op": None, "path": "/a", "value": 1},
            {"op": ["add"], "path": "/a", "value": 1},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "remove", "path": "/a", "value": 1},
            {"op": "add", "path": "/a", "value": 1, "extra": True},
            {"op": "add", "path": "/a", "value": 1, 7: True},
            {"op": "add", "path": "a", "value": 1},
            {"op": "add", "path": None, "value": 1},
            {"op": "add", "path": "/a~2", "value": 1},
        ]
        for raw in cases:
            with self.subTest(raw=raw):
                with self.assertRaises(JsonPatchError):
                    parse_patch([raw])

    def test_error_names_operation_index(self):
        with self.assertRaisesRegex(JsonPatchError, "operation 1"):
            parse_patch([{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}])

    def test_rejects_non_json_values(self):
        cyclic = []
        cyclic.append(cyclic)
        for value in [
            float("nan"),
            float("inf"),
            -float("inf"),
            (1, 2),
            {1, 2},
            b"bytes",
            object(),
            {1: "a"},
            {"a": [float("nan")]},
            [{"k": (1,)}],
            cyclic,
        ]:
            with self.subTest(value=value):
                with self.assertRaises(JsonPatchError):
                    parse_patch([{"op": "add", "path": "/a", "value": value}])

    def test_accepts_shared_non_cyclic_values(self):
        shared = [1]
        patch = parse_patch([{"op": "add", "path": "/a", "value": [shared, shared]}])
        self.assertEqual(patch[0].value, [[1], [1]])


class AddTests(unittest.TestCase):
    def test_adds_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_replaces_existing_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": [2]}]), {"a": [2]})

    def test_adds_empty_and_escaped_keys(self):
        result = apply_patch(
            {},
            [
                {"op": "add", "path": "/", "value": "empty"},
                {"op": "add", "path": "/a~1b", "value": "slash"},
                {"op": "add", "path": "/m~0n", "value": "tilde"},
            ],
        )
        self.assertEqual(result, {"": "empty", "a/b": "slash", "m~n": "tilde"})

    def test_inserts_into_array_at_boundaries(self):
        doc = {"xs": [1, 2]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/xs/0", "value": 0}]), {"xs": [0, 1, 2]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/xs/1", "value": 9}]), {"xs": [1, 9, 2]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/xs/2", "value": 3}]), {"xs": [1, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/xs/-", "value": 3}]), {"xs": [1, 2, 3]})

    def test_adds_to_empty_array(self):
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": "a"}]), ["a"])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/-", "value": "a"}]), ["a"])

    def test_add_at_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_added_values_are_not_aliased(self):
        value = {"k": []}
        result = apply_patch(
            {},
            [{"op": "add", "path": "/a", "value": value}, {"op": "add", "path": "/b", "value": value}],
        )
        result["a"]["k"].append(1)
        self.assertEqual(result["b"], {"k": []})
        self.assertEqual(value, {"k": []})

    def test_rejects_bad_array_indexes(self):
        for token in ["3", "01", "-1", "+1", "1.0", "1e0", " 1", "1 ", "1\n", "", "x", "١"]:
            with self.subTest(token=token):
                with self.assertRaises(JsonPatchError):
                    apply_patch([1, 2], [{"op": "add", "path": f"/{token}", "value": 0}])

    def test_rejects_missing_parent(self):
        with self.assertRaisesRegex(JsonPatchError, "does not exist"):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_rejects_scalar_parent(self):
        for doc in [{"a": 1}, {"a": "s"}, {"a": None}]:
            with self.subTest(doc=doc):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "add", "path": "/a/b", "value": 1}])


class RemoveTests(unittest.TestCase):
    def test_removes_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_removes_array_items_at_boundaries(self):
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/0"}]), [2, 3])
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/2"}]), [1, 2])

    def test_removes_nested_value(self):
        doc = {"a": {"b": [{"c": 1, "d": 2}]}}
        self.assertEqual(apply_patch(doc, [{"op": "remove", "path": "/a/b/0/c"}]), {"a": {"b": [{"d": 2}]}})

    def test_rejects_missing_targets(self):
        cases = [
            ({}, "/a"),
            ({"a": 1}, "/b"),
            ([], "/0"),
            ([1], "/1"),
            ([1], "/-"),
            ([1], "/01"),
            ({"a": [1]}, "/a/-"),
        ]
        for doc, path in cases:
            with self.subTest(doc=doc, path=path):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "remove", "path": path}])

    def test_rejects_removing_root(self):
        with self.assertRaisesRegex(JsonPatchError, "root"):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replaces_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": None}]), {"a": None})

    def test_replaces_array_item(self):
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 9}]), [1, 9])

    def test_replaces_root(self):
        self.assertEqual(apply_patch([1], [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_rejects_missing_targets(self):
        for doc, path in [({}, "/a"), ([1], "/1"), ([1], "/-"), ({"a": {}}, "/a/b")]:
            with self.subTest(doc=doc, path=path):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "replace", "path": path, "value": 0}])


class TestOperationTests(unittest.TestCase):
    def test_passes_on_equal_values(self):
        doc = {"a": [1, {"b": "c"}], "n": 1, "f": True, "z": None}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "c"}]},
            {"op": "test", "path": "/a/1/b", "value": "c"},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/f", "value": True},
            {"op": "test", "path": "/z", "value": None},
            {"op": "test", "path": "", "value": copy.deepcopy(doc)},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_fails_on_json_unequal_values(self):
        cases = [
            (1, True),
            (True, 1),
            (0, False),
            (None, False),
            ("1", 1),
            ([1, 2], [2, 1]),
            ([1], [1, 1]),
            ({"a": 1}, {"a": 1, "b": 2}),
            ({"a": 1}, {"a": True}),
            ([], {}),
        ]
        for actual, expected in cases:
            with self.subTest(actual=actual, expected=expected):
                with self.assertRaisesRegex(JsonPatchError, "test failed"):
                    apply_patch({"v": actual}, [{"op": "test", "path": "/v", "value": expected}])

    def test_fails_on_missing_target(self):
        with self.assertRaisesRegex(JsonPatchError, "does not exist"):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])


class AtomicityTests(unittest.TestCase):
    def test_failure_leaves_document_untouched(self):
        doc = {"a": [1, 2], "b": {"c": 1}}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "replace", "path": "/missing", "value": 0},
        ]
        with self.assertRaisesRegex(JsonPatchError, r"operation 2 \(replace '/missing'\)"):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_failed_test_rolls_back_earlier_operations(self):
        doc = {"version": 1, "items": []}
        patch = [
            {"op": "add", "path": "/items/-", "value": "x"},
            {"op": "test", "path": "/version", "value": 2},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, {"version": 1, "items": []})

    def test_success_does_not_mutate_input(self):
        doc = {"a": {"b": [1]}}
        result = apply_patch(doc, [{"op": "add", "path": "/a/b/-", "value": 2}])
        self.assertEqual(result, {"a": {"b": [1, 2]}})
        self.assertEqual(doc, {"a": {"b": [1]}})

    def test_invalid_patch_is_rejected_before_any_operation(self):
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "remove", "path": "/a"}, {"op": "nope", "path": "/a"}])
        self.assertEqual(doc, {"a": 1})


class ApplyPatchTests(unittest.TestCase):
    def test_empty_patch_returns_equal_copy(self):
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)

    def test_scalar_documents(self):
        self.assertEqual(apply_patch(None, [{"op": "test", "path": "", "value": None}]), None)
        self.assertEqual(apply_patch(5, [{"op": "replace", "path": "", "value": 6}]), 6)

    def test_operations_apply_in_order(self):
        patch = [
            {"op": "add", "path": "/xs", "value": []},
            {"op": "add", "path": "/xs/-", "value": "a"},
            {"op": "add", "path": "/xs/0", "value": "b"},
            {"op": "replace", "path": "/xs/1", "value": "c"},
            {"op": "test", "path": "/xs", "value": ["b", "c"]},
            {"op": "remove", "path": "/xs/0"},
        ]
        self.assertEqual(apply_patch({}, patch), {"xs": ["c"]})

    def test_rfc_6902_appendix_example(self):
        doc = {"foo": ["bar", "baz"]}
        patch = [{"op": "add", "path": "/foo/1", "value": "qux"}]
        self.assertEqual(apply_patch(doc, patch), {"foo": ["bar", "qux", "baz"]})

    def test_rejects_non_json_documents(self):
        for doc in [(1,), {1: "a"}, {"a": float("nan")}, {"a": {1, 2}}]:
            with self.subTest(doc=doc):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [])

    def test_error_is_value_error(self):
        self.assertTrue(issubclass(JsonPatchError, ValueError))


if __name__ == "__main__":
    unittest.main()
