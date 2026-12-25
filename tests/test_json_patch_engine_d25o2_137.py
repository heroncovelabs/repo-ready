import copy
import unittest

from repo_ready.json_patch_engine_d25o2_137 import JsonPatchError, apply_patch, parse_pointer


class ParsePointerTestCase(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])
        # ~01 must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_rejects_invalid_pointers(self) -> None:
        for pointer in ("a/b", "/a~2", "/a~", "/~~01"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)
        with self.assertRaises(JsonPatchError):
            parse_pointer(5)


class OperationTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": {"b": 1}, "list": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/c", "value": 2},
                {"op": "add", "path": "/list/1", "value": 2},
                {"op": "add", "path": "/list/-", "value": 4},
                {"op": "add", "path": "/list/4", "value": 5},
            ],
        )
        self.assertEqual(result, {"a": {"b": 1, "c": 2}, "list": [1, 2, 3, 4, 5]})

    def test_add_replaces_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2, 3]},
            [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}],
        )
        self.assertEqual(result, {"b": [1, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2]},
            [{"op": "replace", "path": "/a", "value": "x"}, {"op": "replace", "path": "/b/0", "value": 9}],
        )
        self.assertEqual(result, {"a": "x", "b": [9, 2]})

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        doc = {"a": {"b": 1}}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"b": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/c"},
                {"op": "add", "path": "/c/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": "x"}], "t": True, "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/t", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/n", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": "y"}])

    def test_escaped_paths(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        result = apply_patch(
            doc,
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "move", "from": "/m~0n", "path": "/x~1y~0z"},
            ],
        )
        self.assertEqual(result, {"a/b": 10, "x/y~z": 2})


class AtomicityTestCase(unittest.TestCase):
    def test_does_not_mutate_input_on_success(self) -> None:
        doc = {"a": {"b": [1, 2]}}
        original = copy.deepcopy(doc)
        value = {"nested": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/a/c", "value": value}])
        self.assertEqual(doc, original)
        value["nested"].append(2)
        self.assertEqual(result["a"]["c"], {"nested": [1]})

    def test_rollback_after_failed_test_op(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "replace", "path": "/a", "value": 5},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_rollback_after_failed_later_op(self) -> None:
        doc = {"a": {"b": 1}}
        original = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "remove", "path": "/a/b"}, {"op": "remove", "path": "/missing"}])
        self.assertEqual(doc, original)


class EdgeErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, doc, patch) -> None:
        original = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_invalid_array_indices(self) -> None:
        doc = {"list": [1, 2]}
        for path in ("/list/01", "/list/-1", "/list/x", "/list/3", "/list/1.0", "/list/١"):
            with self.subTest(path=path):
                self.assertPatchFails(doc, [{"op": "add", "path": path, "value": 0}])
        self.assertPatchFails(doc, [{"op": "replace", "path": "/list/2", "value": 0}])
        self.assertPatchFails(doc, [{"op": "remove", "path": "/list/-"}])
        self.assertPatchFails(doc, [{"op": "test", "path": "/list/-", "value": 1}])

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {"b": 1}, "s": "text"}
        self.assertPatchFails(doc, [{"op": "add", "path": "/missing/c", "value": 1}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/s/x", "value": 1}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/b/c", "value": 1}])
        self.assertPatchFails(doc, [{"op": "remove", "path": "/a/missing"}])
        self.assertPatchFails(doc, [{"op": "replace", "path": "/a/missing", "value": 1}])
        self.assertPatchFails(doc, [{"op": "copy", "from": "/nope", "path": "/c"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "/nope", "path": "/c"}])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "", "path": "/x"}])

    def test_move_to_sibling_with_shared_name_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_remove_root_is_rejected(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        self.assertPatchFails(doc, [{"op": "frobnicate", "path": "/a"}])
        self.assertPatchFails(doc, [{"path": "/a"}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/b"}])
        self.assertPatchFails(doc, [{"op": "move", "path": "/b"}])
        self.assertPatchFails(doc, [{"op": "add", "path": "b", "value": 1}])
        self.assertPatchFails(doc, ["not an operation"])
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, {"op": "add"})


if __name__ == "__main__":
    unittest.main()
