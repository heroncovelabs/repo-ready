import copy
import unittest

from repo_ready.json_patch_engine_d25o1_144 import JsonPatchError, apply_patch, parse_pointer


class ParsePointerTestCase(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_unescapes_tilde_sequences_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        # "~01" is "~" followed by "1", not "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_rejects_invalid_pointers(self) -> None:
        for pointer in ("a/b", "/a~2", "/a~", None):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)


class OperationsTestCase(unittest.TestCase):
    def test_add_to_object_array_and_end(self) -> None:
        doc = {"a": [1, 3]}
        patch = [
            {"op": "add", "path": "/b", "value": {"c": 1}},
            {"op": "add", "path": "/a/1", "value": 2},
            {"op": "add", "path": "/a/-", "value": 4},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": [1, 2, 3, 4], "b": {"c": 1}})

    def test_add_replaces_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        doc = {"a": {"b": 1, "c": 2}, "l": [1, 2, 3]}
        patch = [{"op": "remove", "path": "/a/b"}, {"op": "remove", "path": "/l/0"}]
        self.assertEqual(apply_patch(doc, patch), {"a": {"c": 2}, "l": [2, 3]})

    def test_replace(self) -> None:
        doc = {"a": 1, "l": [1, 2]}
        patch = [
            {"op": "replace", "path": "/a", "value": "x"},
            {"op": "replace", "path": "/l/1", "value": None},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": "x", "l": [1, None]})

    def test_move(self) -> None:
        doc = {"a": {"b": 1}, "l": [1, 2, 3]}
        patch = [
            {"op": "move", "from": "/a/b", "path": "/c"},
            {"op": "move", "from": "/l/0", "path": "/l/-"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {}, "c": 1, "l": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"b": [1]}}, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        result["c"]["b"].append(2)
        self.assertEqual(result["a"], {"b": [1]})

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": True}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": True}]}]), doc)
        for value in ([1, {"b": 1}], [1.0], 2):
            with self.subTest(value=value), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": "/a", "value": value}])

    def test_escaped_keys(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        patch = [
            {"op": "test", "path": "/a~1b", "value": 1},
            {"op": "replace", "path": "/m~0n", "value": 3},
            {"op": "add", "path": "/x~1y~0z", "value": 4},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a/b": 1, "m~n": 3, "x/y~z": 4})

    def test_does_not_mutate_input_or_share_values(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        original = copy.deepcopy(doc)
        value = {"k": []}
        result = apply_patch(doc, [{"op": "add", "path": "/b/d", "value": value}, {"op": "remove", "path": "/a/0"}])
        self.assertEqual(doc, original)
        value["k"].append(1)
        self.assertEqual(result["b"]["d"], {"k": []})


class AtomicityTestCase(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "l": [1]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/l/-", "value": 2},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_any_failure_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": 1}}
        original = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "remove", "path": "/a/b"}, {"op": "remove", "path": "/missing"}])
        self.assertEqual(doc, original)


class EdgeErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, doc, patch) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)

    def test_invalid_array_indices(self) -> None:
        doc = {"l": [1, 2]}
        for op in (
            {"op": "add", "path": "/l/3", "value": 0},
            {"op": "add", "path": "/l/01", "value": 0},
            {"op": "add", "path": "/l/-1", "value": 0},
            {"op": "replace", "path": "/l/2", "value": 0},
            {"op": "replace", "path": "/l/-", "value": 0},
            {"op": "remove", "path": "/l/x"},
            {"op": "test", "path": "/l/-", "value": 0},
        ):
            with self.subTest(op=op):
                self.assertPatchFails(doc, [op])

    def test_add_at_array_length_appends(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {"b": 1}, "s": "text"}
        for op in (
            {"op": "add", "path": "/x/y", "value": 0},
            {"op": "add", "path": "/s/0", "value": 0},
            {"op": "remove", "path": "/a/c"},
            {"op": "replace", "path": "/a/c", "value": 0},
            {"op": "test", "path": "/a/b/c", "value": 0},
            {"op": "copy", "from": "/nope", "path": "/c"},
            {"op": "move", "from": "/nope", "path": "/c"},
            {"op": "remove", "path": ""},
        ):
            with self.subTest(op=op):
                self.assertPatchFails(doc, [op])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "", "path": "/a/x"}])
        # A sibling sharing a string prefix is not a descendant.
        result = apply_patch({"a": 1, "b": {}}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"b": {}, "ab": 1})

    def test_malformed_patches(self) -> None:
        for patch in (
            {"op": "add"},
            ["not an op"],
            [{"op": "bogus", "path": "/a"}],
            [{"path": "/a", "value": 1}],
            [{"op": "add", "value": 1}],
            [{"op": "add", "path": "/a"}],
            [{"op": "copy", "path": "/a"}],
            [{"op": "add", "path": "a", "value": 1}],
        ):
            with self.subTest(patch=patch):
                self.assertPatchFails({}, patch)


if __name__ == "__main__":
    unittest.main()
