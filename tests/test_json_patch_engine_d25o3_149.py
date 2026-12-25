import unittest

from repo_ready.json_patch_engine_d25o3_149 import JsonPatchError, apply_patch, parse_pointer


class TestPointer(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_tokens_and_escapes(self) -> None:
        self.assertEqual(parse_pointer("/a/b"), ["a", "b"])
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])
        self.assertEqual(parse_pointer("/"), [""])

    def test_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_invalid_tilde(self) -> None:
        for pointer in ("/a~", "/a~2", "/~"):
            with self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_non_string_pointer(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer(None)


class TestAdd(unittest.TestCase):
    def test_add_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 5}]), {"a": 5})

    def test_insert_into_list(self) -> None:
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])

    def test_append_with_dash(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])

    def test_add_at_end_index(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [0]}]), [0])

    def test_add_index_beyond_end_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])

    def test_add_missing_parent_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_requires_value(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])


class TestRemove(unittest.TestCase):
    def test_remove_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_item(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_root_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_remove_dash_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])


class TestReplace(unittest.TestCase):
    def test_replace_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"})

    def test_replace_list_item(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 9}]), [9, 2])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "replace", "path": "", "value": {}}]), {})

    def test_replace_missing_member_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_out_of_range_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 1}])


class TestMoveCopy(unittest.TestCase):
    def test_move_member(self) -> None:
        result = apply_patch({"a": {"x": 1}}, [{"op": "move", "from": "/a/x", "path": "/b"}])
        self.assertEqual(result, {"a": {}, "b": 1})

    def test_move_list_item(self) -> None:
        result = apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/2"}])
        self.assertEqual(result, [2, 3, 1])

    def test_move_into_own_descendant_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_missing_source_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])

    def test_copy_member_is_independent(self) -> None:
        source = {"a": [1]}
        result = apply_patch(source, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": [1], "b": [1]})
        result["b"].append(2)
        self.assertEqual(result["a"], [1])

    def test_copy_missing_source_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])


class TestTest(unittest.TestCase):
    def test_test_passes(self) -> None:
        document = {"a": [1, {"b": None}]}
        self.assertEqual(apply_patch(document, [{"op": "test", "path": "/a", "value": [1, {"b": None}]}]), document)

    def test_bool_is_not_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_failure_rolls_back_whole_patch(self) -> None:
        document = {"a": 1}
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "test", "path": "/a", "value": 99},
            {"op": "add", "path": "/c", "value": 3},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(document, patch)
        self.assertEqual(document, {"a": 1})

    def test_test_missing_member_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])


class TestErrors(unittest.TestCase):
    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})

    def test_operation_must_be_object(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_unknown_operation(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "merge", "path": "", "value": 1}])

    def test_leading_zero_index_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_non_numeric_index_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/x", "value": 0}])

    def test_descend_into_scalar_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 0}])


class TestNoMutation(unittest.TestCase):
    def test_input_is_not_mutated(self) -> None:
        document = {"a": [1, {"b": 2}]}
        patch = [{"op": "add", "path": "/a/1/c", "value": [3]}]
        before_doc = {"a": [1, {"b": 2}]}
        before_patch = [{"op": "add", "path": "/a/1/c", "value": [3]}]
        result = apply_patch(document, patch)
        self.assertEqual(document, before_doc)
        self.assertEqual(patch, before_patch)
        self.assertEqual(result, {"a": [1, {"b": 2, "c": [3]}]})

    def test_escaped_pointer_applies(self) -> None:
        result = apply_patch({"a/b": 1, "m~n": 2}, [{"op": "replace", "path": "/a~1b", "value": 5}])
        self.assertEqual(result, {"a/b": 5, "m~n": 2})


if __name__ == "__main__":
    unittest.main()
