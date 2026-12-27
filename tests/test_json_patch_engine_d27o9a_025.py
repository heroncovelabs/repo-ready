from copy import deepcopy
import unittest

from repo_ready.json_patch_engine_d27o9a_025 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
)

class TestJsonPatch(unittest.TestCase):
    def test_all_operations_in_order(self) -> None:
        document = {"items": ["a", "b", "c"], "meta": {"old": True}}
        patch = [
            {"op": "add", "path": "/items/1", "value": "inserted"},
            {"op": "remove", "path": "/meta/old"},
            {"op": "replace", "path": "/items/0", "value": "A"},
            {"op": "move", "from": "/items/1", "path": "/items/3"},
            {"op": "copy", "from": "/items/0", "path": "/meta/current"},
            {"op": "test", "path": "/items", "value": ["A", "b", "c", "inserted"]},
        ]
        self.assertEqual(
            apply_patch(document, patch),
            {"items": ["A", "b", "c", "inserted"], "meta": {"current": "A"}},
        )
        self.assertEqual(document, {"items": ["a", "b", "c"], "meta": {"old": True}})

    def test_failed_test_rolls_back_document_and_preserves_patch(self) -> None:
        document = {"items": [{"count": 1}]}
        patch = [
            {"op": "add", "path": "/items/-", "value": {"count": 2}},
            {"op": "replace", "path": "/items/1/count", "value": 3},
            {"op": "remove", "path": "/items/0"},
            {"op": "test", "path": "/items/0/count", "value": 2},
        ]
        original_document, original_patch = deepcopy((document, patch))
        with self.assertRaisesRegex(JsonPatchError, "operation 3: test failed"):
            apply_patch(document, patch)
        self.assertEqual(document, original_document)
        self.assertEqual(patch, original_patch)

    def test_escaping_and_object_tokens(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/~0key//~01"), ("a/b", "~key", "", "~1"))
        document = {"a/b": {"~key": {"": {"~1": 1, "-": 2, "01": 3}}}}
        result = apply_patch(document, [
            {"op": "replace", "path": "/a~1b/~0key//~01", "value": 4},
            {"op": "copy", "from": "/a~1b/~0key//-", "path": "/a~1b/~0key//01"},
            {"op": "test", "path": "/a~1b/~0key//01", "value": 2},
        ])
        self.assertEqual(result, {"a/b": {"~key": {"": {"~1": 4, "-": 2, "01": 2}}}})

    def test_root_operations(self) -> None:
        self.assertEqual(apply_patch({"x": 1}, [
            {"op": "add", "path": "", "value": [1]},
            {"op": "replace", "path": "", "value": {"x": 2}},
            {"op": "copy", "from": "", "path": "/snapshot"},
            {"op": "move", "from": "/snapshot", "path": ""},
            {"op": "test", "path": "", "value": {"x": 2}},
        ]), {"x": 2})
        self.assertIsNone(apply_patch(1, [{"op": "remove", "path": ""}]))
        self.assertEqual(apply_patch(None, [
            {"op": "remove", "path": ""},
            {"op": "add", "path": "", "value": "new root"},
        ]), "new root")
        with self.assertRaises(JsonPatchError):
            apply_patch(None, [
                {"op": "remove", "path": ""},
                {"op": "test", "path": "", "value": None},
            ])

    def test_result_and_copies_do_not_alias_inputs_or_each_other(self) -> None:
        shared = {"values": [1]}
        document = {"a": shared, "b": shared}
        supplied = {"values": [2]}
        result = apply_patch(document, [
            {"op": "copy", "from": "/a", "path": "/c"},
            {"op": "add", "path": "/d", "value": supplied},
            {"op": "add", "path": "/a/values/-", "value": 3},
            {"op": "add", "path": "/d/values/-", "value": 4},
        ])
        self.assertEqual(result, {
            "a": {"values": [1, 3]}, "b": {"values": [1]},
            "c": {"values": [1]}, "d": {"values": [2, 4]},
        })
        self.assertEqual(shared, {"values": [1]})
        self.assertEqual(supplied, {"values": [2]})

    def test_json_equality(self) -> None:
        document = {"x": [1, True, None], "y": 2}
        self.assertEqual(apply_patch(document, [
            {"op": "test", "path": "", "value": {"y": 2.0, "x": [1.0, True, None]}},
        ]), document)
        with self.assertRaises(JsonPatchError):
            apply_patch(document, [
                {"op": "test", "path": "/x", "value": [True, 1, None]},
            ])

    def test_array_destinations(self) -> None:
        self.assertEqual(apply_patch(["a", "b"], [
            {"op": "add", "path": "/2", "value": "c"},
            {"op": "copy", "from": "/0", "path": "/-"},
            {"op": "move", "from": "/1", "path": "/-"},
        ]), ["a", "c", "a", "b"])

    def test_invalid_array_indices(self) -> None:
        for token in ("", "00", "01", "-1", "+1", " 0", "٠", "1.0", "2", "9" * 5000):
            with self.subTest(token=token[:20]):
                with self.assertRaises(JsonPatchError):
                    apply_patch([0], [{"op": "add", "path": "/" + token, "value": 1}])
        for token in ("-", "1"):
            with self.subTest(token=token):
                with self.assertRaises(JsonPatchError):
                    apply_patch([0], [{"op": "remove", "path": "/" + token}])
        with self.assertRaises(JsonPatchError):
            apply_patch([[]], [{"op": "add", "path": "/-/-", "value": 1}])

    def test_move_prefix_and_failed_destination(self) -> None:
        document = {"a/b": {"child": 1}, "ab": {}}
        for source, destination in (
            ("/a~1b", "/a~1b/child"),
            ("", "/ab"),
            ("/a~1b", "/missing/child"),
        ):
            with self.subTest(source=source, destination=destination):
                with self.assertRaises(JsonPatchError):
                    apply_patch(document, [
                        {"op": "move", "from": source, "path": destination},
                    ])
                self.assertEqual(document, {"a/b": {"child": 1}, "ab": {}})

        self.assertEqual(apply_patch({"a": 1, "ab": {}}, [
            {"op": "move", "from": "/a", "path": "/a"},
            {"op": "move", "from": "/a", "path": "/ab/child"},
        ]), {"ab": {"child": 1}})

    def test_invalid_paths_and_operations(self) -> None:
        document = {"scalar": 1}
        cases = [
            {"op": "add", "path": "/missing/child", "value": 1},
            {"op": "add", "path": "/scalar/child", "value": 1},
            {"op": "replace", "path": "/missing", "value": None},
            {"op": "remove", "path": "/missing"},
            {"op": "add", "path": "/bad~2", "value": 1},
            {"op": "add", "path": "/bad~", "value": 1},
            {"op": "add", "path": "#/x", "value": 1},
            {"op": "add", "path": 0, "value": 1},
            {"op": "copy", "from": "/bad~2", "path": "/x"},
            {"op": "copy", "from": "/missing", "path": "/x"},
            {"op": "move", "path": "/x"},
            {"op": "test", "path": "/scalar"},
            {"op": "remove"},
            {"op": "unknown", "path": "/x"},
            {"op": [], "path": "/x"},
            {},
            None,
        ]
        for operation in cases:
            with self.subTest(operation=operation):
                with self.assertRaises(JsonPatchError):
                    apply_patch(document, [operation])
                self.assertEqual(document, {"scalar": 1})
        with self.assertRaises(JsonPatchError):
            apply_patch(document, {"op": "remove", "path": ""})

    def test_add_overwrites_a_member_and_ignores_extra_fields(self) -> None:
        self.assertEqual(apply_patch({"x": 1}, [
            {"op": "add", "path": "/x", "value": None, "extra": True},
        ]), {"x": None})
