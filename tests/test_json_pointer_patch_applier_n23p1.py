import unittest

from repo_ready.json_pointer_patch_applier_n23p1 import (
    PatchError,
    apply_patch,
    parse_pointer,
)


class TestPointer(unittest.TestCase):
    def test_parse(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_parse_errors(self) -> None:
        for bad in ("a", "/~", "/~2", "/a~"):
            with self.assertRaises(PatchError):
                parse_pointer(bad)
        with self.assertRaises(PatchError):
            parse_pointer(1)  # type: ignore[arg-type]


class TestApply(unittest.TestCase):
    def test_add_object_and_array(self) -> None:
        doc = {"a": [1, 2]}
        out = apply_patch(doc, [
            {"op": "add", "path": "/b", "value": 1},
            {"op": "add", "path": "/a/1", "value": 9},
            {"op": "add", "path": "/a/-", "value": 7},
            {"op": "add", "path": "/a/4", "value": 8},
        ])
        self.assertEqual(out, {"a": [1, 9, 2, 7, 8], "b": 1})
        self.assertEqual(doc, {"a": [1, 2]})

    def test_replace_remove(self) -> None:
        out = apply_patch({"a/b": {"x": 1}, "l": [1, 2]}, [
            {"op": "replace", "path": "/a~1b/x", "value": 2},
            {"op": "remove", "path": "/l/0"},
        ])
        self.assertEqual(out, {"a/b": {"x": 2}, "l": [2]})

    def test_root_replace_and_add(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "replace", "path": "", "value": [1]}]), [1])
        self.assertEqual(apply_patch(1, [{"op": "add", "path": "", "value": 2}]), 2)

    def test_value_copied(self) -> None:
        val = {"k": [1]}
        out = apply_patch({}, [{"op": "add", "path": "/v", "value": val}])
        val["k"].append(2)
        self.assertEqual(out, {"v": {"k": [1]}})

    def test_test_op(self) -> None:
        doc = {"a": {"b": [1, "x"]}}
        self.assertEqual(
            apply_patch(doc, [{"op": "test", "path": "/a", "value": {"b": [1, "x"]}}]), doc
        )
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "", "value": doc}]), doc)

    def test_test_failures(self) -> None:
        for path, val in (("/a", 2), ("/a", True), ("/b", False), ("/l/0", True), ("", 1)):
            with self.assertRaises(PatchError):
                apply_patch({"a": 1, "b": 0, "l": [1]}, [{"op": "test", "path": path, "value": val}])

    def test_empty_patch(self) -> None:
        doc = {"a": 1}
        out = apply_patch(doc, [])
        self.assertEqual(out, doc)
        self.assertIsNot(out, doc)

    def test_failure_leaves_input(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(PatchError):
            apply_patch(doc, [
                {"op": "add", "path": "/b", "value": 1},
                {"op": "remove", "path": "/zz"},
            ])
        self.assertEqual(doc, {"a": 1})

    def test_errors(self) -> None:
        cases = [
            [{"op": "move", "path": "/a", "from": "/b"}],
            [{"op": "add", "path": "/a"}],
            [{"op": "remove"}],
            [{"op": "remove", "path": "/a", "value": 1}],
            [{"op": "add", "path": "/a", "value": 1, "extra": 1}],
            [{"op": "remove", "path": ""}],
            [{"op": "remove", "path": "/missing"}],
            [{"op": "replace", "path": "/missing", "value": 1}],
            [{"op": "add", "path": "/x/y", "value": 1}],
            [{"op": "add", "path": "/a/y", "value": 1}],
            [{"op": "add", "path": "/l/5", "value": 1}],
            [{"op": "add", "path": "/l/01", "value": 1}],
            [{"op": "add", "path": "/l/x", "value": 1}],
            [{"op": "add", "path": "/l/-1", "value": 1}],
            [{"op": "remove", "path": "/l/-"}],
            [{"op": "remove", "path": "/l/2"}],
            [{"op": "replace", "path": "/l/2", "value": 1}],
            [{"op": "add", "path": "bad", "value": 1}],
            [{"op": 5, "path": "/a"}],
            ["nope"],
        ]
        for patch in cases:
            with self.subTest(patch=patch):
                with self.assertRaises(PatchError):
                    apply_patch({"a": 1, "l": [1, 2]}, patch)

    def test_bad_patch_type(self) -> None:
        for bad in ("x", {"op": "add"}, None):
            with self.assertRaises(PatchError):
                apply_patch({}, bad)  # type: ignore[arg-type]

    def test_empty_key(self) -> None:
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/", "value": 1}]), {"": 1}
        )


if __name__ == "__main__":
    unittest.main()
