"""Tests for repo_ready.dead_export_detector."""

from __future__ import annotations

import dataclasses
import unittest

from repo_ready.dead_export_detector import DeadExport, detectDeadExports


def _pairs(findings: list[DeadExport]) -> list[tuple[str, str]]:
    return [(item.module, item.name) for item in findings]


class TestPublicApi(unittest.TestCase):
    def test_record_is_frozen_with_helpers(self) -> None:
        record = DeadExport(module="pkg.util", name="helper")
        self.assertEqual(record.qualified_name, "pkg.util:helper")
        self.assertEqual(record.to_dict(), {"module": "pkg.util", "name": "helper"})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            record.name = "other"  # type: ignore[misc]

    def test_empty_inputs(self) -> None:
        self.assertEqual(detectDeadExports({}, {}), [])

    def test_module_without_exports(self) -> None:
        self.assertEqual(detectDeadExports({"pkg.empty": []}, {}), [])


class TestDetection(unittest.TestCase):
    def test_unreferenced_exports_are_dead(self) -> None:
        modules = {"pkg.util": ["helper", "unused"], "pkg.io": ["read"]}
        references = {"app.main": ["pkg.util:helper"]}
        self.assertEqual(
            _pairs(detectDeadExports(modules, references)),
            [("pkg.io", "read"), ("pkg.util", "unused")],
        )

    def test_dotted_reference_uses_longest_module_prefix(self) -> None:
        modules = {"pkg": ["util"], "pkg.util": ["Parser", "helper"]}
        references = {"app": ["pkg.util.Parser.parse"]}
        self.assertEqual(
            _pairs(detectDeadExports(modules, references)),
            [("pkg", "util"), ("pkg.util", "helper")],
        )

    def test_colon_reference_with_attribute_path(self) -> None:
        modules = {"pkg.util": ["Parser", "helper"]}
        references = {"app": ["pkg.util:Parser.parse"]}
        self.assertEqual(
            _pairs(detectDeadExports(modules, references)),
            [("pkg.util", "helper")],
        )

    def test_submodule_attribute_of_package(self) -> None:
        modules = {"pkg": ["util", "other"]}
        references = {"app": ["pkg.util"]}
        self.assertEqual(
            _pairs(detectDeadExports(modules, references)), [("pkg", "other")]
        )

    def test_star_references_keep_every_export_alive(self) -> None:
        modules = {"pkg.a": ["x", "y"], "pkg.b": ["z"], "pkg.c": ["w"]}
        references = {"app": ["pkg.a:*", "pkg.b.*"]}
        self.assertEqual(
            _pairs(detectDeadExports(modules, references)), [("pkg.c", "w")]
        )

    def test_self_references_do_not_count(self) -> None:
        modules = {"pkg.util": ["helper", "inner"]}
        references = {
            "pkg.util": ["pkg.util:helper", "pkg.util:*"],
            "app": ["pkg.util.inner"],
        }
        self.assertEqual(
            _pairs(detectDeadExports(modules, references)),
            [("pkg.util", "helper")],
        )

    def test_reference_between_inventory_modules(self) -> None:
        modules = {"pkg.a": ["f"], "pkg.b": ["g"]}
        references = {"pkg.a": ["pkg.b:g"], "pkg.b": ["pkg.a.f"]}
        self.assertEqual(detectDeadExports(modules, references), [])

    def test_ignored_references(self) -> None:
        modules = {"pkg.util": ["helper"]}
        references = {
            "app": [
                "os.path.join",  # external module
                "pkg.util",  # bare module reference
                "pkg.util:missing",  # name the module does not export
                "pkg.utility.helper",  # module name only shares a prefix
                "other:*",  # star import of an unknown module
            ]
        }
        self.assertEqual(
            _pairs(detectDeadExports(modules, references)),
            [("pkg.util", "helper")],
        )

    def test_source_without_references(self) -> None:
        self.assertEqual(
            _pairs(detectDeadExports({"m": ["a"]}, {"app": []})), [("m", "a")]
        )


class TestNormalization(unittest.TestCase):
    def test_paths_and_whitespace_are_normalized(self) -> None:
        modules = {
            " src/pkg/__init__.py ": [" run "],
            "src\\pkg\\util.py": ["helper"],
        }
        references = {"app/main.py": [" src.pkg:run ", "src.pkg.util.helper"]}
        self.assertEqual(detectDeadExports(modules, references), [])

    def test_path_spelled_self_reference_is_still_self(self) -> None:
        modules = {"pkg/util.py": ["helper"]}
        references = {
            "pkg.util": ["pkg.util:helper"],
            "pkg/util.py": ["pkg.util:helper"],
        }
        self.assertEqual(
            _pairs(detectDeadExports(modules, references)), [("pkg.util", "helper")]
        )

    def test_duplicate_exports_and_aliased_modules_merge(self) -> None:
        modules = {"pkg/util.py": ["a", "a"], "pkg.util": ["b", "a"]}
        self.assertEqual(
            _pairs(detectDeadExports(modules, {})),
            [("pkg.util", "a"), ("pkg.util", "b")],
        )

    def test_colon_target_whitespace(self) -> None:
        modules = {"pkg": ["f"]}
        self.assertEqual(detectDeadExports(modules, {"app": ["pkg : f"]}), [])


class TestDeterminism(unittest.TestCase):
    def test_order_is_stable_regardless_of_input_order(self) -> None:
        modules = {"zeta": ["b", "a"], "alpha": ["Z", "_x", "a"], "mid": ["m"]}
        expected = [
            ("alpha", "Z"),
            ("alpha", "_x"),
            ("alpha", "a"),
            ("zeta", "a"),
            ("zeta", "b"),
        ]
        references = {"app": ["mid:m"]}
        reversed_modules = {
            key: list(reversed(value)) for key, value in reversed(modules.items())
        }
        self.assertEqual(_pairs(detectDeadExports(modules, references)), expected)
        self.assertEqual(
            _pairs(detectDeadExports(reversed_modules, references)), expected
        )

    def test_inputs_are_not_mutated(self) -> None:
        modules = {"pkg": ["a", "b"]}
        references = {"app": ["pkg:a"]}
        detectDeadExports(modules, references)
        self.assertEqual(modules, {"pkg": ["a", "b"]})
        self.assertEqual(references, {"app": ["pkg:a"]})

    def test_accepts_generators_and_tuples(self) -> None:
        modules = {"pkg": (name for name in ("a", "b"))}
        references = {"app": ("pkg.a",)}
        self.assertEqual(_pairs(detectDeadExports(modules, references)), [("pkg", "b")])


class TestErrors(unittest.TestCase):
    def test_non_mapping_arguments(self) -> None:
        with self.assertRaises(TypeError):
            detectDeadExports([("pkg", ["a"])], {})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            detectDeadExports({}, ["pkg:a"])  # type: ignore[arg-type]

    def test_bare_string_name_lists(self) -> None:
        with self.assertRaises(TypeError):
            detectDeadExports({"pkg": "a"}, {})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            detectDeadExports({"pkg": ["a"]}, {"app": "pkg:a"})  # type: ignore[dict-item]

    def test_non_iterable_and_non_string_items(self) -> None:
        with self.assertRaises(TypeError):
            detectDeadExports({"pkg": 3}, {})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            detectDeadExports({"pkg": [1]}, {})  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            detectDeadExports({1: ["a"]}, {})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            detectDeadExports({"pkg": ["a"]}, {"app": [None]})  # type: ignore[list-item]

    def test_malformed_names(self) -> None:
        for modules in (
            {"": ["a"]},
            {"pkg..util": ["a"]},
            {"1pkg": ["a"]},
            {"pkg": ["a.b"]},
            {"pkg": [""]},
            {"pkg": ["has space"]},
        ):
            with self.subTest(modules=modules), self.assertRaises(ValueError):
                detectDeadExports(modules, {})

    def test_malformed_targets(self) -> None:
        for target in ("", "pkg:", ":a", "pkg:a:b", "pkg..a", "pkg.a-b", "*", "pkg:a.*"):
            with self.subTest(target=target), self.assertRaises(ValueError):
                detectDeadExports({"pkg": ["a"]}, {"app": [target]})


if __name__ == "__main__":
    unittest.main()
