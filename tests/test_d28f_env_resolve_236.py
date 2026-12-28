"""Tests for repo_ready.d28f_env_resolve_236."""

from __future__ import annotations

import dataclasses
import unittest
from types import MappingProxyType

from repo_ready.d28f_env_resolve_236 import (
    EnvCycleError,
    EnvResolution,
    EnvResolveError,
    EnvTemplateError,
    MissingReference,
    MissingVariableError,
    merge_layers,
    resolve_env,
)


class TestMergeLayers(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(merge_layers([]), {})
        self.assertEqual(merge_layers([{}, {}]), {})
        self.assertEqual(resolve_env([]), EnvResolution(values={}, missing=()))

    def test_later_layers_override_and_keys_are_sorted(self) -> None:
        merged = merge_layers([{"B": "1", "A": "1"}, {"B": "2"}, MappingProxyType({"C": "3"})])
        self.assertEqual(merged, {"A": "1", "B": "2", "C": "3"})
        self.assertEqual(list(merged), ["A", "B", "C"])

    def test_rejects_non_sequence_layers(self) -> None:
        for bad in ("A=1", b"A=1", {"A": "1"}, None, 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                merge_layers(bad)  # type: ignore[arg-type]

    def test_rejects_non_mapping_layer(self) -> None:
        with self.assertRaisesRegex(TypeError, "layer 1 must be a mapping"):
            merge_layers([{}, [("A", "1")]])  # type: ignore[list-item]

    def test_rejects_non_string_names_and_values(self) -> None:
        with self.assertRaisesRegex(TypeError, "names must be str"):
            merge_layers([{1: "x"}])  # type: ignore[dict-item]
        with self.assertRaisesRegex(TypeError, "value of A must be str"):
            merge_layers([{"A": 1}])  # type: ignore[dict-item]
        with self.assertRaisesRegex(TypeError, "value of A must be str"):
            merge_layers([{"A": None}])  # type: ignore[dict-item]

    def test_rejects_invalid_names(self) -> None:
        for name in ("", "1A", "A-B", "A B", "A.B", "é"):
            with self.subTest(name=name), self.assertRaises(EnvResolveError):
                merge_layers([{name: "x"}])

    def test_accepts_boundary_names(self) -> None:
        merged = merge_layers([{"_": "a", "a": "b", "A_1": "c"}])
        self.assertEqual(list(merged), ["A_1", "_", "a"])


class TestResolve(unittest.TestCase):
    def test_plain_values_pass_through(self) -> None:
        result = resolve_env([{"A": "hello", "B": ""}])
        self.assertEqual(result.values, {"A": "hello", "B": ""})
        self.assertEqual(result.missing, ())
        self.assertTrue(result.ok)

    def test_references_resolve_transitively(self) -> None:
        layer = {
            "URL": "${SCHEME}://${HOST}:${PORT}",
            "HOST": "${NAME}.local",
            "NAME": "db",
            "SCHEME": "http",
            "PORT": "5432",
        }
        result = resolve_env([layer])
        self.assertEqual(result.values["URL"], "http://db.local:5432")
        self.assertEqual(result.values["HOST"], "db.local")

    def test_resolution_uses_merged_layers(self) -> None:
        base = {"HOST": "localhost", "URL": "http://${HOST}"}
        override = {"HOST": "example.org"}
        self.assertEqual(resolve_env([base, override]).values["URL"], "http://example.org")

    def test_default_used_when_unset_or_empty(self) -> None:
        result = resolve_env([{"EMPTY": "", "A": "${UNSET:-x}", "B": "${EMPTY:-y}", "C": "${SET:-z}", "SET": "v"}])
        self.assertEqual(result.values["A"], "x")
        self.assertEqual(result.values["B"], "y")
        self.assertEqual(result.values["C"], "v")
        self.assertTrue(result.ok)

    def test_empty_default(self) -> None:
        result = resolve_env([{"A": "[${UNSET:-}]"}])
        self.assertEqual(result.values["A"], "[]")
        self.assertTrue(result.ok)

    def test_default_containing_specials(self) -> None:
        result = resolve_env([{"A": "${UNSET:-a:-b $x {y $$}"}])
        self.assertEqual(result.values["A"], "a:-b $x {y $")

    def test_nested_defaults(self) -> None:
        result = resolve_env([{"B": "bee", "A": "${X:-${Y:-${B}}}", "C": "${X:-${Y:-deep}}"}])
        self.assertEqual(result.values["A"], "bee")
        self.assertEqual(result.values["C"], "deep")

    def test_unused_default_is_not_expanded(self) -> None:
        result = resolve_env([{"SET": "v", "A": "${SET:-${MISSING}}", "B": "${SET:-${A}}"}])
        self.assertEqual(result.values["A"], "v")
        self.assertEqual(result.values["B"], "v")
        self.assertTrue(result.ok)

    def test_dollar_escapes_and_literals(self) -> None:
        result = resolve_env([{"A": "$$HOME", "B": "cost $5", "C": "$", "D": "$$${A}", "E": "{}"}])
        self.assertEqual(result.values, {"A": "$HOME", "B": "cost $5", "C": "$", "D": "$$HOME", "E": "{}"})

    def test_values_are_sorted_by_name(self) -> None:
        result = resolve_env([{"b": "1"}, {"A": "2", "_z": "3"}])
        self.assertEqual(list(result.values), ["A", "_z", "b"])


class TestMissing(unittest.TestCase):
    def test_missing_reference_expands_empty_and_is_reported(self) -> None:
        result = resolve_env([{"URL": "http://${HOST}/${PATH}", "B": "${HOST}"}])
        self.assertEqual(result.values["URL"], "http:///")
        self.assertFalse(result.ok)
        self.assertEqual(
            result.missing,
            (
                MissingReference("B", "HOST"),
                MissingReference("URL", "HOST"),
                MissingReference("URL", "PATH"),
            ),
        )

    def test_repeated_missing_reference_reported_once(self) -> None:
        result = resolve_env([{"A": "${X}${X}"}])
        self.assertEqual(result.missing, (MissingReference("A", "X"),))

    def test_missing_inside_used_default_is_attributed_to_owner(self) -> None:
        result = resolve_env([{"A": "${X:-${Y}}"}])
        self.assertEqual(result.missing, (MissingReference("A", "Y"),))

    def test_strict_mode_raises_with_all_missing(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_env([{"B": "${Y}", "A": "${X}"}], strict=True)
        self.assertEqual(ctx.exception.missing, (MissingReference("A", "X"), MissingReference("B", "Y")))
        self.assertIn("A -> X, B -> Y", str(ctx.exception))
        self.assertIsInstance(ctx.exception, EnvResolveError)

    def test_strict_mode_passes_when_complete(self) -> None:
        result = resolve_env([{"A": "${B}", "B": "b"}], strict=True)
        self.assertEqual(result.values, {"A": "b", "B": "b"})


class TestCycles(unittest.TestCase):
    def test_self_reference(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([{"A": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "A"))
        self.assertIn("A -> A", str(ctx.exception))

    def test_cycle_is_reported_deterministically(self) -> None:
        layers = [{"C": "${A}", "B": "${C}", "A": "${B}", "D": "${A}"}]
        for _ in range(3):
            with self.assertRaises(EnvCycleError) as ctx:
                resolve_env(layers)
            self.assertEqual(ctx.exception.cycle, ("A", "B", "C", "A"))

    def test_cycle_path_excludes_entry_prefix(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([{"A": "${B}", "B": "${C}", "C": "${B}"}])
        self.assertEqual(ctx.exception.cycle, ("B", "C", "B"))

    def test_cycle_through_used_default(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([{"A": "${X:-${B}}", "B": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_override_can_break_cycle(self) -> None:
        result = resolve_env([{"A": "${B}", "B": "${A}"}, {"B": "fixed"}])
        self.assertEqual(result.values, {"A": "fixed", "B": "fixed"})

    def test_shared_dependency_is_not_a_cycle(self) -> None:
        result = resolve_env([{"A": "${C}${B}", "B": "${C}", "C": "c"}])
        self.assertEqual(result.values["A"], "cc")


class TestMalformedTemplates(unittest.TestCase):
    def assert_malformed(self, template: str, position: int, reason: str) -> None:
        with self.assertRaises(EnvTemplateError) as ctx:
            resolve_env([{"VAR": template}])
        self.assertEqual(ctx.exception.variable, "VAR")
        self.assertEqual(ctx.exception.position, position)
        self.assertIn(reason, ctx.exception.reason)
        self.assertIsInstance(ctx.exception, EnvResolveError)

    def test_unterminated_reference(self) -> None:
        self.assert_malformed("x${A", 1, "unterminated")
        self.assert_malformed("${A:-default", 0, "unterminated")
        self.assert_malformed("${A:-${B}", 0, "unterminated")

    def test_missing_or_invalid_name(self) -> None:
        self.assert_malformed("${}", 0, "expected a variable name")
        self.assert_malformed("${", 0, "expected a variable name")
        self.assert_malformed("ab${1X}", 2, "expected a variable name")

    def test_unsupported_operator(self) -> None:
        self.assert_malformed("${A-b}", 3, "unexpected '-'")
        self.assert_malformed("${A:=b}", 3, "unexpected ':'")
        self.assert_malformed("${A B}", 3, "unexpected ' '")

    def test_malformed_unused_template_still_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env([{"A": "ok", "B": "${"}])


class TestRecords(unittest.TestCase):
    def test_records_are_frozen(self) -> None:
        record = MissingReference("A", "B")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            record.variable = "C"  # type: ignore[misc]
        result = resolve_env([])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.missing = ()  # type: ignore[misc]

    def test_missing_references_order(self) -> None:
        self.assertLess(MissingReference("A", "Z"), MissingReference("B", "A"))
        self.assertLess(MissingReference("A", "A"), MissingReference("A", "B"))


if __name__ == "__main__":
    unittest.main()
