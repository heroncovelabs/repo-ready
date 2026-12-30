import unittest
from types import MappingProxyType

from repo_ready.d30b_env_resolve_176 import (
    TEMPLATE_REFERRER,
    CycleError,
    EnvResolveError,
    MissingKey,
    MissingKeyError,
    TemplateSyntaxError,
    expand_template,
    merge_layers,
    resolve_layers,
)


class MergeLayersTest(unittest.TestCase):
    def test_empty_inputs(self):
        self.assertEqual(merge_layers([]), {})
        self.assertEqual(merge_layers(()), {})
        self.assertEqual(merge_layers([{}, {}]), {})

    def test_later_layers_override_and_order_is_sorted(self):
        merged = merge_layers([{"B": "1", "A": "base"}, MappingProxyType({"A": "override", "C": ""})])
        self.assertEqual(merged, {"A": "override", "B": "1", "C": ""})
        self.assertEqual(list(merged), ["A", "B", "C"])

    def test_rejects_non_sequence_layers(self):
        for layers in ("A=1", b"A=1", {"A": "1"}, None, 3):
            with self.subTest(layers=layers), self.assertRaises(EnvResolveError):
                merge_layers(layers)

    def test_rejects_non_mapping_layer(self):
        for layer in (None, [("A", "1")], "A=1"):
            with self.subTest(layer=layer), self.assertRaisesRegex(EnvResolveError, "layer 1"):
                merge_layers([{}, layer])

    def test_rejects_invalid_names(self):
        for name in ("", "1A", "A-B", "A B", "A\n", " A", "A$", "Ä", 1, None):
            with self.subTest(name=name), self.assertRaises(EnvResolveError):
                merge_layers([{name: "x"}])

    def test_accepts_boundary_names(self):
        merged = merge_layers([{"_": "1", "a": "2", "Z9_": "3", "_" * 64: "4"}])
        self.assertEqual(list(merged), ["Z9_", "_", "_" * 64, "a"])

    def test_rejects_non_string_values(self):
        for value in (None, 1, b"x", ["x"]):
            with self.subTest(value=value), self.assertRaisesRegex(EnvResolveError, "value of A"):
                merge_layers([{"A": value}])


class ResolveLayersTest(unittest.TestCase):
    def test_empty_inputs(self):
        self.assertEqual(resolve_layers([]), {})
        self.assertEqual(resolve_layers([{"A": ""}]), {"A": ""})

    def test_plain_values_and_references(self):
        layers = [{"HOST": "localhost", "PORT": "5432", "URL": "db://${HOST}:${PORT}/app"}]
        self.assertEqual(
            resolve_layers(layers),
            {"HOST": "localhost", "PORT": "5432", "URL": "db://localhost:5432/app"},
        )

    def test_override_applies_before_resolution(self):
        layers = [{"HOST": "localhost", "URL": "http://${HOST}"}, {"HOST": "example.org"}]
        self.assertEqual(resolve_layers(layers)["URL"], "http://example.org")

    def test_chained_references(self):
        layers = [{"A": "${B}-a", "B": "${C}-b", "C": "c"}]
        self.assertEqual(resolve_layers(layers), {"A": "c-b-a", "B": "c-b", "C": "c"})

    def test_default_used_when_unset_or_empty(self):
        layers = [{"EMPTY": "", "X": "${UNSET:-one}", "Y": "${EMPTY:-two}", "Z": "${X:-unused}"}]
        self.assertEqual(resolve_layers(layers), {"EMPTY": "", "X": "one", "Y": "two", "Z": "one"})

    def test_default_used_when_reference_resolves_empty(self):
        layers = [{"BLANK": "${EMPTY}", "EMPTY": "", "X": "${BLANK:-fallback}"}]
        self.assertEqual(resolve_layers(layers)["X"], "fallback")

    def test_empty_default(self):
        self.assertEqual(resolve_layers([{"X": "[${UNSET:-}]"}])["X"], "[]")

    def test_nested_defaults(self):
        layers = [{"B": "bee", "X": "${A:-${B}}", "Y": "${A:-${C:-${D:-deep}}}"}]
        values = resolve_layers(layers)
        self.assertEqual(values["X"], "bee")
        self.assertEqual(values["Y"], "deep")

    def test_default_is_lazy(self):
        layers = [{"A": "set", "X": "${A:-${MISSING}}", "Y": "${A:-${Y}}"}]
        self.assertEqual(resolve_layers(layers), {"A": "set", "X": "set", "Y": "set"})

    def test_escaped_dollar_and_literal_braces(self):
        layers = [{"A": "cost $$5 {x} }", "B": "$${A}"}]
        self.assertEqual(resolve_layers(layers), {"A": "cost $5 {x} }", "B": "${A}"})

    def test_result_is_sorted(self):
        values = resolve_layers([{"b": "1"}, {"a": "${b}", "C": "3"}])
        self.assertEqual(list(values), ["C", "a", "b"])

    def test_self_cycle(self):
        with self.assertRaises(CycleError) as caught:
            resolve_layers([{"A": "${A:-x}"}])
        self.assertEqual(caught.exception.cycle, ("A", "A"))

    def test_cycle_path_is_deterministic(self):
        layers = [{"C": "${A}", "A": "${B}", "B": "${C}", "D": "ok"}]
        with self.assertRaises(CycleError) as caught:
            resolve_layers(layers)
        self.assertEqual(caught.exception.cycle, ("A", "B", "C", "A"))
        self.assertIn("A -> B -> C -> A", str(caught.exception))

    def test_cycle_reached_from_outside(self):
        with self.assertRaises(CycleError) as caught:
            resolve_layers([{"A": "${B}", "B": "${C}", "C": "${B}"}])
        self.assertEqual(caught.exception.cycle, ("B", "C", "B"))

    def test_cycle_through_used_default(self):
        with self.assertRaises(CycleError) as caught:
            resolve_layers([{"A": "${UNSET:-${B}}", "B": "${A}"}])
        self.assertEqual(caught.exception.cycle, ("A", "B", "A"))

    def test_missing_keys_are_all_reported_sorted(self):
        layers = [{"B": "${Y}${X}", "A": "${X}", "C": "${A}", "D": "${Z:-ok}"}]
        with self.assertRaises(MissingKeyError) as caught:
            resolve_layers(layers)
        self.assertEqual(
            caught.exception.missing,
            (MissingKey("X", ("A", "B")), MissingKey("Y", ("B",))),
        )
        self.assertEqual(
            str(caught.exception),
            "missing variables: X (referenced by A, B); Y (referenced by B)",
        )

    def test_missing_key_inside_used_default(self):
        with self.assertRaises(MissingKeyError) as caught:
            resolve_layers([{"A": "${UNSET:-${GONE}}"}])
        self.assertEqual(caught.exception.missing, (MissingKey("GONE", ("A",)),))

    def test_missing_key_error_is_env_resolve_error(self):
        with self.assertRaises(EnvResolveError):
            resolve_layers([{"A": "${B}"}])

    def test_malformed_templates(self):
        cases = (
            "$",
            "a$",
            "$A",
            "${",
            "${}",
            "${A",
            "${A:-x",
            "${A:-${B}",
            "${1A}",
            "${A B}",
            "${A-x}",
            "${A:=x}",
            "${A:}",
            "${A:-$}",
            "${-x}",
        )
        for template in cases:
            with self.subTest(template=template), self.assertRaisesRegex(TemplateSyntaxError, "^T: "):
                resolve_layers([{"T": template}])

    def test_syntax_error_reported_before_missing(self):
        with self.assertRaises(TemplateSyntaxError):
            resolve_layers([{"A": "${MISSING}", "B": "${"}])

    def test_invalid_layers_rejected(self):
        with self.assertRaises(EnvResolveError):
            resolve_layers([{"A": 1}])


class ExpandTemplateTest(unittest.TestCase):
    def test_empty_template_and_layers(self):
        self.assertEqual(expand_template(""), "")
        self.assertEqual(expand_template("plain", []), "plain")

    def test_expands_against_layers(self):
        layers = [{"USER": "app", "HOME": "/home/${USER}"}, {"USER": "svc"}]
        self.assertEqual(expand_template("${HOME}/.cache:${TMP:-/tmp}", layers), "/home/svc/.cache:/tmp")

    def test_missing_reports_template_referrer(self):
        with self.assertRaises(MissingKeyError) as caught:
            expand_template("${A}${B}", [{"B": "${A}"}])
        self.assertEqual(caught.exception.missing, (MissingKey("A", (TEMPLATE_REFERRER, "B")),))

    def test_cycle_detected(self):
        with self.assertRaises(CycleError):
            expand_template("${A}", [{"A": "${B}", "B": "${A}"}])

    def test_rejects_invalid_template(self):
        for template in ("${", "$x", "${A:-"):
            with self.subTest(template=template), self.assertRaises(TemplateSyntaxError):
                expand_template(template)

    def test_rejects_non_string_template(self):
        for template in (None, 1, b"${A}"):
            with self.subTest(template=template), self.assertRaises(EnvResolveError):
                expand_template(template)


if __name__ == "__main__":
    unittest.main()
