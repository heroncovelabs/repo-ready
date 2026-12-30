import dataclasses
import unittest
from collections import OrderedDict

from repo_ready.d30a_env_resolve_146 import (
    EnvCycleError,
    EnvMissingError,
    EnvResolution,
    EnvResolveError,
    EnvTemplateError,
    MissingReference,
    Reference,
    parse_template,
    resolve_env,
)


class TestParseTemplate(unittest.TestCase):
    def test_empty_template(self) -> None:
        self.assertEqual(parse_template(""), ())

    def test_plain_text(self) -> None:
        self.assertEqual(parse_template("hello } world"), ("hello } world",))

    def test_references_and_literals(self) -> None:
        self.assertEqual(
            parse_template("http://${HOST:-localhost}:${PORT}/x"),
            ("http://", Reference("HOST", "localhost"), ":", Reference("PORT"), "/x"),
        )

    def test_empty_default_is_distinct_from_no_default(self) -> None:
        self.assertEqual(parse_template("${A:-}"), (Reference("A", ""),))
        self.assertEqual(parse_template("${A}"), (Reference("A", None),))

    def test_dollar_escape_merges_with_literals(self) -> None:
        self.assertEqual(parse_template("cost $$5 $$$$"), ("cost $5 $$",))
        self.assertEqual(parse_template("$$${A}"), ("$", Reference("A")))

    def test_malformed_references(self) -> None:
        bad = [
            "$",
            "a$",
            "$A",
            "${",
            "${}",
            "${A",
            "${1A}",
            "${A-B}",
            "${A:B}",
            "${A:-x",
            "${A:-${B}}",
            "${A:-$}",
            "${A:-{}",
            "${ A}",
            "${A }",
            "${A\n}",
            "${A}$",
        ]
        for template in bad:
            with self.subTest(template=template), self.assertRaises(EnvTemplateError):
                parse_template(template)

    def test_error_reports_offset(self) -> None:
        with self.assertRaisesRegex(EnvTemplateError, "offset 4"):
            parse_template("abc ${A")

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"${A}", ["${A}"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_template(value)  # type: ignore[arg-type]


class TestResolveHappyPath(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(resolve_env([]), EnvResolution({}, {}, ()))
        self.assertEqual(resolve_env(()).values, {})
        self.assertEqual(resolve_env([{}, {}]).values, {})

    def test_literal_and_empty_values(self) -> None:
        result = resolve_env([{"A": "1", "EMPTY": ""}])
        self.assertEqual(dict(result.values), {"A": "1", "EMPTY": ""})

    def test_later_layer_overrides(self) -> None:
        result = resolve_env([{"A": "base", "B": "keep"}, {"A": "override"}])
        self.assertEqual(dict(result.values), {"A": "override", "B": "keep"})
        self.assertEqual(dict(result.sources), {"A": 1, "B": 0})

    def test_reference_across_layers(self) -> None:
        result = resolve_env([{"HOST": "db", "URL": "pg://${HOST}:${PORT}"}, {"PORT": "5432"}])
        self.assertEqual(result.values["URL"], "pg://db:5432")

    def test_override_changes_dependents(self) -> None:
        result = resolve_env([{"HOST": "db", "URL": "${HOST}"}, {"HOST": "replica"}])
        self.assertEqual(result.values["URL"], "replica")

    def test_transitive_chain(self) -> None:
        result = resolve_env([{"A": "${B}-a", "B": "${C}-b", "C": "c"}])
        self.assertEqual(dict(result.values), {"A": "c-b-a", "B": "c-b", "C": "c"})

    def test_default_used_when_undefined_or_empty(self) -> None:
        result = resolve_env([{"EMPTY": "", "X": "${EMPTY:-d1}|${NOPE:-d2}|${NOPE:-}"}])
        self.assertEqual(result.values["X"], "d1|d2|")
        self.assertEqual(result.missing, ())

    def test_default_ignored_when_value_present(self) -> None:
        result = resolve_env([{"A": "set", "X": "${A:-unused}"}])
        self.assertEqual(result.values["X"], "set")

    def test_defined_empty_reference_is_not_missing(self) -> None:
        result = resolve_env([{"EMPTY": "", "X": "[${EMPTY}]"}])
        self.assertEqual(result.values["X"], "[]")
        self.assertEqual(result.missing, ())

    def test_escaped_dollar_is_not_expanded(self) -> None:
        result = resolve_env([{"A": "x", "B": "$${A}"}])
        self.assertEqual(result.values["B"], "${A}")

    def test_resolved_values_are_not_reparsed(self) -> None:
        result = resolve_env([{"A": "$${B}", "B": "b", "C": "${A}"}])
        self.assertEqual(result.values["C"], "${B}")

    def test_diamond_dependencies(self) -> None:
        result = resolve_env([{"TOP": "${L}${R}", "L": "${BASE}", "R": "${BASE}", "BASE": "z"}])
        self.assertEqual(result.values["TOP"], "zz")

    def test_deep_chain_does_not_recurse(self) -> None:
        depth = 5000
        layer = {f"V{i}": f"${{V{i + 1}}}" for i in range(depth)}
        layer[f"V{depth}"] = "end"
        self.assertEqual(resolve_env([layer]).values["V0"], "end")

    def test_name_boundaries(self) -> None:
        result = resolve_env([{"_": "u", "a": "l", "Z9_": "${_}${a}"}])
        self.assertEqual(result.values["Z9_"], "ul")

    def test_values_may_contain_newlines_and_unicode(self) -> None:
        result = resolve_env([{"A": "line1\nline2", "B": "é ${A}"}])
        self.assertEqual(result.values["B"], "é line1\nline2")

    def test_accepts_any_mapping_and_sequence(self) -> None:
        result = resolve_env((OrderedDict([("B", "${A}"), ("A", "1")]),))
        self.assertEqual(dict(result.values), {"A": "1", "B": "1"})


class TestDeterminism(unittest.TestCase):
    def test_output_sorted_regardless_of_input_order(self) -> None:
        first = resolve_env([{"c": "3", "a": "1"}, {"b": "2"}])
        second = resolve_env([{"a": "1", "c": "3"}, {"b": "2"}])
        self.assertEqual(list(first.values), ["a", "b", "c"])
        self.assertEqual(list(first.sources), ["a", "b", "c"])
        self.assertEqual(first, second)

    def test_result_is_frozen_and_read_only(self) -> None:
        result = resolve_env([{"A": "1"}])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.missing = ()  # type: ignore[misc]
        with self.assertRaises(TypeError):
            result.values["A"] = "2"  # type: ignore[index]
        with self.assertRaises(TypeError):
            result.sources["A"] = 5  # type: ignore[index]

    def test_inputs_not_mutated(self) -> None:
        layers = [{"A": "${B:-x}"}, {"B": ""}]
        resolve_env(layers)
        self.assertEqual(layers, [{"A": "${B:-x}"}, {"B": ""}])


class TestMissing(unittest.TestCase):
    def test_strict_raises_with_all_diagnostics_sorted(self) -> None:
        layers = [{"Z": "${NOPE}", "A": "${Q}${P}${Q}"}, {"M": "${GONE}"}]
        with self.assertRaises(EnvMissingError) as ctx:
            resolve_env(layers)
        self.assertEqual(
            ctx.exception.missing,
            (
                MissingReference("A", "P", 0),
                MissingReference("A", "Q", 0),
                MissingReference("M", "GONE", 1),
                MissingReference("Z", "NOPE", 0),
            ),
        )
        self.assertIn("A -> P (layer 0)", str(ctx.exception))
        self.assertIsInstance(ctx.exception, EnvResolveError)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_non_strict_reports_and_substitutes_empty(self) -> None:
        result = resolve_env([{"A": "<${NOPE}>", "B": "${A}"}], strict=False)
        self.assertEqual(dict(result.values), {"A": "<>", "B": "<>"})
        self.assertEqual(result.missing, (MissingReference("A", "NOPE", 0),))

    def test_missing_layer_follows_override(self) -> None:
        result = resolve_env([{"A": "ok"}, {"A": "${NOPE}"}], strict=False)
        self.assertEqual(result.missing, (MissingReference("A", "NOPE", 1),))

    def test_override_can_clear_missing_reference(self) -> None:
        self.assertEqual(resolve_env([{"A": "${NOPE}"}, {"A": "ok"}]).missing, ())

    def test_message_does_not_leak_values(self) -> None:
        with self.assertRaises(EnvMissingError) as ctx:
            resolve_env([{"TOKEN": "hunter2", "X": "${TOKEN}${NOPE}"}])
        self.assertNotIn("hunter2", str(ctx.exception))


class TestCycles(unittest.TestCase):
    def test_self_reference(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([{"A": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "A"))
        self.assertEqual(str(ctx.exception), "reference cycle: A -> A")

    def test_self_reference_with_default_is_still_a_cycle(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env([{"PATH": "/bin"}, {"PATH": "${PATH:-/usr}:/x"}])

    def test_multi_step_cycle_reported_from_first_member(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([{"ROOT": "${B}", "B": "${C}", "C": "${D}", "D": "${B}"}])
        self.assertEqual(ctx.exception.cycle, ("B", "C", "D", "B"))
        self.assertIsInstance(ctx.exception, EnvResolveError)

    def test_cycle_detected_even_when_non_strict(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env([{"A": "${B}", "B": "${A}"}], strict=False)

    def test_cycle_takes_precedence_over_missing(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env([{"A": "${NOPE}", "B": "${C}", "C": "${B}"}])


class TestInvalidInput(unittest.TestCase):
    def test_layers_type(self) -> None:
        for layers in (None, "A=1", b"A=1", {"A": "1"}, 5, {"A"}):
            with self.subTest(layers=layers), self.assertRaises(TypeError):
                resolve_env(layers)  # type: ignore[arg-type]

    def test_layer_must_be_mapping(self) -> None:
        with self.assertRaisesRegex(TypeError, "layer 1 must be a mapping"):
            resolve_env([{}, [("A", "1")]])  # type: ignore[list-item]

    def test_name_must_be_string(self) -> None:
        for name in (1, None, b"A"):
            with self.subTest(name=name), self.assertRaises(TypeError):
                resolve_env([{name: "1"}])  # type: ignore[dict-item]

    def test_invalid_names(self) -> None:
        for name in ("", "1A", "A-B", "A B", " A", "A\n", "A.B", "$A", "é"):
            with self.subTest(name=name), self.assertRaises(EnvTemplateError):
                resolve_env([{name: "1"}])

    def test_template_must_be_string(self) -> None:
        for value in (None, 1, b"x", ["x"], True):
            with self.subTest(value=value), self.assertRaises(TypeError):
                resolve_env([{"A": value}])  # type: ignore[dict-item]

    def test_malformed_template_names_layer_and_variable(self) -> None:
        with self.assertRaises(EnvTemplateError) as ctx:
            resolve_env([{"OK": "1"}, {"SECRET": "hunter2 ${BAD"}])
        message = str(ctx.exception)
        self.assertEqual(message, "layer 1 variable SECRET: malformed reference at offset 8")
        self.assertNotIn("hunter2", message)

    def test_malformed_template_rejected_even_if_overridden(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env([{"A": "$oops"}, {"A": "fine"}])

    def test_strict_must_be_bool(self) -> None:
        for strict in (0, 1, None, "yes"):
            with self.subTest(strict=strict), self.assertRaises(TypeError):
                resolve_env([], strict=strict)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
