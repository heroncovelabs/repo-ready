import dataclasses
import unittest

from repo_ready.d30a_env_resolve_086 import (
    MAX_REFERENCE_DEPTH,
    CyclicReferenceError,
    EnvResolution,
    EnvTemplateError,
    MissingVariableError,
    ReferenceDepthError,
    ReferenceNode,
    ResolutionDiagnostic,
    TextNode,
    parse_template,
    resolve_env,
    resolve_value,
)


class ParseTemplateTests(unittest.TestCase):
    def test_plain_text_is_one_node(self) -> None:
        self.assertEqual(parse_template("hello"), (TextNode("hello"),))

    def test_empty_text_has_no_nodes(self) -> None:
        self.assertEqual(parse_template(""), ())

    def test_bare_reference(self) -> None:
        self.assertEqual(parse_template("${HOST}"), (ReferenceNode("HOST", None),))

    def test_reference_with_empty_default(self) -> None:
        self.assertEqual(parse_template("${HOST:-}"), (ReferenceNode("HOST", ()),))

    def test_reference_with_default_text(self) -> None:
        self.assertEqual(
            parse_template("${PORT:-8080}"),
            (ReferenceNode("PORT", (TextNode("8080"),)),),
        )

    def test_nested_default(self) -> None:
        self.assertEqual(
            parse_template("${A:-${B:-x}}"),
            (
                ReferenceNode(
                    "A", (ReferenceNode("B", (TextNode("x"),)),)
                ),
            ),
        )

    def test_dollar_without_brace_is_literal(self) -> None:
        self.assertEqual(parse_template("$HOME $"), (TextNode("$HOME $"),))

    def test_stray_close_brace_at_top_level_is_literal(self) -> None:
        self.assertEqual(parse_template("a}b"), (TextNode("a}b"),))

    def test_brace_inside_default_closes_default(self) -> None:
        self.assertEqual(
            parse_template("${A:-x}y"),
            (ReferenceNode("A", (TextNode("x"),)), TextNode("y")),
        )

    def test_single_brace_inside_default_is_literal(self) -> None:
        self.assertEqual(
            parse_template("${A:-{x}"),
            (ReferenceNode("A", (TextNode("{x"),)),),
        )

    def test_non_string_template_is_type_error(self) -> None:
        for bad in (None, b"${A}", ["${A}"], 1):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_template(bad)  # type: ignore[arg-type]

    def test_invalid_name_is_rejected(self) -> None:
        for bad in ("${}", "${1A}", "${A-B}", "${A B}", "${-x}"):
            with self.subTest(bad=bad), self.assertRaises(EnvTemplateError):
                parse_template(bad)

    def test_unterminated_reference_is_rejected(self) -> None:
        for bad in ("${A", "${A:-x", "${A:-${B}"):
            with self.subTest(bad=bad), self.assertRaises(EnvTemplateError):
                parse_template(bad)

    def test_missing_colon_dash_is_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${A-b}")

    def test_default_nesting_limit(self) -> None:
        ok = "${A:-" * MAX_REFERENCE_DEPTH + "x" + "}" * MAX_REFERENCE_DEPTH
        parse_template(ok)
        too_deep = "${A:-" * (MAX_REFERENCE_DEPTH + 1) + "x" + "}" * (MAX_REFERENCE_DEPTH + 1)
        with self.assertRaises(EnvTemplateError):
            parse_template(too_deep)


class ResolveValueTests(unittest.TestCase):
    def test_no_references(self) -> None:
        self.assertEqual(resolve_value("plain"), "plain")

    def test_empty_template(self) -> None:
        self.assertEqual(resolve_value(""), "")

    def test_reference_from_layer(self) -> None:
        self.assertEqual(resolve_value("${A}", [{"A": "1"}]), "1")

    def test_default_used_when_unset(self) -> None:
        self.assertEqual(resolve_value("${A:-d}"), "d")

    def test_default_used_when_empty(self) -> None:
        self.assertEqual(resolve_value("${A:-d}", [{"A": ""}]), "d")

    def test_empty_value_without_default_is_empty(self) -> None:
        self.assertEqual(resolve_value("[${A}]", [{"A": ""}]), "[]")

    def test_set_value_wins_over_default(self) -> None:
        self.assertEqual(resolve_value("${A:-d}", [{"A": "v"}]), "v")

    def test_later_layer_overrides_earlier(self) -> None:
        layers = [{"A": "base"}, {"A": "override"}]
        self.assertEqual(resolve_value("${A}", layers), "override")

    def test_later_empty_layer_value_does_not_hide_earlier_value_with_default(self) -> None:
        # Empty later value counts as unset with a default, so the default wins.
        layers = [{"A": "base"}, {"A": ""}]
        self.assertEqual(resolve_value("${A:-d}", layers), "d")

    def test_layer_value_is_itself_a_template(self) -> None:
        layers = [{"HOST": "example.test", "URL": "https://${HOST}/x"}]
        self.assertEqual(resolve_value("${URL}", layers), "https://example.test/x")

    def test_nested_default_resolves_inner_layer(self) -> None:
        self.assertEqual(resolve_value("${A:-${B:-z}}", [{"B": "b"}]), "b")

    def test_nested_default_falls_back_to_inner_default(self) -> None:
        self.assertEqual(resolve_value("${A:-${B:-z}}"), "z")

    def test_default_can_reference_layers(self) -> None:
        self.assertEqual(resolve_value("${A:-${B}}", [{"B": "bee"}]), "bee")

    def test_layer_default_is_used_when_referenced_value_missing(self) -> None:
        layers = [{"URL": "http://${HOST:-localhost}"}]
        self.assertEqual(resolve_value("${URL}", layers), "http://localhost")

    def test_missing_variable_raises_with_chain(self) -> None:
        layers = [{"URL": "http://${HOST}"}]
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_value("${URL}", layers)
        self.assertEqual(ctx.exception.variable, "HOST")
        self.assertEqual(ctx.exception.chain, ("URL", "HOST"))

    def test_self_reference_is_cycle(self) -> None:
        with self.assertRaises(CyclicReferenceError) as ctx:
            resolve_value("${A}", [{"A": "${A}"}])
        self.assertEqual(ctx.exception.chain, ("A", "A"))

    def test_indirect_cycle_is_detected(self) -> None:
        layers = [{"A": "${B}", "B": "x${C}", "C": "${A}"}]
        with self.assertRaises(CyclicReferenceError) as ctx:
            resolve_value("${A}", layers)
        self.assertEqual(ctx.exception.variable, "A")
        self.assertEqual(ctx.exception.chain, ("A", "B", "C", "A"))

    def test_cycle_through_default(self) -> None:
        with self.assertRaises(CyclicReferenceError):
            resolve_value("${A:-${A}}")

    def test_diamond_is_not_a_cycle(self) -> None:
        layers = [{"A": "${B}${C}", "B": "${D}", "C": "${D}", "D": "d"}]
        self.assertEqual(resolve_value("${A}", layers), "dd")

    def test_same_name_in_sibling_references_is_not_a_cycle(self) -> None:
        self.assertEqual(resolve_value("${X:-a}${X:-b}"), "ab")

    def test_depth_limit_raises(self) -> None:
        layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(MAX_REFERENCE_DEPTH + 5)}]
        with self.assertRaises(ReferenceDepthError):
            resolve_value("${V0}", layers)

    def test_chain_just_within_depth_limit_resolves(self) -> None:
        # Chain V0..V{n-1} resolves to "end" with n = MAX_REFERENCE_DEPTH - 1 links.
        n = MAX_REFERENCE_DEPTH - 1
        layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(n)}, {f"V{n}": "end"}]
        self.assertEqual(resolve_value("${V0}", layers), "end")

    def test_invalid_template_type(self) -> None:
        with self.assertRaises(TypeError):
            resolve_value(None, [])  # type: ignore[arg-type]

    def test_invalid_template_syntax(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_value("${A")

    def test_layers_must_be_list_or_tuple(self) -> None:
        for bad in ({"A": "1"}, "A=1", None, 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_value("x", bad)  # type: ignore[arg-type]

    def test_layer_must_be_mapping(self) -> None:
        for bad in (["A"], ("A", "1"), "A=1", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_value("x", [bad])  # type: ignore[list-item]

    def test_layer_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_value("x", [{1: "a"}])  # type: ignore[dict-item]

    def test_layer_key_must_be_valid_name(self) -> None:
        for bad in ("", "1A", "A B"):
            with self.subTest(bad=bad), self.assertRaises(EnvTemplateError):
                resolve_value("x", [{bad: "a"}])

    def test_layer_value_must_be_str(self) -> None:
        for bad in (None, 1, ["a"], b"a"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_value("x", [{"A": bad}])  # type: ignore[dict-item]

    def test_malformed_unused_layer_value_is_rejected(self) -> None:
        # Validation covers every record, even one the template never reads.
        with self.assertRaises(EnvTemplateError):
            resolve_value("ok", [{"UNUSED": "${oops"}])

    def test_unused_layer_value_with_invalid_chars_is_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_value("ok", [{"UNUSED": "${A-b}"}])


class ResolveEnvTests(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        result = resolve_env({})
        self.assertEqual(result, EnvResolution((), ()))
        self.assertTrue(result.ok)

    def test_empty_layers_allowed(self) -> None:
        result = resolve_env({"A": "x"}, [])
        self.assertEqual(result.values, (("A", "x"),))

    def test_values_sorted_by_name(self) -> None:
        result = resolve_env({"ZED": "z", "ALPHA": "a", "MID": "m"})
        self.assertEqual(
            [name for name, _ in result.values], ["ALPHA", "MID", "ZED"]
        )

    def test_resolves_against_layers(self) -> None:
        layers = [{"HOST": "base.test"}, {"HOST": "prod.test"}]
        result = resolve_env({"URL": "https://${HOST}", "PORT": "${PORT:-8080}"}, layers)
        self.assertEqual(
            result.as_dict(), {"URL": "https://prod.test", "PORT": "8080"}
        )
        self.assertTrue(result.ok)

    def test_missing_key_is_reported_and_omitted(self) -> None:
        result = resolve_env({"OK": "1", "BAD": "${NOPE}"})
        self.assertEqual(result.values, (("OK", "1"),))
        self.assertEqual(
            result.diagnostics,
            (ResolutionDiagnostic("BAD", "missing", "NOPE", ("NOPE",)),),
        )
        self.assertFalse(result.ok)

    def test_missing_inside_layer_chain_reports_top_key(self) -> None:
        result = resolve_env({"TOP": "${MID}"}, [{"MID": "${LOW}"}])
        self.assertEqual(
            result.diagnostics,
            (ResolutionDiagnostic("TOP", "missing", "LOW", ("MID", "LOW")),),
        )

    def test_cycle_is_reported(self) -> None:
        result = resolve_env({"A": "${B}"}, [{"A": "${B}", "B": "${A}"}])
        self.assertEqual(result.values, ())
        self.assertEqual(
            result.diagnostics,
            (ResolutionDiagnostic("A", "cycle", "B", ("B", "A", "B")),),
        )

    def test_key_not_in_layers_is_not_a_cycle(self) -> None:
        result = resolve_env({"A": "${B}"}, [{"B": "${A}"}])
        self.assertEqual(
            result.diagnostics,
            (ResolutionDiagnostic("A", "missing", "A", ("B", "A")),),
        )

    def test_depth_is_reported(self) -> None:
        layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(MAX_REFERENCE_DEPTH + 5)}]
        result = resolve_env({"TOP": "${V0}"}, layers)
        self.assertEqual(len(result.diagnostics), 1)
        self.assertEqual(result.diagnostics[0].kind, "too_deep")

    def test_diagnostics_sorted_deterministically(self) -> None:
        result = resolve_env({"Z": "${Q}", "A": "${Y}", "M": "${M}"}, [{"M": "${M}"}])
        self.assertEqual(
            [(d.key, d.kind) for d in result.diagnostics],
            [("A", "missing"), ("M", "cycle"), ("Z", "missing")],
        )

    def test_output_is_deterministic_across_runs(self) -> None:
        templates = {"B": "${X}", "A": "${Y:-1}", "C": "${Z}"}
        layers = [{"X": "x"}]
        first = resolve_env(templates, layers)
        second = resolve_env(dict(reversed(list(templates.items()))), list(layers))
        self.assertEqual(first, second)

    def test_empty_default_is_a_value(self) -> None:
        result = resolve_env({"E": "${E:-}"})
        self.assertEqual(result.values, (("E", ""),))

    def test_empty_template_value_is_a_value(self) -> None:
        result = resolve_env({"E": ""})
        self.assertEqual(result.values, (("E", ""),))

    def test_result_is_frozen(self) -> None:
        result = resolve_env({})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.values = ()  # type: ignore[misc]

    def test_diagnostic_message(self) -> None:
        result = resolve_env({"BAD": "${NOPE}"})
        message = result.diagnostics[0].message
        self.assertIn("BAD", message)
        self.assertIn("'NOPE'", message)

    def test_templates_must_be_mapping(self) -> None:
        for bad in ([("A", "x")], "A=x", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env(bad)  # type: ignore[arg-type]

    def test_template_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({1: "x"})  # type: ignore[dict-item]

    def test_template_key_must_be_valid_name(self) -> None:
        for bad in ("", "A=B", "1A", "A.B"):
            with self.subTest(bad=bad), self.assertRaises(EnvTemplateError):
                resolve_env({bad: "x"})

    def test_template_value_must_be_str(self) -> None:
        for bad in (None, 1, ["x"], b"x"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env({"A": bad})  # type: ignore[dict-item]

    def test_malformed_template_raises_before_resolution(self) -> None:
        # Even a valid key must not hide a malformed sibling record.
        with self.assertRaises(EnvTemplateError):
            resolve_env({"OK": "1", "BAD": "${oops"})

    def test_malformed_layer_raises(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"A": "1"}, [{"B": "${x"}])

    def test_layers_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "1"}, {"B": "2"})  # type: ignore[arg-type]

    def test_layers_none_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "1"}, None)  # type: ignore[arg-type]

    def test_layer_value_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "1"}, [{"B": 2}])  # type: ignore[dict-item]


class DiagnosticTests(unittest.TestCase):
    def test_unknown_kind_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            ResolutionDiagnostic("A", "bogus", "A", ("A",))

    def test_each_kind_accepted(self) -> None:
        for kind in ("missing", "cycle", "too_deep"):
            with self.subTest(kind=kind):
                ResolutionDiagnostic("A", kind, "A", ("A",))

    def test_messages_per_kind(self) -> None:
        self.assertIn("not set", ResolutionDiagnostic("A", "missing", "B", ("B",)).message)
        self.assertIn("itself", ResolutionDiagnostic("A", "cycle", "B", ("B", "B")).message)
        self.assertIn(
            str(MAX_REFERENCE_DEPTH),
            ResolutionDiagnostic("A", "too_deep", "B", ("B",)).message,
        )


if __name__ == "__main__":
    unittest.main()
