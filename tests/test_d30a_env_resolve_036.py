import unittest

from repo_ready.d30a_env_resolve_036 import (
    DEFAULT_MAX_DEPTH,
    EnvCycleError,
    EnvMissingError,
    EnvResolveError,
    Literal,
    Reference,
    find_missing,
    parse_template,
    referenced_names,
    resolve_all,
    resolve_value,
)


class TestParseTemplate(unittest.TestCase):
    def test_plain_text_is_single_literal(self) -> None:
        self.assertEqual(parse_template("hello"), (Literal("hello"),))

    def test_empty_template_has_no_nodes(self) -> None:
        self.assertEqual(parse_template(""), ())

    def test_reference_without_default(self) -> None:
        self.assertEqual(parse_template("${HOST}"), (Reference("HOST"),))

    def test_reference_with_default(self) -> None:
        self.assertEqual(
            parse_template("${PORT:-8080}"),
            (Reference("PORT", (Literal("8080"),)),),
        )

    def test_empty_default_is_present_but_empty(self) -> None:
        self.assertEqual(parse_template("${A:-}"), (Reference("A", ()),))

    def test_nested_default_is_parsed(self) -> None:
        nodes = parse_template("${A:-${B:-x}}")
        self.assertEqual(nodes, (Reference("A", (Reference("B", (Literal("x"),)),)),))

    def test_bare_dollar_and_lone_brace_are_literal(self) -> None:
        self.assertEqual(parse_template("$HOME}$"), (Literal("$HOME}$"),))

    def test_closing_brace_in_default_terminates_it(self) -> None:
        self.assertEqual(
            parse_template("${A:-x}y}"),
            (Reference("A", (Literal("x"),)), Literal("y}")),
        )

    def test_non_string_template_is_type_error(self) -> None:
        for value in (None, b"${A}", 1, ["${A}"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_template(value)  # type: ignore[arg-type]

    def test_overlong_template_is_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            parse_template("a" * ((1 << 20) + 1))


class TestMalformedTemplates(unittest.TestCase):
    def test_unterminated_reference(self) -> None:
        for template in ("${", "${A", "${A:-x", "${A:-${B}", "${A-x}", "${ A}", "${1A}", "${}"):
            with self.subTest(template=template):
                with self.assertRaises(EnvResolveError):
                    parse_template(template)

    def test_error_reports_position(self) -> None:
        with self.assertRaisesRegex(EnvResolveError, "at position 4"):
            parse_template("abc ${")

    def test_malformed_template_raises_before_lookup(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_value("${A", [{"A": "1"}])


class TestResolveValue(unittest.TestCase):
    def test_empty_template_resolves_to_empty_string(self) -> None:
        self.assertEqual(resolve_value("", []), "")

    def test_plain_text_passes_through(self) -> None:
        self.assertEqual(resolve_value("no vars here"), "no vars here")

    def test_defined_variable_is_substituted(self) -> None:
        self.assertEqual(resolve_value("http://${HOST}:${PORT}", [{"HOST": "h", "PORT": "1"}]), "http://h:1")

    def test_default_used_when_unset(self) -> None:
        self.assertEqual(resolve_value("${PORT:-8080}", [{}]), "8080")

    def test_default_used_when_empty(self) -> None:
        self.assertEqual(resolve_value("${PORT:-8080}", [{"PORT": ""}]), "8080")

    def test_defined_value_overrides_default(self) -> None:
        self.assertEqual(resolve_value("${PORT:-8080}", [{"PORT": "9"}]), "9")

    def test_empty_default_yields_empty(self) -> None:
        self.assertEqual(resolve_value("[${A:-}]", []), "[]")

    def test_plain_reference_to_empty_value_is_empty(self) -> None:
        self.assertEqual(resolve_value("[${A}]", [{"A": ""}]), "[]")

    def test_nested_default_resolves(self) -> None:
        self.assertEqual(resolve_value("${A:-${B:-deep}}", [{}]), "deep")
        self.assertEqual(resolve_value("${A:-${B:-deep}}", [{"B": "b"}]), "b")

    def test_value_containing_reference_is_expanded(self) -> None:
        self.assertEqual(resolve_value("${URL}", [{"BASE": "x", "URL": "${BASE}/api"}]), "x/api")

    def test_default_containing_reference_to_defined_variable(self) -> None:
        self.assertEqual(resolve_value("${A:-${B}}", [{"B": "bee"}]), "bee")

    def test_later_layer_overrides_earlier(self) -> None:
        layers = [{"A": "base", "B": "base-b"}, {"A": "override"}]
        self.assertEqual(resolve_value("${A}-${B}", layers), "override-base-b")

    def test_empty_layer_sequence_uses_defaults(self) -> None:
        self.assertEqual(resolve_value("${A:-fallback}", []), "fallback")

    def test_default_argument_is_no_layers(self) -> None:
        self.assertEqual(resolve_value("${A:-x}"), "x")

    def test_reference_repeated_resolves_each_time(self) -> None:
        self.assertEqual(resolve_value("${A}${A}", [{"A": "z"}]), "zz")

    def test_resolution_is_deterministic(self) -> None:
        layers = [{"A": "${B}", "B": "v"}]
        self.assertEqual(resolve_value("${A}", layers), resolve_value("${A}", layers))

    def test_missing_without_default_raises(self) -> None:
        with self.assertRaises(EnvMissingError) as ctx:
            resolve_value("x ${HOST}", [{}])
        self.assertEqual(ctx.exception.name, "HOST")
        self.assertEqual(ctx.exception.chain, ())
        self.assertIsInstance(ctx.exception, EnvResolveError)

    def test_missing_reports_referencing_chain(self) -> None:
        with self.assertRaises(EnvMissingError) as ctx:
            resolve_value("${A}", [{"A": "${B}-${C}", "B": "b"}])
        self.assertEqual(ctx.exception.name, "C")
        self.assertEqual(ctx.exception.chain, ("A",))
        self.assertIn("'C'", str(ctx.exception))
        self.assertIn("A", str(ctx.exception))

    def test_missing_inside_default_raises(self) -> None:
        with self.assertRaises(EnvMissingError) as ctx:
            resolve_value("${A:-${B}}", [{}])
        self.assertEqual(ctx.exception.name, "B")
        self.assertEqual(ctx.exception.chain, ("A",))

    def test_error_message_does_not_contain_values(self) -> None:
        secret_value = "hunter" + "2-value"
        with self.assertRaises(EnvMissingError) as ctx:
            resolve_value("${A}", [{"A": "${B}" + secret_value}])
        self.assertNotIn(secret_value, str(ctx.exception))

    def test_malformed_value_in_layer_raises_resolve_error(self) -> None:
        with self.assertRaisesRegex(EnvResolveError, "value of 'A' is malformed"):
            resolve_value("${A}", [{"A": "${oops"}])

    def test_unused_malformed_value_is_not_parsed_by_resolve_value(self) -> None:
        self.assertEqual(resolve_value("ok", [{"A": "${oops"}]), "ok")


class TestCycles(unittest.TestCase):
    def test_self_reference_is_cycle(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_value("${A}", [{"A": "${A}"}])
        self.assertEqual(ctx.exception.chain, ("A", "A"))

    def test_two_step_cycle_reports_chain(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_value("${A}", [{"A": "${B}", "B": "${A}"}])
        self.assertEqual(ctx.exception.chain, ("A", "B", "A"))
        self.assertIn("A -> B -> A", str(ctx.exception))

    def test_cycle_not_on_entry_path_reports_only_cycle(self) -> None:
        layers = [{"X": "${B}", "B": "${C}", "C": "${B}"}]
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_value("${X}", layers)
        self.assertEqual(ctx.exception.chain, ("B", "C", "B"))

    def test_cycle_through_default(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_value("${A:-${A}}", [{}])

    def test_cycle_through_empty_value_default(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_value("${A:-${B}}", [{"A": "", "B": "${A:-x}"}])

    def test_find_missing_still_detects_cycles(self) -> None:
        with self.assertRaises(EnvCycleError):
            find_missing("${A}", [{"A": "${A}"}])

    def test_resolve_all_detects_cycles(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_all([{"A": "${B}", "B": "${A}"}])

    def test_cycle_is_error_subclass(self) -> None:
        self.assertTrue(issubclass(EnvCycleError, EnvResolveError))


class TestDepthLimit(unittest.TestCase):
    def test_default_max_depth_is_positive(self) -> None:
        self.assertGreaterEqual(DEFAULT_MAX_DEPTH, 1)

    def test_chain_within_limit_resolves(self) -> None:
        layers = [{"A": "${B}", "B": "${C}", "C": "end"}]
        self.assertEqual(resolve_value("${A}", layers, max_depth=3), "end")

    def test_chain_one_past_limit_raises(self) -> None:
        layers = [{"A": "${B}", "B": "${C}", "C": "end"}]
        with self.assertRaisesRegex(EnvResolveError, "deeper than 2 levels"):
            resolve_value("${A}", layers, max_depth=2)

    def test_long_chain_hits_limit_instead_of_recursion_error(self) -> None:
        layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(500)}]
        with self.assertRaises(EnvResolveError):
            resolve_value("${V0}", layers)

    def test_max_depth_must_be_positive_int(self) -> None:
        for bad in (0, -1):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    resolve_value("x", [], max_depth=bad)
        for bad in (True, 1.5, "3", None):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    resolve_value("x", [], max_depth=bad)  # type: ignore[arg-type]


class TestFindMissing(unittest.TestCase):
    def test_no_references_no_missing(self) -> None:
        self.assertEqual(find_missing("plain", []), ())

    def test_reports_sorted_unique_names(self) -> None:
        self.assertEqual(find_missing("${Z} ${A} ${Z}", []), ("A", "Z"))

    def test_defaulted_names_are_not_missing(self) -> None:
        self.assertEqual(find_missing("${A:-1}${B}", []), ("B",))

    def test_defined_names_are_not_missing(self) -> None:
        self.assertEqual(find_missing("${A}", [{"A": "x"}]), ())

    def test_missing_through_value_chain(self) -> None:
        self.assertEqual(find_missing("${A}", [{"A": "${B}${C:-ok}"}]), ("B",))

    def test_does_not_raise_for_missing(self) -> None:
        self.assertEqual(find_missing("${X}", []), ("X",))

    def test_malformed_template_raises(self) -> None:
        with self.assertRaises(EnvResolveError):
            find_missing("${X", [])


class TestReferencedNames(unittest.TestCase):
    def test_names_sorted_and_unique(self) -> None:
        self.assertEqual(referenced_names("${B} ${A:-${C}} ${B}"), ("A", "B", "C"))

    def test_empty_when_no_references(self) -> None:
        self.assertEqual(referenced_names("text $ }"), ())

    def test_independent_of_layers(self) -> None:
        # Only the template matters; values are never consulted.
        self.assertEqual(referenced_names("${A}"), ("A",))


class TestResolveAll(unittest.TestCase):
    def test_empty_layers_give_empty_dict(self) -> None:
        self.assertEqual(resolve_all([]), {})

    def test_empty_mapping_layers_give_empty_dict(self) -> None:
        self.assertEqual(resolve_all([{}, {}]), {})

    def test_keys_are_sorted(self) -> None:
        result = resolve_all([{"ZED": "1", "ALPHA": "2", "MID": "3"}])
        self.assertEqual(list(result), ["ALPHA", "MID", "ZED"])

    def test_later_layer_wins_and_expands(self) -> None:
        result = resolve_all([{"A": "1", "B": "${A}"}, {"A": "2"}])
        self.assertEqual(result, {"A": "2", "B": "2"})

    def test_empty_value_stays_empty(self) -> None:
        self.assertEqual(resolve_all([{"A": ""}]), {"A": ""})

    def test_value_with_default_expands_default(self) -> None:
        self.assertEqual(resolve_all([{"A": "${B:-dflt}"}]), {"A": "dflt"})

    def test_missing_reference_raises(self) -> None:
        with self.assertRaises(EnvMissingError):
            resolve_all([{"A": "${NOPE}"}])

    def test_deterministic_across_calls(self) -> None:
        layers = [{"B": "${A}", "A": "x", "C": "${B}${A}"}]
        self.assertEqual(resolve_all(layers), resolve_all(layers))
        self.assertEqual(resolve_all(layers), {"A": "x", "B": "x", "C": "xx"})


class TestLayerValidation(unittest.TestCase):
    def test_layers_must_be_sequence(self) -> None:
        for bad in (None, {"A": "1"}, "A", b"A", 3):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    resolve_value("x", bad)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    resolve_all(bad)  # type: ignore[arg-type]

    def test_each_layer_must_be_mapping(self) -> None:
        for bad in (None, ["A"], [("A", "1")], "A=1"):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    resolve_value("x", [{}, bad])  # type: ignore[list-item]

    def test_list_as_key_is_rejected_without_hashing_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_all([{"A": "1"}, {("A",): "1"}])  # type: ignore[dict-item]

    def test_invalid_variable_names_are_rejected(self) -> None:
        for bad in ("", "1A", "a-b", "A B", "A.B", 5, None, b"A"):
            with self.subTest(bad=bad):
                with self.assertRaises(EnvResolveError):
                    resolve_all([{bad: "x"}])  # type: ignore[dict-item]

    def test_non_string_values_are_type_errors(self) -> None:
        for bad in (None, 1, 1.0, True, ["x"], b"x"):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    resolve_all([{"A": bad}])  # type: ignore[dict-item]

    def test_invalid_layer_is_rejected_even_if_unused(self) -> None:
        with self.assertRaises(TypeError):
            resolve_value("plain", [{"A": 1}])  # type: ignore[dict-item]

    def test_tuple_of_layers_is_accepted(self) -> None:
        self.assertEqual(resolve_value("${A}", ({"A": "t"},)), "t")


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_empty_name_in_reference_is_malformed(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_value("${}", [])

    def test_single_character_name_is_valid(self) -> None:
        self.assertEqual(resolve_value("${_}", [{"_": "u"}]), "u")

    def test_name_with_digits_and_underscores(self) -> None:
        self.assertEqual(resolve_value("${A_1_b}", [{"A_1_b": "ok"}]), "ok")

    def test_names_are_case_sensitive(self) -> None:
        with self.assertRaises(EnvMissingError):
            resolve_value("${path}", [{"PATH": "x"}])

    def test_empty_layer_mapping_is_valid(self) -> None:
        self.assertEqual(resolve_value("${A:-d}", [{}, {}]), "d")

    def test_default_with_colon_and_dash_text(self) -> None:
        self.assertEqual(resolve_value("${URL:-http://x:-y}", []), "http://x:-y")

    def test_unicode_literal_text_is_preserved(self) -> None:
        self.assertEqual(resolve_value("café ${A:-ñ}", []), "café ñ")


if __name__ == "__main__":
    unittest.main()
