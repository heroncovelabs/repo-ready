import unittest

from repo_ready.d30b_env_resolve_006 import (
    MAX_CHAIN_DEPTH,
    MAX_NESTING_DEPTH,
    CycleError,
    EnvResolveError,
    EnvTemplateError,
    Literal,
    MissingKeyError,
    Reference,
    parse_template,
    resolve_layers,
    resolve_template,
    validate_name,
)


class TestResolveTemplateHappy(unittest.TestCase):
    def test_plain_text_passes_through(self) -> None:
        self.assertEqual(resolve_template("hello world", []), "hello world")

    def test_empty_template_is_empty(self) -> None:
        self.assertEqual(resolve_template("", [{"A": "1"}]), "")

    def test_simple_reference(self) -> None:
        self.assertEqual(resolve_template("x=${A}", [{"A": "1"}]), "x=1")

    def test_default_used_when_undefined(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", [{}]), "fallback")

    def test_default_ignored_when_defined(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", [{"A": "set"}]), "set")

    def test_default_used_when_defined_empty(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", [{"A": ""}]), "fallback")

    def test_empty_default_allowed(self) -> None:
        self.assertEqual(resolve_template("[${A:-}]", [{}]), "[]")

    def test_defined_empty_without_default_stays_empty(self) -> None:
        self.assertEqual(resolve_template("[${A}]", [{"A": ""}]), "[]")

    def test_bare_dollar_is_literal(self) -> None:
        self.assertEqual(resolve_template("$5 and $ and $$", []), "$5 and $ and $$")

    def test_closing_brace_outside_reference_is_literal(self) -> None:
        self.assertEqual(resolve_template("a}b", []), "a}b")

    def test_nested_default_reference(self) -> None:
        self.assertEqual(resolve_template("${A:-${B:-deep}}", [{}]), "deep")
        self.assertEqual(resolve_template("${A:-${B:-deep}}", [{"B": "b"}]), "b")

    def test_reference_chain_across_layers(self) -> None:
        layers = [{"A": "${B}-a"}, {"B": "${C}-b"}, {"C": "c"}]
        self.assertEqual(resolve_template("${A}", layers), "c-b-a")

    def test_earlier_layer_takes_precedence(self) -> None:
        layers = [{"A": "first"}, {"A": "second"}]
        self.assertEqual(resolve_template("${A}", layers), "first")

    def test_layer_value_empty_shadows_later_layer(self) -> None:
        layers = [{"A": ""}, {"A": "later"}]
        self.assertEqual(resolve_template("[${A}]", layers), "[]")
        self.assertEqual(resolve_template("[${A:-d}]", layers), "[d]")

    def test_tuple_of_layers_accepted(self) -> None:
        self.assertEqual(resolve_template("${A}", ({"A": "t"},)), "t")


class TestResolveLayers(unittest.TestCase):
    def test_empty_layers_gives_empty_dict(self) -> None:
        self.assertEqual(resolve_layers([]), {})

    def test_empty_layer_gives_empty_dict(self) -> None:
        self.assertEqual(resolve_layers([{}]), {})

    def test_output_keys_sorted(self) -> None:
        result = resolve_layers([{"ZED": "1", "ALPHA": "2"}, {"MID": "3"}])
        self.assertEqual(list(result), ["ALPHA", "MID", "ZED"])
        self.assertEqual(result, {"ALPHA": "2", "MID": "3", "ZED": "1"})

    def test_layered_resolution(self) -> None:
        layers = [
            {"HOME_DIR": "${BASE:-/srv}/app", "LOG": "${HOME_DIR}/log"},
            {"BASE": "/opt", "LOG": "ignored"},
        ]
        self.assertEqual(
            resolve_layers(layers),
            {"BASE": "/opt", "HOME_DIR": "/opt/app", "LOG": "/opt/app/log"},
        )

    def test_repeated_reference_resolved_consistently(self) -> None:
        layers = [{"X": "${Y}${Y}", "Y": "ab"}]
        self.assertEqual(resolve_layers(layers), {"X": "abab", "Y": "ab"})

    def test_deterministic_across_calls(self) -> None:
        layers = [{"B": "${A}", "A": "x"}, {"C": "${D:-d}"}]
        self.assertEqual(resolve_layers(layers), resolve_layers(layers))


class TestCycles(unittest.TestCase):
    def test_self_reference(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_layers([{"A": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_self_reference_with_default_is_still_cycle(self) -> None:
        with self.assertRaises(CycleError):
            resolve_layers([{"A": "${A:-x}"}])

    def test_two_name_cycle_reports_path(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_layers([{"A": "${B}"}, {"B": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_cycle_through_default(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_template("${A}", [{"A": "${B:-${A}}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_cycle_message_mentions_names(self) -> None:
        with self.assertRaisesRegex(CycleError, "A -> B -> A"):
            resolve_layers([{"A": "${B}", "B": "${A}"}])

    def test_cycle_is_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_layers([{"A": "${A}"}])


class TestMissingKeys(unittest.TestCase):
    def test_missing_key_without_default(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_template("${NOPE}", [{"A": "1"}])
        self.assertEqual(ctx.exception.key, "NOPE")
        self.assertEqual(ctx.exception.chain, ())
        self.assertIn("'NOPE'", str(ctx.exception))

    def test_missing_key_reports_chain(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_layers([{"A": "${B}"}, {"C": "${D}"}])
        self.assertEqual(ctx.exception.key, "B")
        self.assertEqual(ctx.exception.chain, ("A",))
        self.assertIn("A", str(ctx.exception))

    def test_missing_key_chain_is_deep(self) -> None:
        layers = [{"A": "${B}", "B": "${C}", "C": "${D}"}]
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_layers(layers)
        self.assertEqual(ctx.exception.key, "D")
        self.assertEqual(ctx.exception.chain, ("A", "B", "C"))

    def test_missing_key_in_default_is_error(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_template("${A:-${B}}", [{}])
        self.assertEqual(ctx.exception.key, "B")

    def test_missing_is_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_template("${A}", [])


class TestTemplateParsing(unittest.TestCase):
    def test_parse_literal_and_reference(self) -> None:
        self.assertEqual(
            parse_template("a${B:-c}d"),
            (Literal("a"), Reference("B", (Literal("c"),)), Literal("d")),
        )

    def test_parse_reference_without_default(self) -> None:
        self.assertEqual(parse_template("${B}"), (Reference("B", None),))

    def test_parse_empty_template(self) -> None:
        self.assertEqual(parse_template(""), ())

    def test_unterminated_reference(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${A")

    def test_invalid_reference_after_name(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${A-x}")

    def test_unterminated_default(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${A:-x")

    def test_unterminated_nested_default(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${A:-${B:-x}")

    def test_empty_reference_name_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${}")

    def test_reference_name_starting_with_digit_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${1A}")

    def test_reference_name_with_space_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${A B}")

    def test_reference_name_with_trailing_newline_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${A\n}")

    def test_malformed_value_reports_owner(self) -> None:
        with self.assertRaisesRegex(EnvTemplateError, "'KEY'"):
            resolve_layers([{"KEY": "${oops"}])

    def test_nesting_depth_limit(self) -> None:
        deep = "${A:-" * (MAX_NESTING_DEPTH + 1) + "x" + "}" * (MAX_NESTING_DEPTH + 1)
        with self.assertRaises(EnvTemplateError):
            parse_template(deep)

    def test_nesting_at_limit_accepted(self) -> None:
        ok = "${A:-" * MAX_NESTING_DEPTH + "x" + "}" * MAX_NESTING_DEPTH
        parse_template(ok)

    def test_chain_depth_limit(self) -> None:
        layers = [{f"K{i}": f"${{K{i + 1}}}" for i in range(MAX_CHAIN_DEPTH + 5)}]
        layers[0][f"K{MAX_CHAIN_DEPTH + 5}"] = "end"
        with self.assertRaisesRegex(EnvResolveError, "reference chain deeper"):
            resolve_template("${K0}", layers)

    def test_chain_within_depth_limit(self) -> None:
        n = 50
        layers = [{f"K{i}": f"${{K{i + 1}}}" for i in range(n)}]
        layers[0][f"K{n}"] = "end"
        self.assertEqual(resolve_template("${K0}", layers), "end")


class TestValidation(unittest.TestCase):
    def test_template_must_be_str(self) -> None:
        for bad in (None, 1, b"${A}", ["${A}"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_template(bad)  # type: ignore[arg-type]
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_template(bad, [])  # type: ignore[arg-type]

    def test_layers_must_be_list_or_tuple(self) -> None:
        for bad in ({"A": "1"}, "A", None, 5, {"A": "1"}.items()):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_layers(bad)  # type: ignore[arg-type]
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_template("x", bad)  # type: ignore[arg-type]

    def test_layer_must_be_mapping(self) -> None:
        for bad in (["A"], "A=1", None, 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_layers([bad])  # type: ignore[list-item]

    def test_layer_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_layers([{1: "x"}])  # type: ignore[dict-item]

    def test_layer_key_must_be_valid_name(self) -> None:
        for bad in ("", "1A", "A-B", "A\n", "a b"):
            with self.subTest(bad=bad), self.assertRaises(EnvTemplateError):
                resolve_layers([{bad: "x"}])

    def test_layer_value_must_be_str(self) -> None:
        for bad in (None, 1, True, ["x"], b"x"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_layers([{"A": bad}])  # type: ignore[dict-item]

    def test_invalid_record_rejected_even_if_unused(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("literal", [{"A": "1"}, {"B": 2}])  # type: ignore[dict-item]

    def test_validate_name_accepts_valid(self) -> None:
        self.assertEqual(validate_name("_A1"), "_A1")

    def test_validate_name_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            validate_name(None)

    def test_validate_name_rejects_trailing_newline(self) -> None:
        with self.assertRaises(EnvTemplateError):
            validate_name("A\n")


if __name__ == "__main__":
    unittest.main()
