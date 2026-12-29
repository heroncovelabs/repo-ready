import dataclasses
import unittest

from repo_ready.d29a_env_resolve_236 import (
    MAX_NESTING,
    EnvCycleError,
    EnvMissingKeyError,
    EnvResolution,
    EnvResolveError,
    EnvTemplateSyntaxError,
    Literal,
    Reference,
    parse_template,
    resolve_env,
    resolve_template,
)


class TestParse(unittest.TestCase):
    def test_plain_text_is_one_literal(self) -> None:
        self.assertEqual(parse_template("hello"), (Literal("hello"),))

    def test_empty_template_has_no_segments(self) -> None:
        self.assertEqual(parse_template(""), ())

    def test_reference_without_default(self) -> None:
        self.assertEqual(parse_template("${HOST}"), (Reference("HOST", None),))

    def test_reference_with_empty_default(self) -> None:
        self.assertEqual(parse_template("${HOST:-}"), (Reference("HOST", ()),))

    def test_reference_with_default_text(self) -> None:
        self.assertEqual(
            parse_template("${PORT:-8080}"), (Reference("PORT", (Literal("8080"),)),)
        )

    def test_dollar_double_is_escape(self) -> None:
        self.assertEqual(parse_template("$$HOME"), (Literal("$HOME"),))

    def test_bare_dollar_name_is_literal(self) -> None:
        self.assertEqual(parse_template("$HOME"), (Literal("$HOME"),))

    def test_trailing_dollar_is_literal(self) -> None:
        self.assertEqual(parse_template("cost$"), (Literal("cost$"),))

    def test_stray_closing_brace_is_literal(self) -> None:
        self.assertEqual(parse_template("a}b"), (Literal("a}b"),))

    def test_nested_default_is_parsed(self) -> None:
        segments = parse_template("${A:-${B:-x}}")
        self.assertEqual(
            segments,
            (Reference("A", (Reference("B", (Literal("x"),)),)),),
        )

    def test_escaped_dollar_inside_default_is_literal(self) -> None:
        self.assertEqual(parse_template("${A:-$$}"), (Reference("A", (Literal("$"),)),))

    def test_escaped_reference_opener_inside_default_is_literal(self) -> None:
        self.assertEqual(parse_template("${A:-$${B}"), (Reference("A", (Literal("${B"),)),))

    def test_non_str_template_is_type_error(self) -> None:
        for bad in (None, b"${A}", 1, ["${A}"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_template(bad)  # type: ignore[arg-type]

    def test_non_str_key_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_template("x", key=3)  # type: ignore[arg-type]

    def test_unterminated_reference_is_syntax_error(self) -> None:
        with self.assertRaises(EnvTemplateSyntaxError):
            parse_template("${A")

    def test_unterminated_default_is_syntax_error(self) -> None:
        with self.assertRaises(EnvTemplateSyntaxError):
            parse_template("${A:-${B}")

    def test_invalid_name_is_syntax_error(self) -> None:
        for bad in ("${1A}", "${}", "${-A}", "${A B}", "${A.B}"):
            with self.subTest(bad=bad), self.assertRaises(EnvTemplateSyntaxError):
                parse_template(bad)

    def test_bad_separator_is_syntax_error(self) -> None:
        for bad in ("${A:B}", "${A-x}", "${A:}", "${A?x}"):
            with self.subTest(bad=bad), self.assertRaises(EnvTemplateSyntaxError):
                parse_template(bad)

    def test_syntax_error_names_the_key(self) -> None:
        with self.assertRaises(EnvTemplateSyntaxError) as ctx:
            resolve_env({"DB_URL": "${oops"})
        self.assertEqual(ctx.exception.key, "DB_URL")
        self.assertIn("'DB_URL'", str(ctx.exception))

    def test_nesting_limit_is_enforced(self) -> None:
        deep = "x"
        for _ in range(MAX_NESTING + 2):
            deep = "${A:-" + deep + "}"
        with self.assertRaises(EnvTemplateSyntaxError):
            parse_template(deep)

    def test_nesting_at_limit_is_accepted(self) -> None:
        deep = "x"
        for _ in range(MAX_NESTING - 1):
            deep = "${A:-" + deep + "}"
        parse_template(deep)


class TestResolveEnv(unittest.TestCase):
    def test_none_arguments_give_empty_result(self) -> None:
        result = resolve_env()
        self.assertEqual(result.values, ())
        self.assertEqual(result.as_dict(), {})

    def test_empty_mappings_give_empty_result(self) -> None:
        self.assertEqual(resolve_env({}, []).values, ())

    def test_literal_template(self) -> None:
        self.assertEqual(resolve_env({"A": "plain"}).as_dict(), {"A": "plain"})

    def test_empty_template_value(self) -> None:
        self.assertEqual(resolve_env({"A": ""}).as_dict(), {"A": ""})

    def test_value_from_layer(self) -> None:
        result = resolve_env({"URL": "http://${HOST}"}, [{"HOST": "example"}])
        self.assertEqual(result["URL"], "http://example")

    def test_default_used_when_unset(self) -> None:
        self.assertEqual(resolve_env({"P": "${PORT:-8080}"}).as_dict(), {"P": "8080"})

    def test_default_used_when_empty(self) -> None:
        result = resolve_env({"P": "${PORT:-8080}"}, [{"PORT": ""}])
        self.assertEqual(result["P"], "8080")

    def test_set_value_beats_default(self) -> None:
        result = resolve_env({"P": "${PORT:-8080}"}, [{"PORT": "9000"}])
        self.assertEqual(result["P"], "9000")

    def test_empty_value_without_default_is_kept(self) -> None:
        result = resolve_env({"P": "[${PORT}]"}, [{"PORT": ""}])
        self.assertEqual(result["P"], "[]")

    def test_empty_default_resolves_to_empty(self) -> None:
        self.assertEqual(resolve_env({"P": "a${X:-}b"}).as_dict(), {"P": "ab"})

    def test_escape_produces_literal_dollar(self) -> None:
        self.assertEqual(resolve_env({"P": "$$${X:-1}"}).as_dict(), {"P": "$1"})

    def test_bare_dollar_name_is_not_expanded(self) -> None:
        result = resolve_env({"P": "$HOME"}, [{"HOME": "/root"}])
        self.assertEqual(result["P"], "$HOME")

    def test_template_references_template(self) -> None:
        result = resolve_env({"BASE": "http://h", "URL": "${BASE}/api"})
        self.assertEqual(result.as_dict(), {"BASE": "http://h", "URL": "http://h/api"})

    def test_template_beats_layer_of_same_name(self) -> None:
        result = resolve_env({"A": "from-template", "B": "${A}"}, [{"A": "from-layer"}])
        self.assertEqual(result["B"], "from-template")

    def test_first_layer_wins(self) -> None:
        result = resolve_env({"A": "${X}"}, [{"X": "first"}, {"X": "second"}])
        self.assertEqual(result["A"], "first")

    def test_later_layer_fills_gaps(self) -> None:
        result = resolve_env({"A": "${X}${Y}"}, [{"X": "1"}, {"Y": "2"}])
        self.assertEqual(result["A"], "12")

    def test_layer_values_are_not_expanded(self) -> None:
        result = resolve_env({"A": "${X}"}, [{"X": "${Y}", "Y": "no"}])
        self.assertEqual(result["A"], "${Y}")

    def test_nested_default_chain(self) -> None:
        result = resolve_env({"A": "${X:-${Y:-${Z:-last}}}"})
        self.assertEqual(result["A"], "last")

    def test_nested_default_prefers_first_set(self) -> None:
        result = resolve_env({"A": "${X:-${Y:-${Z:-last}}}"}, [{"Y": "mid", "Z": "z"}])
        self.assertEqual(result["A"], "mid")

    def test_default_referencing_template(self) -> None:
        result = resolve_env({"BASE": "b", "A": "${X:-${BASE}}"})
        self.assertEqual(result["A"], "b")

    def test_chain_of_templates(self) -> None:
        result = resolve_env({"A": "${B}!", "B": "${C}?", "C": "x"})
        self.assertEqual(result.as_dict(), {"A": "x?!", "B": "x?", "C": "x"})

    def test_shared_dependency_resolved_once_consistently(self) -> None:
        result = resolve_env({"A": "${S}", "B": "${S}${S}", "S": "${X:-s}"})
        self.assertEqual(result.as_dict(), {"A": "s", "B": "ss", "S": "s"})

    def test_output_is_sorted_by_key(self) -> None:
        result = resolve_env({"zeta": "1", "alpha": "2", "mid": "3"})
        self.assertEqual([k for k, _ in result.values], ["alpha", "mid", "zeta"])

    def test_output_independent_of_input_order(self) -> None:
        a = resolve_env({"x": "${y}", "y": "1", "z": "2"})
        b = resolve_env({"z": "2", "y": "1", "x": "${y}"})
        self.assertEqual(a, b)

    def test_result_is_frozen_dataclass(self) -> None:
        result = resolve_env({"A": "1"})
        self.assertIsInstance(result, EnvResolution)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.values = ()  # type: ignore[misc]

    def test_getitem_missing_key_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            resolve_env({"A": "1"})["B"]

    def test_inputs_are_not_mutated(self) -> None:
        templates = {"A": "${X:-1}"}
        layers = [{"X": "2"}]
        resolve_env(templates, layers)
        self.assertEqual(templates, {"A": "${X:-1}"})
        self.assertEqual(layers, [{"X": "2"}])

    def test_layers_accept_tuple(self) -> None:
        self.assertEqual(resolve_env({"A": "${X}"}, ({"X": "1"},))["A"], "1")

    def test_unicode_values_pass_through(self) -> None:
        self.assertEqual(resolve_env({"A": "${X}"}, [{"X": "naïve-✓"}])["A"], "naïve-✓")

    def test_colon_dash_outside_reference_is_literal(self) -> None:
        self.assertEqual(resolve_env({"A": "a:-b"}).as_dict(), {"A": "a:-b"})


class TestCycles(unittest.TestCase):
    def test_two_key_cycle(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env({"A": "${B}", "B": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_self_reference(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env({"A": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_self_reference_in_default_is_cycle(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env({"A": "${A:-x}"})

    def test_cycle_is_detected_even_when_default_would_be_used(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env({"A": "${B:-${A}}"}, [{"B": "set"}])

    def test_cycle_in_longer_chain_reports_only_the_loop(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env({"A": "${B}", "B": "${C}", "C": "${D}", "D": "${B}"})
        self.assertEqual(ctx.exception.cycle, ("B", "C", "D", "B"))

    def test_cycle_reported_deterministically(self) -> None:
        templates = {"Y": "${X}", "X": "${Y}", "Q": "${R}", "R": "${Q}"}
        for _ in range(3):
            with self.assertRaises(EnvCycleError) as ctx:
                resolve_env(templates)
            self.assertEqual(ctx.exception.cycle, ("Q", "R", "Q"))

    def test_layer_entry_does_not_hide_template_cycle(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env({"A": "${B}", "B": "${A}"}, [{"A": "x", "B": "y"}])

    def test_cycle_is_resolution_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env({"A": "${A}"})

    def test_acyclic_diamond_is_not_a_cycle(self) -> None:
        result = resolve_env({"A": "${B}${C}", "B": "${D}", "C": "${D}", "D": "d"})
        self.assertEqual(result["A"], "dd")


class TestMissing(unittest.TestCase):
    def test_missing_without_default(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env({"A": "${NOPE}"})
        self.assertEqual(ctx.exception.missing, ("NOPE",))
        self.assertEqual(ctx.exception.references, (("A", "NOPE"),))

    def test_missing_names_are_sorted_and_unique(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env({"B": "${Z}${Y}", "A": "${Z}"})
        self.assertEqual(ctx.exception.missing, ("Y", "Z"))
        self.assertEqual(ctx.exception.references, (("A", "Z"), ("B", "Y"), ("B", "Z")))

    def test_all_missing_reported_together(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env({"A": "${X}", "B": "${Y}"})
        self.assertEqual(ctx.exception.missing, ("X", "Y"))
        self.assertIn("A needs X", str(ctx.exception))
        self.assertIn("B needs Y", str(ctx.exception))

    def test_default_suppresses_missing(self) -> None:
        self.assertEqual(resolve_env({"A": "${X:-ok}"}).as_dict(), {"A": "ok"})

    def test_missing_inside_default_is_reported(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env({"A": "${X:-${Y}}"})
        self.assertEqual(ctx.exception.missing, ("Y",))

    def test_missing_through_template_chain_is_attributed_to_owner(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env({"A": "${B}", "B": "${Q}"})
        self.assertEqual(ctx.exception.references, (("B", "Q"),))

    def test_missing_is_resolution_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env({"A": "${NOPE}"})


class TestResolveTemplate(unittest.TestCase):
    def test_plain_text(self) -> None:
        self.assertEqual(resolve_template("abc"), "abc")

    def test_with_layers(self) -> None:
        self.assertEqual(resolve_template("${H}:${P:-80}", [{"H": "x"}]), "x:80")

    def test_none_layers(self) -> None:
        self.assertEqual(resolve_template("${P:-80}", None), "80")

    def test_missing_raises_with_placeholder_owner(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_template("${NOPE}")
        self.assertEqual(ctx.exception.references, (("<template>", "NOPE"),))

    def test_non_str_template_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template(None)  # type: ignore[arg-type]

    def test_syntax_error_raised(self) -> None:
        with self.assertRaises(EnvTemplateSyntaxError):
            resolve_template("${")


class TestInputValidation(unittest.TestCase):
    def test_templates_must_be_mapping(self) -> None:
        for bad in ([("A", "1")], "A=1", 3, b"x"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env(bad)  # type: ignore[arg-type]

    def test_template_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({1: "x"})  # type: ignore[dict-item]

    def test_template_key_with_tuple_is_type_error_not_hash_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({("A", "B"): "x"})  # type: ignore[dict-item]

    def test_template_value_must_be_str(self) -> None:
        for bad in (None, 1, ["${A}"], b"x", 1.5, True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env({"A": bad})  # type: ignore[dict-item]

    def test_template_key_must_be_valid_name(self) -> None:
        for bad in ("", "1A", "A-B", "A B", "a.b", " A"):
            with self.subTest(bad=bad), self.assertRaises(EnvResolveError):
                resolve_env({bad: "x"})

    def test_layers_must_be_sequence_of_mappings(self) -> None:
        for bad in ({"X": "1"}, "X", b"X", 5):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env({"A": "x"}, bad)  # type: ignore[arg-type]

    def test_layer_entry_must_be_mapping(self) -> None:
        for bad in (None, ["X"], [("X", "1")], "X=1", 0):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env({"A": "x"}, [bad])  # type: ignore[list-item]

    def test_layer_key_must_be_str_even_when_unused(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "x"}, [{1: "unused"}])  # type: ignore[dict-item]

    def test_layer_key_must_be_valid_name_even_when_unused(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env({"A": "x"}, [{"bad-name": "unused"}])

    def test_layer_value_must_be_str_even_when_unused(self) -> None:
        for bad in (None, 1, ["v"], b"v", False):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env({"A": "x"}, [{"UNUSED": bad}])  # type: ignore[dict-item]

    def test_bad_record_in_later_layer_is_still_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "${X}"}, [{"X": "1"}, {"Y": None}])  # type: ignore[dict-item]

    def test_resolve_template_validates_layers_too(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", [{"Y": 1}])  # type: ignore[dict-item]
        with self.assertRaises(EnvResolveError):
            resolve_template("x", [{"": "1"}])

    def test_empty_layer_mapping_is_valid(self) -> None:
        self.assertEqual(resolve_env({"A": "x"}, [{}]).as_dict(), {"A": "x"})

    def test_large_template_value_is_accepted(self) -> None:
        big = "a" * 100_000
        self.assertEqual(resolve_env({"A": big}).as_dict(), {"A": big})


class TestBoundaries(unittest.TestCase):
    def test_chain_at_nesting_limit_resolves(self) -> None:
        templates = {"K0": "end"}
        for i in range(1, MAX_NESTING):
            templates[f"K{i}"] = f"${{K{i - 1}}}"
        self.assertEqual(resolve_env(templates)[f"K{MAX_NESTING - 1}"], "end")

    def test_chain_beyond_nesting_limit_is_rejected(self) -> None:
        templates = {"K0": "end"}
        for i in range(1, MAX_NESTING * 3):
            templates[f"K{i}"] = f"${{K{i - 1}}}"
        with self.assertRaises(EnvResolveError):
            resolve_env(templates)

    def test_single_char_name_is_valid(self) -> None:
        self.assertEqual(resolve_env({"_": "${a}", "a": "1"}).as_dict(), {"_": "1", "a": "1"})

    def test_many_templates_are_sorted(self) -> None:
        templates = {f"K{i:04d}": str(i) for i in range(500, 0, -1)}
        keys = [k for k, _ in resolve_env(templates).values]
        self.assertEqual(keys, sorted(templates))


if __name__ == "__main__":
    unittest.main()
