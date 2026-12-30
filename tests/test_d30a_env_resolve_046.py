import dataclasses
import unittest
from collections import OrderedDict

from repo_ready.d30a_env_resolve_046 import (
    MAX_DEPTH,
    CycleError,
    EnvResolveError,
    Literal,
    MissingKeyError,
    Reference,
    Resolution,
    TemplateSyntaxError,
    parse_template,
    referenced_names,
    resolve,
)


class ParseTests(unittest.TestCase):
    def test_empty_template_gives_no_nodes(self):
        self.assertEqual(parse_template(""), ())

    def test_plain_text_is_one_literal(self):
        self.assertEqual(parse_template("hello"), (Literal("hello"),))

    def test_bare_reference(self):
        self.assertEqual(parse_template("${A}"), (Reference("A", None, 0),))

    def test_reference_with_default(self):
        nodes = parse_template("x${A:-d}y")
        self.assertEqual(nodes[0], Literal("x"))
        self.assertEqual(nodes[1], Reference("A", (Literal("d"),), 1))
        self.assertEqual(nodes[2], Literal("y"))

    def test_empty_default_is_kept(self):
        self.assertEqual(parse_template("${A:-}"), (Reference("A", (), 0),))

    def test_nested_default(self):
        nodes = parse_template("${A:-${B:-c}}")
        inner = nodes[0].default[0]
        self.assertEqual(inner, Reference("B", (Literal("c"),), 5))

    def test_lone_dollar_and_closing_brace_are_literal(self):
        self.assertEqual(parse_template("$5 } $"), (Literal("$5 } $"),))

    def test_bare_dollar_brace_in_default_is_error(self):
        with self.assertRaises(TemplateSyntaxError):
            parse_template("${A:-x${}")

    def test_unterminated_reference(self):
        with self.assertRaises(TemplateSyntaxError) as ctx:
            parse_template("abc ${A")
        self.assertEqual(ctx.exception.offset, 7)

    def test_unterminated_default(self):
        with self.assertRaises(TemplateSyntaxError):
            parse_template("${A:-x")

    def test_missing_name(self):
        with self.assertRaises(TemplateSyntaxError):
            parse_template("${}")

    def test_name_starting_with_digit_is_error(self):
        with self.assertRaises(TemplateSyntaxError):
            parse_template("${1A}")

    def test_single_dash_or_colon_only_is_error(self):
        with self.assertRaises(TemplateSyntaxError):
            parse_template("${A-x}")
        with self.assertRaises(TemplateSyntaxError):
            parse_template("${A:x}")

    def test_nesting_limit(self):
        deep = "${A:-" * (MAX_DEPTH + 1) + "x" + "}" * (MAX_DEPTH + 1)
        with self.assertRaises(TemplateSyntaxError):
            parse_template(deep)

    def test_template_must_be_str(self):
        for bad in (None, b"${A}", 1, ["${A}"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_template(bad)

    def test_referenced_names_sorted_unique_includes_defaults(self):
        self.assertEqual(referenced_names("${B} ${A:-${C}} ${B}"), ("A", "B", "C"))
        self.assertEqual(referenced_names("plain"), ())


class ResolveHappyPathTests(unittest.TestCase):
    def test_no_references(self):
        self.assertEqual(resolve("abc", []), Resolution("abc", (), (), ()))

    def test_empty_template(self):
        self.assertEqual(resolve("", [{"A": "1"}]).text, "")

    def test_simple_substitution(self):
        result = resolve("host=${HOST}", [{"HOST": "example"}])
        self.assertEqual(result.text, "host=example")
        self.assertEqual(result.used, ("HOST",))

    def test_default_used_when_missing(self):
        result = resolve("${PORT:-8080}", [{}])
        self.assertEqual(result.text, "8080")
        self.assertEqual(result.defaulted, ("PORT",))
        self.assertEqual(result.used, ())

    def test_default_ignored_when_set(self):
        result = resolve("${PORT:-8080}", [{"PORT": "9"}])
        self.assertEqual(result.text, "9")
        self.assertEqual(result.defaulted, ())

    def test_empty_value_falls_back_to_default(self):
        self.assertEqual(resolve("${A:-d}", [{"A": ""}]).text, "d")

    def test_empty_value_without_default_is_empty(self):
        result = resolve("[${A}]", [{"A": ""}])
        self.assertEqual(result.text, "[]")
        self.assertEqual(result.used, ("A",))

    def test_empty_default(self):
        self.assertEqual(resolve("[${A:-}]", [{}]).text, "[]")

    def test_first_layer_wins(self):
        result = resolve("${A}", [{"A": "over"}, {"A": "base"}])
        self.assertEqual(result.text, "over")

    def test_later_layer_fills_gaps(self):
        result = resolve("${A}-${B}", [{"A": "1"}, {"B": "2"}])
        self.assertEqual(result.text, "1-2")
        self.assertEqual(result.used, ("A", "B"))

    def test_nested_default_uses_second_variable(self):
        self.assertEqual(resolve("${A:-${B:-last}}", [{"B": "b"}]).text, "b")
        self.assertEqual(resolve("${A:-${B:-last}}", [{}]).text, "last")

    def test_value_is_template_expanded_recursively(self):
        result = resolve("${URL}", [{"URL": "http://${HOST}:${PORT:-80}", "HOST": "h"}])
        self.assertEqual(result.text, "http://h:80")
        self.assertEqual(result.used, ("HOST", "URL"))
        self.assertEqual(result.defaulted, ("PORT",))

    def test_deep_chain_of_values(self):
        layer = {f"V{i}": f"${{V{i + 1}}}" for i in range(20)}
        layer["V20"] = "end"
        self.assertEqual(resolve("${V0}", [layer]).text, "end")

    def test_dollar_without_brace_passes_through(self):
        self.assertEqual(resolve("cost $5", []).text, "cost $5")

    def test_mapping_types_accepted(self):
        od = OrderedDict([("A", "x")])
        self.assertEqual(resolve("${A}", [od]).text, "x")

    def test_result_is_frozen(self):
        result = resolve("a", [])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.text = "b"  # type: ignore[misc]

    def test_output_ordering_is_deterministic(self):
        layer = {"Z": "1", "A": "2", "M": "3"}
        result = resolve("${Z}${A}${M}${Q:-x}${B:-y}", [layer])
        self.assertEqual(result.used, ("A", "M", "Z"))
        self.assertEqual(result.defaulted, ("B", "Q"))


class ResolveErrorTests(unittest.TestCase):
    def test_missing_key_raises_with_key(self):
        with self.assertRaises(MissingKeyError) as ctx:
            resolve("${NOPE}", [{}])
        self.assertEqual(ctx.exception.key, "NOPE")
        self.assertEqual(ctx.exception.chain, ())
        self.assertIsInstance(ctx.exception, EnvResolveError)

    def test_missing_key_reports_chain(self):
        with self.assertRaises(MissingKeyError) as ctx:
            resolve("${A}", [{"A": "${B}-${C:-ok}", "B": "${D}"}])
        self.assertEqual(ctx.exception.key, "D")
        self.assertEqual(ctx.exception.chain, ("A", "B"))
        self.assertIn("A -> B", str(ctx.exception))

    def test_missing_key_inside_default_is_error(self):
        with self.assertRaises(MissingKeyError) as ctx:
            resolve("${A:-${B}}", [{}])
        self.assertEqual(ctx.exception.key, "B")

    def test_non_strict_keeps_missing_reference(self):
        result = resolve("a ${X} ${Y:-y} ${X}", [{}], strict=False)
        self.assertEqual(result.text, "a ${X} y ${X}")
        self.assertEqual(result.missing, ("X",))
        self.assertEqual(result.defaulted, ("Y",))

    def test_non_strict_missing_inside_value(self):
        result = resolve("${A}", [{"A": "<${B}>"}], strict=False)
        self.assertEqual(result.text, "<${B}>")
        self.assertEqual(result.missing, ("B",))

    def test_self_reference_is_cycle(self):
        with self.assertRaises(CycleError) as ctx:
            resolve("${A}", [{"A": "${A}"}])
        self.assertEqual(ctx.exception.chain, ("A", "A"))

    def test_indirect_cycle_reports_full_loop(self):
        with self.assertRaises(CycleError) as ctx:
            resolve("${A}", [{"A": "x${B}", "B": "${C}", "C": "${B}"}])
        self.assertEqual(ctx.exception.chain, ("B", "C", "B"))
        self.assertIsInstance(ctx.exception, EnvResolveError)

    def test_cycle_in_non_strict_mode_still_raises(self):
        with self.assertRaises(CycleError):
            resolve("${A}", [{"A": "${A}"}], strict=False)

    def test_cycle_via_default_value_is_detected(self):
        with self.assertRaises(CycleError):
            resolve("${A:-x}", [{"A": "${A:-y}"}])

    def test_same_name_twice_is_not_a_cycle(self):
        self.assertEqual(resolve("${A}${A}", [{"A": "v"}]).text, "vv")

    def test_value_nesting_limit(self):
        layer = {f"V{i}": f"${{V{i + 1}}}" for i in range(MAX_DEPTH + 5)}
        layer[f"V{MAX_DEPTH + 5}"] = "end"
        with self.assertRaises(EnvResolveError) as ctx:
            resolve("${V0}", [layer])
        self.assertNotIsInstance(ctx.exception, CycleError)

    def test_template_syntax_error_propagates(self):
        with self.assertRaises(TemplateSyntaxError):
            resolve("${A", [{}])

    def test_malformed_value_template_propagates(self):
        with self.assertRaises(TemplateSyntaxError):
            resolve("${A}", [{"A": "${"}])

    def test_strict_must_be_bool(self):
        with self.assertRaises(TypeError):
            resolve("a", [], strict=1)  # type: ignore[arg-type]


class InputValidationTests(unittest.TestCase):
    def test_template_wrong_type(self):
        for bad in (None, b"x", 3, ["${A}"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve(bad, [{}])  # type: ignore[arg-type]

    def test_layers_must_be_sequence_not_str_or_mapping(self):
        for bad in ("abc", b"abc", None, 3, {"A": "1"}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve("a", bad)  # type: ignore[arg-type]

    def test_layer_must_be_mapping(self):
        for bad in (None, "A=1", ["A"], ("A", "1"), 5):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve("a", [{}, bad])  # type: ignore[list-item]

    def test_unused_bad_entry_is_still_rejected(self):
        with self.assertRaises(TypeError):
            resolve("plain", [{"A": "1", "B": 2}])

    def test_non_str_key_rejected_even_when_unused(self):
        with self.assertRaises(TypeError):
            resolve("plain", [{1: "x"}])  # type: ignore[dict-item]

    def test_non_str_value_rejected_even_when_unused(self):
        for bad in (None, 1, ["x"], b"x", True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve("plain", [{"A": bad}])  # type: ignore[dict-item]

    def test_invalid_key_name_rejected_even_when_unused(self):
        for bad in ("", "1A", "A-B", "A B", "A=B"):
            with self.subTest(bad=bad), self.assertRaises(EnvResolveError):
                resolve("plain", [{bad: "x"}])

    def test_unhashable_or_list_values_do_not_crash(self):
        with self.assertRaises(TypeError):
            resolve("${A}", [{"A": ["x"]}])  # type: ignore[dict-item]

    def test_huge_integer_value_is_type_error_not_overflow(self):
        with self.assertRaises(TypeError):
            resolve("plain", [{"A": 10**400}])  # type: ignore[dict-item]

    def test_empty_layers_sequence_is_fine(self):
        self.assertEqual(resolve("${A:-z}", ()).text, "z")
        self.assertEqual(resolve("${A:-z}", []).text, "z")


if __name__ == "__main__":
    unittest.main()
