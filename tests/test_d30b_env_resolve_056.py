import unittest

from repo_ready.d30b_env_resolve_056 import (
    MAX_DEPTH,
    CycleError,
    EnvResolveError,
    Literal,
    MissingKeyError,
    Reference,
    Template,
    find_missing_keys,
    merge_layers,
    parse_template,
    resolve,
    resolve_all,
)


class TestParseTemplate(unittest.TestCase):
    def test_plain_text_is_one_literal(self) -> None:
        self.assertEqual(parse_template("plain"), Template((Literal("plain"),)))

    def test_empty_template_has_no_parts(self) -> None:
        self.assertEqual(parse_template(""), Template(()))

    def test_bare_reference(self) -> None:
        self.assertEqual(parse_template("${HOST}"), Template((Reference("HOST"),)))

    def test_reference_with_default(self) -> None:
        self.assertEqual(
            parse_template("${PORT:-8080}"),
            Template((Reference("PORT", Template((Literal("8080"),))),)),
        )

    def test_empty_default_is_allowed(self) -> None:
        self.assertEqual(parse_template("${A:-}"), Template((Reference("A", Template(())),)))

    def test_nested_default_reference(self) -> None:
        parsed = parse_template("${A:-${B:-x}}")
        inner = Template((Reference("B", Template((Literal("x"),))),))
        self.assertEqual(parsed, Template((Reference("A", inner),)))

    def test_literal_around_references_keeps_order(self) -> None:
        parsed = parse_template("a${X}b")
        self.assertEqual(parsed.parts, (Literal("a"), Reference("X"), Literal("b")))

    def test_dollar_without_brace_is_literal(self) -> None:
        self.assertEqual(parse_template("$HOME $"), Template((Literal("$HOME $"),)))

    def test_closing_brace_outside_reference_is_literal(self) -> None:
        self.assertEqual(parse_template("a}b"), Template((Literal("a}b"),)))

    def test_unterminated_reference_is_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            parse_template("${A")

    def test_unterminated_default_is_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            parse_template("${A:-x")

    def test_reference_without_name_is_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            parse_template("${}")

    def test_reference_name_starting_with_digit_is_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            parse_template("${1A}")

    def test_name_followed_by_garbage_is_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            parse_template("${A B}")

    def test_trailing_newline_is_not_part_of_name(self) -> None:
        with self.assertRaises(EnvResolveError):
            parse_template("${A\n}")

    def test_nesting_at_limit_is_accepted(self) -> None:
        text = "x"
        for _ in range(MAX_DEPTH - 1):
            text = "${A:-" + text + "}"
        parse_template(text)

    def test_nesting_past_limit_is_rejected(self) -> None:
        text = "x"
        for _ in range(MAX_DEPTH + 5):
            text = "${A:-" + text + "}"
        with self.assertRaises(EnvResolveError):
            parse_template(text)

    def test_non_string_template_is_type_error(self) -> None:
        for bad in (None, 1, b"${A}", ["${A}"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_template(bad)


class TestMergeLayers(unittest.TestCase):
    def test_later_layer_overrides_earlier(self) -> None:
        self.assertEqual(merge_layers([{"A": "1", "B": "1"}, {"B": "2"}]), {"A": "1", "B": "2"})

    def test_no_layers_gives_empty_mapping(self) -> None:
        self.assertEqual(merge_layers([]), {})

    def test_empty_layer_is_allowed(self) -> None:
        self.assertEqual(merge_layers([{}, {"A": ""}]), {"A": ""})

    def test_tuple_of_layers_is_accepted(self) -> None:
        self.assertEqual(merge_layers(({"A": "1"},)), {"A": "1"})

    def test_layers_must_be_sequence(self) -> None:
        for bad in (None, {"A": "1"}, "A", b"A", 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                merge_layers(bad)

    def test_layer_must_be_mapping(self) -> None:
        for bad in (None, [("A", "1")], "A=1", 5):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                merge_layers([bad])

    def test_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            merge_layers([{1: "x"}])

    def test_key_must_be_valid_name(self) -> None:
        for bad in ("", "1A", "A-B", "A B", "A\n", "é"):
            with self.subTest(bad=bad), self.assertRaises(EnvResolveError):
                merge_layers([{bad: "x"}])

    def test_value_must_be_str(self) -> None:
        for bad in (None, 1, True, ["x"], b"x"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                merge_layers([{"A": bad}])


class TestResolve(unittest.TestCase):
    def test_plain_value(self) -> None:
        self.assertEqual(resolve("A", [{"A": "hello"}]), "hello")

    def test_empty_value_is_empty_string(self) -> None:
        self.assertEqual(resolve("A", [{"A": ""}]), "")

    def test_reference_expands_from_layers(self) -> None:
        self.assertEqual(resolve("URL", [{"HOST": "h", "URL": "http://${HOST}/x"}]), "http://h/x")

    def test_default_used_when_missing(self) -> None:
        self.assertEqual(resolve("A", [{"A": "${PORT:-8080}"}]), "8080")

    def test_default_used_when_empty(self) -> None:
        self.assertEqual(resolve("A", [{"PORT": "", "A": "${PORT:-8080}"}]), "8080")

    def test_default_ignored_when_set(self) -> None:
        self.assertEqual(resolve("A", [{"PORT": "9000", "A": "${PORT:-8080}"}]), "9000")

    def test_empty_default_resolves_to_empty(self) -> None:
        self.assertEqual(resolve("A", [{"A": "[${MISSING:-}]"}]), "[]")

    def test_default_can_reference_other_key(self) -> None:
        self.assertEqual(resolve("A", [{"B": "bee", "A": "${X:-${B}}"}]), "bee")

    def test_nested_default_chain(self) -> None:
        self.assertEqual(resolve("A", [{"A": "${X:-${Y:-${Z:-last}}}"}]), "last")

    def test_later_layer_wins_for_referenced_key(self) -> None:
        layers = [{"HOST": "old", "URL": "${HOST}"}, {"HOST": "new"}]
        self.assertEqual(resolve("URL", layers), "new")

    def test_later_layer_can_override_template_value(self) -> None:
        layers = [{"A": "${B:-x}", "B": "y"}, {"A": "plain"}]
        self.assertEqual(resolve("A", layers), "plain")

    def test_reference_is_expanded_recursively(self) -> None:
        layers = [{"A": "${B}-a", "B": "${C}-b", "C": "c"}]
        self.assertEqual(resolve("A", layers), "c-b-a")

    def test_dollar_text_is_preserved(self) -> None:
        self.assertEqual(resolve("A", [{"A": "$HOME}"}]), "$HOME}")

    def test_same_key_referenced_twice(self) -> None:
        self.assertEqual(resolve("A", [{"B": "b", "A": "${B}${B}"}]), "bb")

    def test_missing_top_level_key(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve("NOPE", [{"A": "1"}])
        self.assertEqual(ctx.exception.key, "NOPE")
        self.assertEqual(ctx.exception.chain, ())

    def test_missing_key_without_default_reports_chain(self) -> None:
        layers = [{"A": "${B}", "B": "${C}"}]
        with self.assertRaises(MissingKeyError) as ctx:
            resolve("A", layers)
        self.assertEqual(ctx.exception.key, "C")
        self.assertEqual(ctx.exception.chain, ("A", "B"))
        self.assertIn("A -> B", str(ctx.exception))
        self.assertIn("'C'", str(ctx.exception))

    def test_missing_key_is_environment_error_subclass(self) -> None:
        self.assertTrue(issubclass(MissingKeyError, EnvResolveError))
        self.assertTrue(issubclass(EnvResolveError, ValueError))

    def test_direct_self_cycle(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve("A", [{"A": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_indirect_cycle_reports_loop(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve("A", [{"A": "${B}", "B": "x${C}", "C": "${B}"}])
        self.assertEqual(ctx.exception.cycle, ("B", "C", "B"))

    def test_cycle_through_default(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve("A", [{"A": "${B:-${A}}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_cycle_through_empty_value_default(self) -> None:
        with self.assertRaises(CycleError):
            resolve("A", [{"A": "${A:-x}"}])

    def test_cycle_error_is_environment_error_subclass(self) -> None:
        self.assertTrue(issubclass(CycleError, EnvResolveError))

    def test_repeated_reference_is_not_a_cycle(self) -> None:
        self.assertEqual(resolve("A", [{"A": "${B}${C}", "B": "1", "C": "${B}"}]), "11")

    def test_default_not_evaluated_when_value_set(self) -> None:
        # The default would cycle, but it is never expanded.
        self.assertEqual(resolve("A", [{"A": "${B:-${A}}", "B": "ok"}]), "ok")

    def test_reference_chain_longer_than_limit_is_rejected(self) -> None:
        values = {f"K{i}": "${K" + str(i + 1) + "}" for i in range(MAX_DEPTH + 5)}
        values[f"K{MAX_DEPTH + 5}"] = "end"
        with self.assertRaises(EnvResolveError) as ctx:
            resolve("K0", [values])
        self.assertNotIsInstance(ctx.exception, MissingKeyError)

    def test_chain_at_limit_resolves(self) -> None:
        values = {f"K{i}": "${K" + str(i + 1) + "}" for i in range(MAX_DEPTH - 2)}
        values[f"K{MAX_DEPTH - 2}"] = "end"
        self.assertEqual(resolve("K0", [values]), "end")

    def test_malformed_value_reports_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve("A", [{"A": "${B"}])

    def test_key_argument_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve(None, [{"A": "1"}])

    def test_key_argument_must_be_valid_name(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve("A-B", [{"A-B": "1"}])

    def test_layers_argument_is_validated(self) -> None:
        with self.assertRaises(TypeError):
            resolve("A", {"A": "1"})

    def test_empty_layers_is_missing_key(self) -> None:
        with self.assertRaises(MissingKeyError):
            resolve("A", [])


class TestResolveAll(unittest.TestCase):
    def test_empty_input_gives_empty_dict(self) -> None:
        self.assertEqual(resolve_all([]), {})

    def test_result_is_sorted_by_key(self) -> None:
        result = resolve_all([{"Z": "1", "A": "2", "M": "3"}])
        self.assertEqual(list(result), ["A", "M", "Z"])

    def test_all_values_expanded_with_layers(self) -> None:
        result = resolve_all([{"HOST": "h", "URL": "${HOST}:${PORT:-80}"}, {"HOST": "x"}])
        self.assertEqual(result, {"HOST": "x", "URL": "x:80"})

    def test_missing_reference_raises(self) -> None:
        with self.assertRaises(MissingKeyError):
            resolve_all([{"A": "${NOPE}"}])

    def test_cycle_raises(self) -> None:
        with self.assertRaises(CycleError):
            resolve_all([{"A": "${B}", "B": "${A}"}])

    def test_deterministic_across_layer_order_of_keys(self) -> None:
        first = resolve_all([{"B": "1", "A": "${B}"}])
        second = resolve_all([{"A": "${B}", "B": "1"}])
        self.assertEqual(first, second)
        self.assertEqual(list(first), ["A", "B"])


class TestFindMissingKeys(unittest.TestCase):
    def test_no_references_gives_empty_tuple(self) -> None:
        self.assertEqual(find_missing_keys("literal", []), ())

    def test_present_keys_are_not_missing(self) -> None:
        self.assertEqual(find_missing_keys("${A}", [{"A": "1"}]), ())

    def test_missing_keys_are_sorted_and_unique(self) -> None:
        self.assertEqual(find_missing_keys("${Z}${A}${Z}", []), ("A", "Z"))

    def test_default_suppresses_missing(self) -> None:
        self.assertEqual(find_missing_keys("${A:-x}", []), ())

    def test_missing_inside_default_is_reported(self) -> None:
        self.assertEqual(find_missing_keys("${A:-${B}}", []), ("B",))

    def test_transitive_missing_is_reported(self) -> None:
        self.assertEqual(find_missing_keys("${A}", [{"A": "${B}"}]), ("B",))

    def test_cycle_does_not_loop_forever(self) -> None:
        self.assertEqual(find_missing_keys("${A}", [{"A": "${B}", "B": "${A}"}]), ())

    def test_template_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            find_missing_keys(["${A}"], [])

    def test_malformed_template_raises(self) -> None:
        with self.assertRaises(EnvResolveError):
            find_missing_keys("${A", [])


if __name__ == "__main__":
    unittest.main()
