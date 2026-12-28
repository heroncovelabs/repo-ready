import dataclasses
import unittest

from repo_ready.d28f_env_resolve_096 import (
    CircularReferenceError,
    EnvResolveError,
    MissingKey,
    MissingVariableError,
    Reference,
    TemplateSyntaxError,
    find_missing_keys,
    parse_template,
    resolve_env,
)


class TestParseTemplate(unittest.TestCase):
    def test_plain_text_is_single_literal(self) -> None:
        self.assertEqual(parse_template("A", "hello"), ("hello",))

    def test_empty_text_has_no_segments(self) -> None:
        self.assertEqual(parse_template("A", ""), ())

    def test_required_and_default_references(self) -> None:
        self.assertEqual(
            parse_template("A", "x${HOST}:${PORT:-80}"),
            ("x", Reference("HOST", None), ":", Reference("PORT", "80")),
        )

    def test_empty_default_is_kept_as_empty_string(self) -> None:
        self.assertEqual(parse_template("A", "${X:-}"), (Reference("X", ""),))

    def test_lone_dollar_is_literal(self) -> None:
        self.assertEqual(parse_template("A", "$5 and $$ and $"), ("$5 and $$ and $",))

    def test_escaped_looking_dollar_before_reference(self) -> None:
        self.assertEqual(parse_template("A", "$${X}"), ("$", Reference("X", None)))

    def test_unterminated_reference_is_syntax_error(self) -> None:
        with self.assertRaises(TemplateSyntaxError) as ctx:
            parse_template("A", "abc ${X")
        self.assertEqual(ctx.exception.key, "A")
        self.assertEqual(ctx.exception.offset, 4)

    def test_dash_without_colon_is_syntax_error(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            parse_template("A", "${X-default}")

    def test_nested_reference_in_default_is_syntax_error(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            parse_template("A", "${X:-${Y}}")

    def test_name_starting_with_digit_is_syntax_error(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            parse_template("A", "${1X}")

    def test_syntax_error_message_hides_template_text(self) -> None:
        with self.assertRaises(TemplateSyntaxError) as ctx:
            parse_template("A", "secret-value ${")
        self.assertNotIn("secret-value", str(ctx.exception))

    def test_non_str_key_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_template(1, "x")  # type: ignore[arg-type]

    def test_non_str_text_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_template("A", None)  # type: ignore[arg-type]


class TestResolveHappyPaths(unittest.TestCase):
    def test_empty_templates_return_empty_dict(self) -> None:
        self.assertEqual(resolve_env({}), {})

    def test_literal_values_pass_through(self) -> None:
        self.assertEqual(resolve_env({"B": "b", "A": "a"}), {"A": "a", "B": "b"})

    def test_output_is_sorted_by_key(self) -> None:
        self.assertEqual(list(resolve_env({"Z": "1", "A": "2", "M": "3"})), ["A", "M", "Z"])

    def test_default_used_when_no_layer_or_template_defines_name(self) -> None:
        self.assertEqual(resolve_env({"URL": "http://${HOST:-localhost}:${PORT:-8080}"}),
                         {"URL": "http://localhost:8080"})

    def test_layer_value_overrides_default(self) -> None:
        self.assertEqual(resolve_env({"A": "${X:-d}"}, [{"X": "layer"}]), {"A": "layer"})

    def test_higher_priority_layer_wins(self) -> None:
        low = {"X": "low"}
        high = {"X": "high"}
        self.assertEqual(resolve_env({"A": "${X}"}, [low, high]), {"A": "high"})
        self.assertEqual(resolve_env({"A": "${X}"}, [high, low]), {"A": "low"})

    def test_layer_value_is_not_expanded(self) -> None:
        self.assertEqual(resolve_env({"A": "${X}"}, [{"X": "${Y}"}]), {"A": "${Y}"})

    def test_template_key_takes_precedence_over_layer(self) -> None:
        self.assertEqual(resolve_env({"X": "tpl", "A": "${X}"}, [{"X": "layer"}]),
                         {"A": "tpl", "X": "tpl"})

    def test_chained_template_references_resolve(self) -> None:
        result = resolve_env({"A": "${B}-a", "B": "${C}-b", "C": "c"})
        self.assertEqual(result, {"A": "c-b-a", "B": "c-b", "C": "c"})

    def test_reference_to_template_key_ignores_its_default(self) -> None:
        self.assertEqual(resolve_env({"A": "${B:-zzz}", "B": "bb"}), {"A": "bb", "B": "bb"})

    def test_dollar_text_and_empty_default(self) -> None:
        self.assertEqual(resolve_env({"A": "$5 $$ ${X:-}|"}), {"A": "$5 $$ |"})

    def test_diamond_reference_resolved_once(self) -> None:
        result = resolve_env({"A": "${B}${C}", "B": "${D}", "C": "${D}", "D": "d"})
        self.assertEqual(result["A"], "dd")

    def test_long_chain_does_not_hit_recursion_limit(self) -> None:
        count = 5000
        templates = {f"K{i:05d}": f"${{K{i + 1:05d}}}" for i in range(count)}
        templates[f"K{count:05d}"] = "end"
        result = resolve_env(templates)
        self.assertEqual(result["K00000"], "end")

    def test_explicit_empty_layers_tuple(self) -> None:
        self.assertEqual(resolve_env({"A": "a"}, ()), {"A": "a"})

    def test_accepts_list_of_layers_and_any_mapping(self) -> None:
        self.assertEqual(resolve_env({"A": "${X}"}, [dict(X="1")]), {"A": "1"})


class TestMissingKeys(unittest.TestCase):
    def test_missing_required_reference_raises(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_env({"A": "${NOPE}"})
        self.assertEqual(ctx.exception.missing, (MissingKey("NOPE", "A"),))

    def test_error_message_names_variable_and_owner(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_env({"URL": "${HOST}"})
        self.assertIn("HOST", str(ctx.exception))
        self.assertIn("URL", str(ctx.exception))

    def test_all_missing_keys_reported_sorted(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_env({"B": "${Z}${Y}", "A": "${Y}"})
        self.assertEqual(
            ctx.exception.missing,
            (MissingKey("Y", "A"), MissingKey("Y", "B"), MissingKey("Z", "B")),
        )

    def test_find_missing_keys_returns_empty_when_complete(self) -> None:
        self.assertEqual(find_missing_keys({"A": "${B:-x}", "B": "b"}), ())

    def test_find_missing_keys_does_not_raise(self) -> None:
        self.assertEqual(
            find_missing_keys({"A": "${Q}${R:-z}"}),
            (MissingKey("Q", "A"),),
        )

    def test_find_missing_keys_deduplicates(self) -> None:
        self.assertEqual(
            find_missing_keys({"A": "${Q}${Q}"}, [{}]),
            (MissingKey("Q", "A"),),
        )

    def test_layer_satisfies_reference(self) -> None:
        self.assertEqual(find_missing_keys({"A": "${Q}"}, [{"Q": ""}]), ())

    def test_missing_key_is_frozen_dataclass(self) -> None:
        item = MissingKey("Q", "A")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            item.name = "other"  # type: ignore[misc]


class TestCycles(unittest.TestCase):
    def test_two_key_cycle_reports_path(self) -> None:
        with self.assertRaises(CircularReferenceError) as ctx:
            resolve_env({"A": "${B}", "B": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_self_reference_is_cycle(self) -> None:
        with self.assertRaises(CircularReferenceError) as ctx:
            resolve_env({"A": "${A:-x}"})
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_cycle_path_starts_at_entry_of_cycle(self) -> None:
        with self.assertRaises(CircularReferenceError) as ctx:
            resolve_env({"A": "${B}", "B": "${C}", "C": "${B}"})
        self.assertEqual(ctx.exception.cycle, ("B", "C", "B"))

    def test_cycle_is_detected_even_when_other_keys_are_fine(self) -> None:
        with self.assertRaises(CircularReferenceError):
            resolve_env({"A": "ok", "B": "${C}", "C": "${B}", "D": "${A}"})

    def test_cycle_error_is_value_error_subclass(self) -> None:
        self.assertTrue(issubclass(CircularReferenceError, EnvResolveError))
        self.assertTrue(issubclass(CircularReferenceError, ValueError))

    def test_layer_cannot_close_a_cycle(self) -> None:
        self.assertEqual(resolve_env({"A": "${X}"}, [{"X": "${A}"}]), {"A": "${A}"})


class TestErrorHierarchy(unittest.TestCase):
    def test_all_errors_share_base(self) -> None:
        for cls in (TemplateSyntaxError, MissingVariableError, CircularReferenceError):
            self.assertTrue(issubclass(cls, EnvResolveError))

    def test_reference_dataclass_is_frozen_and_hashable(self) -> None:
        self.assertEqual(hash(Reference("A", None)), hash(Reference("A", None)))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Reference("A").name = "B"  # type: ignore[misc]


class TestInvalidInputs(unittest.TestCase):
    def test_templates_must_be_mapping(self) -> None:
        for bad in (None, [], "A=1", ("A", "1")):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env(bad)  # type: ignore[arg-type]

    def test_templates_must_not_be_none_even_when_empty(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env(None)  # type: ignore[arg-type]

    def test_template_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({1: "x"})  # type: ignore[dict-item]

    def test_template_key_must_be_identifier(self) -> None:
        for bad in ("", "1A", "A-B", "A B", "A.B"):
            with self.subTest(bad=bad), self.assertRaises(EnvResolveError):
                resolve_env({bad: "x"})

    def test_template_value_must_be_str(self) -> None:
        for bad in (None, 1, ["a"], b"bytes", {"a": 1}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env({"A": bad})  # type: ignore[dict-item]

    def test_template_value_list_does_not_break_comparison(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": ["x"]})  # type: ignore[dict-item]

    def test_layers_must_be_sequence_not_str_or_mapping(self) -> None:
        for bad in ("abc", b"abc", {"X": "1"}, None, 5):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env({"A": "a"}, bad)  # type: ignore[arg-type]

    def test_layer_entries_must_be_mappings(self) -> None:
        for bad in (None, "X=1", [("X", "1")], 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env({"A": "a"}, [bad])  # type: ignore[list-item]

    def test_layer_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "a"}, [{1: "x"}])  # type: ignore[dict-item]

    def test_layer_key_must_be_identifier(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env({"A": "a"}, [{"BAD-KEY": "x"}])

    def test_layer_value_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "a"}, [{"X": None}])  # type: ignore[dict-item]

    def test_unused_invalid_layer_entry_is_still_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "a"}, [{"UNUSED": 42}])  # type: ignore[dict-item]

    def test_unused_invalid_layer_key_is_still_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env({"A": "a"}, [{"": "x"}])

    def test_find_missing_keys_validates_inputs(self) -> None:
        with self.assertRaises(TypeError):
            find_missing_keys(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            find_missing_keys({"A": 1})  # type: ignore[dict-item]

    def test_syntax_error_raised_before_missing_check(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_env({"A": "${NOPE", "B": "${MISSING}"})

    def test_very_large_integer_is_type_error_not_overflow(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": 10**400})  # type: ignore[dict-item]


class TestDeterminism(unittest.TestCase):
    def test_repeated_calls_are_identical(self) -> None:
        templates = {"B": "${A}-${C:-c}", "A": "a", "D": "${B}"}
        self.assertEqual(resolve_env(templates), resolve_env(templates))

    def test_insertion_order_does_not_change_result(self) -> None:
        first = resolve_env({"A": "${B}", "B": "b"})
        second = resolve_env({"B": "b", "A": "${B}"})
        self.assertEqual(first, second)
        self.assertEqual(list(first), list(second))

    def test_first_error_is_stable_and_sorted(self) -> None:
        for order in ({"B": "${Z}", "A": "${Y}"}, {"A": "${Y}", "B": "${Z}"}):
            with self.subTest(order=list(order)), self.assertRaises(MissingVariableError) as ctx:
                resolve_env(order)
            self.assertEqual(
                ctx.exception.missing,
                (MissingKey("Y", "A"), MissingKey("Z", "B")),
            )

    def test_layer_order_is_significant_only_by_position(self) -> None:
        self.assertEqual(resolve_env({"A": "${X}"}, [{"X": "1"}, {"X": "2"}]), {"A": "2"})


if __name__ == "__main__":
    unittest.main()
