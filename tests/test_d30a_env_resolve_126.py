import unittest
from dataclasses import FrozenInstanceError
from types import MappingProxyType

from repo_ready.d30a_env_resolve_126 import (
    DEFAULT_MAX_DEPTH,
    EnvCycleError,
    EnvLimitError,
    EnvMissingKeyError,
    EnvResolution,
    EnvResolveError,
    EnvSyntaxError,
    merge_env_layers,
    resolve_env,
    resolve_env_layers,
    validate_env_name,
)


class HappyPathTests(unittest.TestCase):
    def test_plain_text_without_references_is_unchanged(self) -> None:
        result = resolve_env("hello world", {})
        self.assertEqual(result, EnvResolution(value="hello world", used_keys=()))

    def test_empty_template_gives_empty_value(self) -> None:
        self.assertEqual(resolve_env("", {}).value, "")

    def test_simple_reference_is_expanded(self) -> None:
        self.assertEqual(resolve_env("${HOST}", {"HOST": "db"}).value, "db")

    def test_reference_inside_text(self) -> None:
        result = resolve_env("postgres://${HOST}:${PORT}/x", {"HOST": "db", "PORT": "5432"})
        self.assertEqual(result.value, "postgres://db:5432/x")

    def test_fallback_used_when_key_missing(self) -> None:
        self.assertEqual(resolve_env("${PORT:-8080}", {}).value, "8080")

    def test_fallback_used_when_value_is_empty(self) -> None:
        self.assertEqual(resolve_env("${PORT:-8080}", {"PORT": ""}).value, "8080")

    def test_fallback_ignored_when_value_is_set(self) -> None:
        self.assertEqual(resolve_env("${PORT:-8080}", {"PORT": "9000"}).value, "9000")

    def test_empty_fallback_is_allowed(self) -> None:
        self.assertEqual(resolve_env("a${X:-}b", {}).value, "ab")

    def test_empty_value_without_fallback_is_set_and_empty(self) -> None:
        self.assertEqual(resolve_env("a${X}b", {"X": ""}).value, "ab")

    def test_layered_value_is_itself_a_template(self) -> None:
        env = {"ROOT": "/srv", "APP": "${ROOT}/app"}
        self.assertEqual(resolve_env("${APP}/bin", env).value, "/srv/app/bin")

    def test_fallback_contains_reference(self) -> None:
        env = {"BASE": "https://x"}
        self.assertEqual(resolve_env("${URL:-${BASE}/v1}", env).value, "https://x/v1")

    def test_nested_fallbacks(self) -> None:
        self.assertEqual(resolve_env("${A:-${B:-${C:-deep}}}", {}).value, "deep")

    def test_fallback_may_contain_colon_and_dollar(self) -> None:
        self.assertEqual(resolve_env("${A:-x:y$z}", {}).value, "x:y$z")

    def test_used_keys_sorted_and_unique(self) -> None:
        env = {"Z": "1", "A": "${Z}", "M": "2"}
        result = resolve_env("${Z}${M}${A}${M}", env)
        self.assertEqual(result.value, "1212")
        self.assertEqual(result.used_keys, ("A", "M", "Z"))

    def test_fallback_key_not_counted_as_used_when_unreferenced(self) -> None:
        self.assertEqual(resolve_env("${A:-${B}}", {"A": "x", "B": "y"}).used_keys, ("A",))

    def test_dollar_without_brace_is_literal(self) -> None:
        self.assertEqual(resolve_env("cost $5 and $", {}).value, "cost $5 and $")

    def test_closing_brace_outside_reference_is_literal(self) -> None:
        self.assertEqual(resolve_env("a}b", {}).value, "a}b")

    def test_mapping_proxy_env_accepted(self) -> None:
        env = MappingProxyType({"A": "1"})
        self.assertEqual(resolve_env("${A}", env).value, "1")

    def test_same_key_used_twice_expands_twice(self) -> None:
        self.assertEqual(resolve_env("${A}-${A}", {"A": "x"}).value, "x-x")

    def test_non_ascii_literal_text(self) -> None:
        self.assertEqual(resolve_env("héllo ${A} ✓", {"A": "wörld"}).value, "héllo wörld ✓")

    def test_deterministic_repeated_calls(self) -> None:
        env = {"A": "${B}", "B": "v"}
        first = resolve_env("${A}", env)
        second = resolve_env("${A}", env)
        self.assertEqual(first, second)

    def test_result_is_frozen(self) -> None:
        result = resolve_env("x", {})
        with self.assertRaises(FrozenInstanceError):
            result.value = "y"  # type: ignore[misc]


class MissingKeyTests(unittest.TestCase):
    def test_missing_key_raises(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env("${NOPE}", {})
        self.assertEqual(ctx.exception.missing, ("NOPE",))

    def test_all_missing_keys_reported_sorted_and_unique(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env("${Z}${A}${Z}${B:-ok}", {})
        self.assertEqual(ctx.exception.missing, ("A", "Z"))

    def test_missing_key_inside_layered_value_reported(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env("${APP}", {"APP": "${ROOT}/app"})
        self.assertEqual(ctx.exception.missing, ("ROOT",))

    def test_missing_key_message_names_keys(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env("${B}${A}", {})
        self.assertIn("A, B", str(ctx.exception))

    def test_missing_key_is_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env("${X}", {})

    def test_unreferenced_missing_key_is_not_reported(self) -> None:
        self.assertEqual(resolve_env("plain", {"A": "${NOPE}"}).value, "plain")

    def test_fallback_prevents_missing_error(self) -> None:
        self.assertEqual(resolve_env("${NOPE:-ok}", {}).value, "ok")


class CycleTests(unittest.TestCase):
    def test_direct_self_reference(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env("${A}", {"A": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_two_key_cycle(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env("${A}", {"A": "${B}", "B": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_longer_cycle_reports_only_loop(self) -> None:
        env = {"ENTRY": "${B}", "B": "${C}", "C": "${D}", "D": "${B}"}
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env("${ENTRY}", env)
        self.assertEqual(ctx.exception.cycle, ("B", "C", "D", "B"))

    def test_cycle_through_fallback(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env("${A:-x}", {"A": "${B:-y}", "B": "${A}"})

    def test_self_reference_in_fallback_is_missing_not_cycle(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env("${A:-${A}}", {})
        self.assertEqual(ctx.exception.missing, ("A",))

    def test_repeated_non_cyclic_reference_is_not_a_cycle(self) -> None:
        env = {"A": "${C}", "B": "${C}", "C": "c"}
        self.assertEqual(resolve_env("${A}${B}", env).value, "cc")

    def test_cycle_is_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env("${A}", {"A": "${A}"})


class LimitTests(unittest.TestCase):
    def test_depth_limit_enforced(self) -> None:
        env = {f"K{i}": f"${{K{i + 1}}}" for i in range(10)}
        env["K10"] = "end"
        with self.assertRaises(EnvLimitError):
            resolve_env("${K0}", env, max_depth=5)

    def test_depth_limit_exact_boundary_passes(self) -> None:
        env = {"A": "${B}", "B": "ok"}
        self.assertEqual(resolve_env("${A}", env, max_depth=2).value, "ok")

    def test_depth_limit_one_below_boundary_fails(self) -> None:
        env = {"A": "${B}", "B": "ok"}
        with self.assertRaises(EnvLimitError):
            resolve_env("${A}", env, max_depth=1)

    def test_default_depth_is_documented_constant(self) -> None:
        self.assertEqual(DEFAULT_MAX_DEPTH, 32)

    def test_expansion_budget_enforced(self) -> None:
        env = {"A": "x${B}${B}", "B": "y"}
        with self.assertRaises(EnvLimitError):
            resolve_env("${A}", env, max_expansions=2)

    def test_exponential_blowup_is_bounded(self) -> None:
        env = {f"L{i}": f"${{L{i + 1}}}${{L{i + 1}}}" for i in range(40)}
        env["L40"] = "x"
        with self.assertRaises(EnvLimitError):
            resolve_env("${L0}", env)


class SyntaxErrorTests(unittest.TestCase):
    def assertSyntaxError(self, template: str, env: dict[str, str] | None = None) -> None:
        with self.assertRaises(EnvSyntaxError):
            resolve_env(template, env or {})

    def test_unterminated_reference(self) -> None:
        self.assertSyntaxError("${A")

    def test_empty_reference_name(self) -> None:
        self.assertSyntaxError("${}")

    def test_reference_name_starting_with_digit(self) -> None:
        self.assertSyntaxError("${1A}")

    def test_reference_name_with_dash(self) -> None:
        self.assertSyntaxError("${A-B}")

    def test_single_colon_operator_not_supported(self) -> None:
        self.assertSyntaxError("${A:B}")

    def test_unterminated_fallback(self) -> None:
        self.assertSyntaxError("${A:-fallback")

    def test_unterminated_nested_fallback(self) -> None:
        self.assertSyntaxError("${A:-${B:-x}")

    def test_malformed_layered_value_raises_when_referenced(self) -> None:
        self.assertSyntaxError("${A}", {"A": "${oops"})

    def test_malformed_unreferenced_value_is_ignored(self) -> None:
        self.assertEqual(resolve_env("ok", {"A": "${oops"}).value, "ok")

    def test_syntax_error_is_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env("${", {})


class InvalidArgumentTests(unittest.TestCase):
    def test_template_must_be_str(self) -> None:
        for bad in (None, b"${A}", 1, ["${A}"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env(bad, {})  # type: ignore[arg-type]

    def test_env_must_be_mapping(self) -> None:
        for bad in (None, [("A", "1")], "A=1", 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env("x", bad)  # type: ignore[arg-type]

    def test_env_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("x", {1: "a"})  # type: ignore[dict-item]

    def test_env_key_with_unhashable_type_is_type_error(self) -> None:
        bad = {("a",): "x"}
        with self.assertRaises(TypeError):
            resolve_env("x", bad)  # type: ignore[dict-item]

    def test_env_key_must_be_valid_name(self) -> None:
        for bad in ("", "1A", "A-B", "A B", "A.B"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                resolve_env("x", {bad: "1"})

    def test_invalid_key_rejected_even_when_unreferenced(self) -> None:
        with self.assertRaises(ValueError):
            resolve_env("x", {"bad-key": "1"})

    def test_env_value_must_be_str(self) -> None:
        for bad in (None, 1, 1.5, True, ["x"], b"x"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env("x", {"A": bad})  # type: ignore[dict-item]

    def test_env_value_must_be_str_even_when_unreferenced(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("x", {"A": 5})  # type: ignore[dict-item]

    def test_huge_int_value_does_not_overflow(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("x", {"A": 10**400})  # type: ignore[dict-item]

    def test_max_depth_must_be_int(self) -> None:
        for bad in (None, 2.0, "3", True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env("x", {}, max_depth=bad)  # type: ignore[arg-type]

    def test_max_depth_must_be_positive(self) -> None:
        for bad in (0, -1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                resolve_env("x", {}, max_depth=bad)

    def test_max_expansions_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("x", {}, max_expansions=1.0)  # type: ignore[arg-type]

    def test_max_expansions_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            resolve_env("x", {}, max_expansions=0)

    def test_validation_errors_are_not_resolve_errors(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env(None, {})  # type: ignore[arg-type]


class ValidateEnvNameTests(unittest.TestCase):
    def test_valid_names_returned_unchanged(self) -> None:
        for name in ("A", "_x", "PATH_2", "lower"):
            with self.subTest(name=name):
                self.assertEqual(validate_env_name(name), name)

    def test_non_str_is_type_error(self) -> None:
        for bad in (None, 1, b"A", ("A",)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                validate_env_name(bad)

    def test_str_subclass_is_rejected(self) -> None:
        class Name(str):
            pass

        with self.assertRaises(TypeError):
            validate_env_name(Name("A"))

    def test_invalid_name_is_value_error(self) -> None:
        for bad in ("", "9A", "A-B", "\n", "é"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_env_name(bad)


class LayerTests(unittest.TestCase):
    def test_later_layer_overrides_earlier(self) -> None:
        merged = merge_env_layers([{"A": "1", "B": "1"}, {"B": "2"}])
        self.assertEqual(merged, {"A": "1", "B": "2"})

    def test_merge_returns_new_dict(self) -> None:
        layer = {"A": "1"}
        merged = merge_env_layers([layer])
        merged["A"] = "changed"
        self.assertEqual(layer, {"A": "1"})

    def test_empty_layer_list_gives_empty_mapping(self) -> None:
        self.assertEqual(merge_env_layers([]), {})

    def test_empty_layers_are_fine(self) -> None:
        self.assertEqual(merge_env_layers([{}, {}]), {})

    def test_layers_must_be_sequence(self) -> None:
        for bad in (None, {"A": "1"}, "abc", b"ab", 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                merge_env_layers(bad)  # type: ignore[arg-type]

    def test_each_layer_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            merge_env_layers([{"A": "1"}, ["A", "2"]])  # type: ignore[list-item]

    def test_none_layer_is_type_error_not_skipped(self) -> None:
        with self.assertRaises(TypeError):
            merge_env_layers([{"A": "1"}, None])  # type: ignore[list-item]

    def test_layer_values_validated(self) -> None:
        with self.assertRaises(TypeError):
            merge_env_layers([{"A": None}])  # type: ignore[dict-item]

    def test_layer_keys_validated(self) -> None:
        with self.assertRaises(ValueError):
            merge_env_layers([{"A B": "1"}])

    def test_resolve_env_layers_uses_overrides(self) -> None:
        result = resolve_env_layers(
            "${HOST}:${PORT:-80}",
            [{"HOST": "default", "PORT": "8080"}, {"HOST": "prod"}],
        )
        self.assertEqual(result.value, "prod:8080")
        self.assertEqual(result.used_keys, ("HOST", "PORT"))

    def test_resolve_env_layers_missing_key_reported(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env_layers("${X}", [{"A": "1"}, {}])
        self.assertEqual(ctx.exception.missing, ("X",))

    def test_resolve_env_layers_validates_template(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_layers(None, [{}])  # type: ignore[arg-type]

    def test_resolve_env_layers_passes_limits(self) -> None:
        with self.assertRaises(EnvLimitError):
            resolve_env_layers("${A}", [{"A": "${B}", "B": "x"}], max_depth=1)


if __name__ == "__main__":
    unittest.main()
