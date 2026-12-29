import unittest
from collections.abc import Mapping

from repo_ready.d29a_env_resolve_056 import (
    DEFAULT_MAX_DEPTH,
    EnvCycleError,
    EnvMissingVariableError,
    EnvResolution,
    EnvResolveError,
    EnvTemplateSyntaxError,
    resolve_env_template,
)


class _NotAMapping:
    pass


class _BadKeyMapping(Mapping):
    """Mapping whose keys are not strings (bypasses dict's key typing)."""

    def __init__(self, items):
        self._items = items

    def __getitem__(self, key):
        return self._items[key]

    def __iter__(self):
        return iter(self._items)

    def __len__(self):
        return len(self._items)


class TestHappyPaths(unittest.TestCase):
    def test_plain_text_without_placeholders_is_returned_unchanged(self) -> None:
        result = resolve_env_template("hello world", {})
        self.assertEqual(result, EnvResolution(value="hello world", missing=()))

    def test_simple_placeholder_uses_env_value(self) -> None:
        self.assertEqual(resolve_env_template("${HOST}", {"HOST": "db"}).value, "db")

    def test_default_used_when_unset(self) -> None:
        self.assertEqual(resolve_env_template("${PORT:-5432}", {}).value, "5432")

    def test_env_value_wins_over_default(self) -> None:
        self.assertEqual(resolve_env_template("${PORT:-5432}", {"PORT": "6543"}).value, "6543")

    def test_empty_value_falls_back_to_default(self) -> None:
        self.assertEqual(resolve_env_template("${PORT:-5432}", {"PORT": ""}).value, "5432")

    def test_empty_default_resolves_to_empty_string(self) -> None:
        self.assertEqual(resolve_env_template("[${A:-}]", {}).value, "[]")

    def test_present_empty_value_without_default_is_empty_not_missing(self) -> None:
        result = resolve_env_template("[${A}]", {"A": ""})
        self.assertEqual(result.value, "[]")
        self.assertEqual(result.missing, ())

    def test_layered_env_values_are_resolved(self) -> None:
        env = {"BASE": "/srv", "DATA": "${BASE}/data", "LOG": "${DATA}/log"}
        self.assertEqual(resolve_env_template("${LOG}", env).value, "/srv/data/log")

    def test_layered_default_of_env_value(self) -> None:
        env = {"A": "${B:-fallback}"}
        self.assertEqual(resolve_env_template("${A}", env).value, "fallback")

    def test_nested_default_placeholders(self) -> None:
        env = {"REGION": "eu"}
        self.assertEqual(resolve_env_template("${X:-${Y:-${REGION}}}", env).value, "eu")

    def test_default_may_contain_colon_and_dash_text(self) -> None:
        self.assertEqual(resolve_env_template("${URL:-http://h:80/x-y}", {}).value, "http://h:80/x-y")

    def test_bare_dollar_and_lone_braces_are_literal(self) -> None:
        self.assertEqual(resolve_env_template("$HOME {x} } $", {}).value, "$HOME {x} } $")

    def test_multiple_placeholders_in_one_template(self) -> None:
        self.assertEqual(resolve_env_template("${A}:${B:-2}", {"A": "1"}).value, "1:2")

    def test_same_variable_referenced_twice(self) -> None:
        self.assertEqual(resolve_env_template("${A}-${A}", {"A": "x"}).value, "x-x")

    def test_shared_env_chain_is_resolved_consistently(self) -> None:
        env = {"A": "${B}${B}", "B": "${C}${C}", "C": "z"}
        self.assertEqual(resolve_env_template("${A}", env).value, "zzzz")

    def test_resolution_is_deterministic(self) -> None:
        env = {"A": "${B}", "B": "x"}
        self.assertEqual(resolve_env_template("${A}", env), resolve_env_template("${A}", env))


class TestMissingKeyDiagnostics(unittest.TestCase):
    def test_strict_missing_variable_raises(self) -> None:
        with self.assertRaises(EnvMissingVariableError) as ctx:
            resolve_env_template("${NOPE}", {})
        self.assertEqual(ctx.exception.names, ("NOPE",))
        self.assertIn("NOPE", str(ctx.exception))

    def test_strict_reports_all_missing_names_sorted_and_unique(self) -> None:
        with self.assertRaises(EnvMissingVariableError) as ctx:
            resolve_env_template("${Z} ${A} ${Z} ${M:-ok}", {})
        self.assertEqual(ctx.exception.names, ("A", "Z"))

    def test_missing_inside_default_is_reported(self) -> None:
        with self.assertRaises(EnvMissingVariableError) as ctx:
            resolve_env_template("${X:-${INNER}}", {})
        self.assertEqual(ctx.exception.names, ("INNER",))

    def test_missing_in_env_value_is_reported(self) -> None:
        with self.assertRaises(EnvMissingVariableError) as ctx:
            resolve_env_template("${A}", {"A": "${B}"})
        self.assertEqual(ctx.exception.names, ("B",))

    def test_non_strict_keeps_placeholder_and_reports_missing(self) -> None:
        result = resolve_env_template("a ${Q} b ${P} ${Q}", {}, strict=False)
        self.assertEqual(result.value, "a ${Q} b ${P} ${Q}")
        self.assertEqual(result.missing, ("P", "Q"))

    def test_non_strict_with_all_present_has_no_missing(self) -> None:
        result = resolve_env_template("${A}", {"A": "1"}, strict=False)
        self.assertEqual(result, EnvResolution(value="1", missing=()))

    def test_defaulted_variable_is_not_reported_missing(self) -> None:
        result = resolve_env_template("${A:-d}", {}, strict=False)
        self.assertEqual(result.missing, ())

    def test_missing_error_is_resolve_error(self) -> None:
        self.assertTrue(issubclass(EnvMissingVariableError, EnvResolveError))


class TestCycleDetection(unittest.TestCase):
    def test_direct_self_reference_raises(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env_template("${A}", {"A": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_two_variable_cycle_reports_path(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env_template("${A}", {"A": "${B}", "B": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_cycle_not_on_entry_path_reports_only_cycle(self) -> None:
        env = {"ENTRY": "${X}", "X": "${Y}", "Y": "${X}"}
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env_template("${ENTRY}", env)
        self.assertEqual(ctx.exception.cycle, ("X", "Y", "X"))

    def test_self_reference_through_default_raises(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env_template("${A:-${A}}", {})

    def test_default_referencing_unset_self_is_cycle(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env_template("${A:-x}", {"A": "${A:-x}"})

    def test_cycle_is_error_even_in_non_strict_mode(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env_template("${A}", {"A": "${A}"}, strict=False)

    def test_cycle_error_is_resolve_error(self) -> None:
        self.assertTrue(issubclass(EnvCycleError, EnvResolveError))

    def test_unused_cycle_does_not_affect_resolution(self) -> None:
        # Cycles only matter when reached; an unreferenced loop is not followed.
        self.assertEqual(resolve_env_template("ok", {"A": "${B}", "B": "${A}"}).value, "ok")


class TestSyntaxErrors(unittest.TestCase):
    def test_unclosed_placeholder_raises_with_position(self) -> None:
        with self.assertRaises(EnvTemplateSyntaxError) as ctx:
            resolve_env_template("abc ${A", {})
        self.assertEqual(ctx.exception.position, 4)
        self.assertEqual(ctx.exception.source, "template")

    def test_unterminated_default_raises(self) -> None:
        with self.assertRaises(EnvTemplateSyntaxError):
            resolve_env_template("${A:-x", {})

    def test_empty_placeholder_raises(self) -> None:
        with self.assertRaises(EnvTemplateSyntaxError):
            resolve_env_template("${}", {})

    def test_name_starting_with_digit_raises(self) -> None:
        with self.assertRaises(EnvTemplateSyntaxError):
            resolve_env_template("${1A}", {})

    def test_unsupported_operator_raises(self) -> None:
        with self.assertRaises(EnvTemplateSyntaxError):
            resolve_env_template("${A-x}", {})

    def test_malformed_env_value_names_the_variable(self) -> None:
        with self.assertRaises(EnvTemplateSyntaxError) as ctx:
            resolve_env_template("ok", {"BAD": "${"})
        self.assertIn("BAD", ctx.exception.source)

    def test_malformed_env_value_is_rejected_even_when_unused(self) -> None:
        with self.assertRaises(EnvTemplateSyntaxError):
            resolve_env_template("ok", {"UNUSED": "${oops"})

    def test_excessive_default_nesting_raises(self) -> None:
        template = "${A:-" * 40 + "x" + "}" * 40
        with self.assertRaises(EnvTemplateSyntaxError):
            resolve_env_template(template, {})

    def test_syntax_error_is_resolve_error(self) -> None:
        self.assertTrue(issubclass(EnvTemplateSyntaxError, EnvResolveError))


class TestBoundaries(unittest.TestCase):
    def test_empty_template_and_empty_env(self) -> None:
        self.assertEqual(resolve_env_template("", {}), EnvResolution(value="", missing=()))

    def test_empty_env_with_only_default(self) -> None:
        self.assertEqual(resolve_env_template("${A:-}", {}).value, "")

    def test_depth_limit_allows_chain_at_limit(self) -> None:
        # Chain A0 -> A1 -> ... -> A4 -> "end": five references, fine with max_depth=5.
        env = {f"A{i}": f"${{A{i + 1}}}" for i in range(4)}
        env["A4"] = "end"
        self.assertEqual(resolve_env_template("${A0}", env, max_depth=5).value, "end")

    def test_depth_limit_rejects_chain_over_limit(self) -> None:
        env = {f"A{i}": f"${{A{i + 1}}}" for i in range(4)}
        env["A4"] = "end"
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env_template("${A0}", env, max_depth=4)
        self.assertNotIsInstance(ctx.exception, EnvCycleError)

    def test_long_linear_chain_within_default_depth(self) -> None:
        env = {f"V{i}": f"${{V{i + 1}}}" for i in range(DEFAULT_MAX_DEPTH - 1)}
        env[f"V{DEFAULT_MAX_DEPTH - 1}"] = "bottom"
        self.assertEqual(resolve_env_template("${V0}", env).value, "bottom")

    def test_max_depth_of_one_allows_plain_values(self) -> None:
        self.assertEqual(resolve_env_template("${A}", {"A": "plain"}, max_depth=1).value, "plain")

    def test_max_depth_of_one_rejects_nested_reference(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env_template("${A}", {"A": "${B}", "B": "x"}, max_depth=1)

    def test_default_placeholder_nesting_bounded_by_depth(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env_template("${A:-${B:-${C:-x}}}", {}, max_depth=2)

    def test_unicode_values_pass_through(self) -> None:
        self.assertEqual(resolve_env_template("${A}", {"A": "héllo ✓"}).value, "héllo ✓")

    def test_default_containing_dollar_without_brace_is_literal(self) -> None:
        self.assertEqual(resolve_env_template("${A:-$5}", {}).value, "$5")


class TestInvalidInput(unittest.TestCase):
    def test_template_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template(b"${A}", {})  # type: ignore[arg-type]

    def test_template_list_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template(["${A}"], {})  # type: ignore[arg-type]

    def test_env_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template("x", [("A", "1")])  # type: ignore[arg-type]

    def test_env_none_is_rejected_not_defaulted(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template("x", None)  # type: ignore[arg-type]

    def test_env_object_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template("x", _NotAMapping())  # type: ignore[arg-type]

    def test_env_value_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template("x", {"A": 1})  # type: ignore[dict-item]

    def test_env_value_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template("x", {"A": b"1"})  # type: ignore[dict-item]

    def test_env_value_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template("x", {"A": ["1"]})  # type: ignore[dict-item]

    def test_env_value_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template("x", {"A": None})  # type: ignore[dict-item]

    def test_unused_env_value_wrong_type_still_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template("x", {"UNUSED": 0})  # type: ignore[dict-item]

    def test_env_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template("x", _BadKeyMapping({1: "a"}))  # type: ignore[dict-item]

    def test_env_key_must_be_valid_name(self) -> None:
        for bad in ("", "1A", "A-B", "A B", "A.B", "A=B"):
            with self.subTest(key=bad), self.assertRaises(ValueError):
                resolve_env_template("x", {bad: "v"})

    def test_strict_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template("x", {}, strict=1)  # type: ignore[arg-type]

    def test_strict_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template("x", {}, strict=None)  # type: ignore[arg-type]

    def test_max_depth_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template("x", {}, max_depth="3")  # type: ignore[arg-type]

    def test_max_depth_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template("x", {}, max_depth=True)  # type: ignore[arg-type]

    def test_max_depth_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template("x", {}, max_depth=3.0)  # type: ignore[arg-type]

    def test_max_depth_below_one_rejected(self) -> None:
        for bad in (0, -1):
            with self.subTest(max_depth=bad), self.assertRaises(ValueError):
                resolve_env_template("x", {}, max_depth=bad)

    def test_huge_max_depth_is_accepted(self) -> None:
        self.assertEqual(resolve_env_template("${A}", {"A": "v"}, max_depth=10**30).value, "v")

    def test_result_dataclass_validates_types(self) -> None:
        with self.assertRaises(TypeError):
            EnvResolution(value=1, missing=())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            EnvResolution(value="x", missing=["A"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            EnvResolution(value="x", missing=(1,))  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
