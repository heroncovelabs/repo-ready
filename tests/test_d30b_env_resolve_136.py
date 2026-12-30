import unittest

from repo_ready.d30b_env_resolve_136 import (
    MAX_DEPTH,
    EnvCycleError,
    EnvMissingKeyError,
    EnvResolveError,
    Reference,
    is_valid_name,
    parse_template,
    resolve_env,
    resolve_text,
)


class TestParseTemplate(unittest.TestCase):
    def test_empty_string_gives_empty_tuple(self) -> None:
        self.assertEqual(parse_template(""), ())

    def test_plain_text_is_single_literal(self) -> None:
        self.assertEqual(parse_template("hello"), ("hello",))

    def test_bare_reference(self) -> None:
        self.assertEqual(parse_template("${HOST}"), (Reference("HOST", None),))

    def test_reference_with_default(self) -> None:
        self.assertEqual(parse_template("${PORT:-8080}"), (Reference("PORT", "8080"),))

    def test_empty_default_is_kept(self) -> None:
        self.assertEqual(parse_template("${A:-}"), (Reference("A", ""),))

    def test_default_may_contain_colon_and_dash(self) -> None:
        self.assertEqual(parse_template("${A:-x:-y}"), (Reference("A", "x:-y"),))

    def test_mixed_literal_and_references(self) -> None:
        self.assertEqual(
            parse_template("http://${HOST:-localhost}:${PORT}/x"),
            ("http://", Reference("HOST", "localhost"), ":", Reference("PORT", None), "/x"),
        )

    def test_lone_dollar_is_literal(self) -> None:
        self.assertEqual(parse_template("cost $5 $"), ("cost $5 $",))

    def test_unclosed_reference_raises(self) -> None:
        with self.assertRaises(EnvResolveError):
            parse_template("abc ${HOST")

    def test_empty_reference_name_raises(self) -> None:
        with self.assertRaises(EnvResolveError):
            parse_template("${}")

    def test_default_only_reference_raises(self) -> None:
        with self.assertRaises(EnvResolveError):
            parse_template("${:-x}")

    def test_invalid_name_characters_raise(self) -> None:
        for bad in ("${1A}", "${A-B}", "${A B}", "${A.B}", "${A\n}"):
            with self.subTest(bad=bad):
                with self.assertRaises(EnvResolveError):
                    parse_template(bad)

    def test_trailing_newline_in_name_is_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            parse_template("${NAME\n}")

    def test_non_string_template_is_type_error(self) -> None:
        for bad in (None, 1, b"${A}", ["${A}"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    parse_template(bad)


class TestIsValidName(unittest.TestCase):
    def test_accepts_shell_names(self) -> None:
        self.assertTrue(is_valid_name("PATH"))
        self.assertTrue(is_valid_name("_x9"))

    def test_rejects_bad_shapes_and_types(self) -> None:
        for bad in ("", "9A", "A\n", "a-b", None, 3, b"A"):
            with self.subTest(bad=bad):
                self.assertFalse(is_valid_name(bad))


class TestResolveEnvHappyPath(unittest.TestCase):
    def test_no_layers_gives_empty_dict(self) -> None:
        self.assertEqual(resolve_env([]), {})

    def test_empty_layer_gives_empty_dict(self) -> None:
        self.assertEqual(resolve_env([{}]), {})

    def test_literal_values_pass_through(self) -> None:
        self.assertEqual(resolve_env([{"A": "1", "B": ""}]), {"A": "1", "B": ""})

    def test_output_is_sorted_by_name(self) -> None:
        result = resolve_env([{"ZED": "1", "ALPHA": "2", "MID": "3"}])
        self.assertEqual(list(result), ["ALPHA", "MID", "ZED"])

    def test_reference_to_other_key(self) -> None:
        self.assertEqual(
            resolve_env([{"HOST": "example.org", "URL": "https://${HOST}/api"}]),
            {"HOST": "example.org", "URL": "https://example.org/api"},
        )

    def test_default_used_when_key_missing(self) -> None:
        self.assertEqual(resolve_env([{"URL": "${PORT:-8080}"}]), {"URL": "8080"})

    def test_default_used_when_key_resolves_empty(self) -> None:
        self.assertEqual(
            resolve_env([{"A": "", "B": "${A:-fallback}"}]),
            {"A": "", "B": "fallback"},
        )

    def test_empty_key_with_no_default_stays_empty(self) -> None:
        self.assertEqual(resolve_env([{"A": "", "B": "[${A}]"}]), {"A": "", "B": "[]"})

    def test_empty_default_is_valid(self) -> None:
        self.assertEqual(resolve_env([{"A": "x${MISSING:-}y"}]), {"A": "xy"})

    def test_layers_higher_priority_wins(self) -> None:
        result = resolve_env([{"A": "top"}, {"A": "bottom", "B": "b"}])
        self.assertEqual(result, {"A": "top", "B": "b"})

    def test_reference_sees_merged_layers(self) -> None:
        result = resolve_env([{"URL": "${HOST}"}, {"HOST": "low"}])
        self.assertEqual(result, {"HOST": "low", "URL": "low"})

    def test_chained_references_resolve(self) -> None:
        result = resolve_env([{"A": "${B}", "B": "${C}", "C": "end"}])
        self.assertEqual(result, {"A": "end", "B": "end", "C": "end"})

    def test_shared_dependency_resolved_once_for_several_users(self) -> None:
        result = resolve_env([{"X": "${BASE}1", "Y": "${BASE}2", "BASE": "b"}])
        self.assertEqual(result, {"BASE": "b", "X": "b1", "Y": "b2"})

    def test_self_reference_with_default_is_still_a_cycle(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env([{"A": "${A:-x}"}])

    def test_default_on_undefined_key_is_not_a_cycle(self) -> None:
        self.assertEqual(resolve_env([{"A": "${B:-x}"}]), {"A": "x"})

    def test_deterministic_across_calls(self) -> None:
        layers = [{"B": "${A}", "A": "1", "C": "${B}${A}"}]
        self.assertEqual(resolve_env(layers), resolve_env(layers))


class TestResolveEnvErrors(unittest.TestCase):
    def test_missing_key_raises_with_diagnostics(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env([{"URL": "${HOST}"}])
        self.assertEqual(ctx.exception.key, "HOST")
        self.assertEqual(ctx.exception.chain, ("URL",))
        self.assertIn("HOST", str(ctx.exception))
        self.assertIn("URL -> HOST", str(ctx.exception))

    def test_missing_key_chain_is_full_path(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env([{"A": "${B}", "B": "${C}"}])
        self.assertEqual(ctx.exception.key, "C")
        self.assertEqual(ctx.exception.chain, ("A", "B"))

    def test_missing_key_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(EnvMissingKeyError, EnvResolveError))
        self.assertTrue(issubclass(EnvResolveError, ValueError))

    def test_error_does_not_leak_values(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env([{"SECRET_NAME": "hunter2-${MISSING}"}])
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_direct_cycle_raises(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([{"A": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_indirect_cycle_reports_loop_only(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([{"Z": "${X}", "X": "${Y}", "Y": "${X}"}])
        self.assertEqual(ctx.exception.cycle, ("X", "Y", "X"))

    def test_cycle_error_is_resolve_error(self) -> None:
        self.assertTrue(issubclass(EnvCycleError, EnvResolveError))

    def test_cycle_with_default_still_raises(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env([{"A": "${B:-x}", "B": "${A:-y}"}])

    def test_depth_limit_raises_resolve_error(self) -> None:
        n = MAX_DEPTH + 5
        layer = {f"K{i:04d}": f"${{K{i + 1:04d}}}" for i in range(n)}
        layer[f"K{n:04d}"] = "end"
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env([layer])
        self.assertNotIsInstance(ctx.exception, EnvCycleError)

    def test_depth_exactly_at_limit_is_allowed(self) -> None:
        n = MAX_DEPTH - 1
        layer = {f"K{i:04d}": f"${{K{i + 1:04d}}}" for i in range(n)}
        layer[f"K{n:04d}"] = "end"
        self.assertEqual(resolve_env([layer])["K0000"], "end")

    def test_malformed_template_in_layer_raises(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env([{"A": "${B"}])

    def test_invalid_layer_key_raises(self) -> None:
        for bad in ("1A", "a-b", "", "A\n"):
            with self.subTest(bad=bad):
                with self.assertRaises(EnvResolveError):
                    resolve_env([{bad: "x"}])

    def test_non_string_layer_key_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{1: "x"}])

    def test_non_string_layer_value_is_type_error(self) -> None:
        for bad in (None, 1, ["x"], b"x", True):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    resolve_env([{"A": bad}])

    def test_layers_must_be_sequence(self) -> None:
        for bad in (None, {"A": "x"}, "A", b"A", 3):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    resolve_env(bad)

    def test_layer_must_be_mapping(self) -> None:
        for bad in (None, ["A"], "A=1", ("A", "1"), 0):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    resolve_env([bad])

    def test_tuple_of_layers_is_accepted(self) -> None:
        self.assertEqual(resolve_env(({"A": "1"},)), {"A": "1"})


class TestResolveText(unittest.TestCase):
    def test_substitutes_known_values(self) -> None:
        self.assertEqual(resolve_text("${A}-${B}", {"A": "1", "B": "2"}), "1-2")

    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(resolve_text("no refs", {}), "no refs")

    def test_empty_text_gives_empty(self) -> None:
        self.assertEqual(resolve_text("", {"A": "1"}), "")

    def test_default_used_for_missing_or_empty(self) -> None:
        self.assertEqual(resolve_text("${A:-d}", {}), "d")
        self.assertEqual(resolve_text("${A:-d}", {"A": ""}), "d")

    def test_missing_without_default_raises(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_text("x${A}", {})
        self.assertEqual(ctx.exception.key, "A")
        self.assertEqual(ctx.exception.chain, ())

    def test_values_are_not_recursively_expanded(self) -> None:
        self.assertEqual(resolve_text("${A}", {"A": "${B}", "B": "x"}), "${B}")

    def test_invalid_values_mapping_raises(self) -> None:
        with self.assertRaises(TypeError):
            resolve_text("x", None)
        with self.assertRaises(TypeError):
            resolve_text("x", {"A": 1})
        with self.assertRaises(EnvResolveError):
            resolve_text("x", {"bad-name": "1"})

    def test_non_string_text_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_text(None, {})


if __name__ == "__main__":
    unittest.main()
