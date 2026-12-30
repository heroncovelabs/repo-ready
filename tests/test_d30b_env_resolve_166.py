import dataclasses
import unittest
from collections import OrderedDict

from repo_ready.d30b_env_resolve_166 import (
    MAX_CHAIN_DEPTH,
    MAX_NESTING_DEPTH,
    CycleError,
    EnvResolveError,
    MissingReference,
    MissingVariableError,
    Resolution,
    resolve_env,
)


def chain(length: int) -> dict[str, str]:
    """V0 -> V1 -> ... -> V{length-1} = "end", i.e. ``length`` variables resolved at once."""
    env = {f"V{i}": f"${{V{i + 1}}}" for i in range(length - 1)}
    env[f"V{length - 1}"] = "end"
    return env


class TestHappyPaths(unittest.TestCase):
    def test_plain_values(self) -> None:
        result = resolve_env([{"B": "2", "A": "1"}])
        self.assertEqual(result.values, {"A": "1", "B": "2"})
        self.assertEqual(result.missing, ())
        self.assertTrue(result.complete)

    def test_reference(self) -> None:
        result = resolve_env([{"HOME": "/home/u", "CONF": "${HOME}/.conf"}])
        self.assertEqual(result.values["CONF"], "/home/u/.conf")

    def test_transitive_references(self) -> None:
        env = {"A": "${B}-a", "B": "${C}-b", "C": "c"}
        self.assertEqual(resolve_env([env]).values, {"A": "c-b-a", "B": "c-b", "C": "c"})

    def test_multiple_references_in_one_value(self) -> None:
        env = {"HOST": "db", "PORT": "5432", "URL": "pg://${HOST}:${PORT}/${HOST}"}
        self.assertEqual(resolve_env([env]).values["URL"], "pg://db:5432/db")

    def test_later_layer_overrides(self) -> None:
        layers = [{"HOST": "localhost", "URL": "http://${HOST}"}, {"HOST": "prod"}]
        self.assertEqual(resolve_env(layers).values, {"HOST": "prod", "URL": "http://prod"})

    def test_reference_across_layers(self) -> None:
        layers = [{"BASE": "/opt"}, {"BIN": "${BASE}/bin"}, {"LIB": "${BASE}/lib"}]
        result = resolve_env(layers)
        self.assertEqual(result.values, {"BASE": "/opt", "BIN": "/opt/bin", "LIB": "/opt/lib"})

    def test_default_used_when_unset(self) -> None:
        result = resolve_env([{"PORT": "${APP_PORT:-8080}"}])
        self.assertEqual(result.values["PORT"], "8080")
        self.assertEqual(result.missing, ())

    def test_default_used_when_empty(self) -> None:
        result = resolve_env([{"APP_PORT": "", "PORT": "${APP_PORT:-8080}"}])
        self.assertEqual(result.values["PORT"], "8080")

    def test_default_used_when_reference_resolves_empty(self) -> None:
        env = {"EMPTY": "", "ALIAS": "${EMPTY}", "PORT": "${ALIAS:-1}"}
        self.assertEqual(resolve_env([env]).values["PORT"], "1")

    def test_default_ignored_when_set(self) -> None:
        result = resolve_env([{"APP_PORT": "9000", "PORT": "${APP_PORT:-8080}"}])
        self.assertEqual(result.values["PORT"], "9000")

    def test_empty_default(self) -> None:
        result = resolve_env([{"X": "[${UNSET:-}]"}])
        self.assertEqual(result.values["X"], "[]")
        self.assertEqual(result.missing, ())

    def test_nested_default(self) -> None:
        env = {"FALLBACK": "fb", "X": "${A:-${B:-${FALLBACK}}}"}
        self.assertEqual(resolve_env([env]).values["X"], "fb")

    def test_default_with_literal_text_and_reference(self) -> None:
        env = {"HOME": "/h", "X": "${CACHE:-${HOME}/.cache}"}
        self.assertEqual(resolve_env([env]).values["X"], "/h/.cache")

    def test_dollar_escape(self) -> None:
        env = {"P": "cost $$5 ${UNSET:-$$}", "Q": "$$${P}"}
        result = resolve_env([env])
        self.assertEqual(result.values, {"P": "cost $5 $", "Q": "$cost $5 $"})

    def test_escape_does_not_trigger_reference(self) -> None:
        self.assertEqual(resolve_env([{"X": "$${HOME}"}]).values["X"], "${HOME}")

    def test_top_level_closing_brace_is_literal(self) -> None:
        self.assertEqual(resolve_env([{"X": "{a}}", "Y": "${X}}"}]).values["Y"], "{a}}}")

    def test_unicode_values(self) -> None:
        env = {"NAME": "zoë", "GREETING": "héllo ${NAME} ✓"}
        self.assertEqual(resolve_env([env]).values["GREETING"], "héllo zoë ✓")

    def test_accepts_tuple_and_ordered_dict(self) -> None:
        result = resolve_env((OrderedDict([("A", "1")]),))
        self.assertEqual(result.values, {"A": "1"})


class TestEmptyAndBoundaries(unittest.TestCase):
    def test_no_layers(self) -> None:
        self.assertEqual(resolve_env([]), Resolution({}, ()))

    def test_empty_layers(self) -> None:
        self.assertEqual(resolve_env([{}, {}]).values, {})

    def test_empty_value(self) -> None:
        self.assertEqual(resolve_env([{"A": ""}]).values, {"A": ""})

    def test_override_with_empty_value(self) -> None:
        self.assertEqual(resolve_env([{"A": "1"}, {"A": ""}]).values, {"A": ""})

    def test_name_boundaries(self) -> None:
        env = {"_": "u", "a": "l", "Z9_": "z", "X": "${_}${a}${Z9_}"}
        self.assertEqual(resolve_env([env]).values["X"], "ulz")

    def test_chain_at_limit(self) -> None:
        result = resolve_env([chain(MAX_CHAIN_DEPTH)])
        self.assertEqual(result.values["V0"], "end")

    def test_chain_over_limit(self) -> None:
        with self.assertRaisesRegex(EnvResolveError, f"exceeds {MAX_CHAIN_DEPTH} variables"):
            resolve_env([chain(MAX_CHAIN_DEPTH + 1)])

    def test_nesting_at_limit(self) -> None:
        template = "${U:-" * MAX_NESTING_DEPTH + "deep" + "}" * MAX_NESTING_DEPTH
        self.assertEqual(resolve_env([{"X": template}]).values["X"], "deep")

    def test_nesting_over_limit(self) -> None:
        depth = MAX_NESTING_DEPTH + 1
        template = "${U:-" * depth + "deep" + "}" * depth
        with self.assertRaisesRegex(EnvResolveError, "nested deeper"):
            resolve_env([{"X": template}])

    def test_worst_case_chain_and_nesting_stays_within_recursion_limit(self) -> None:
        nest = MAX_NESTING_DEPTH - 1
        env = {
            f"V{i}": "${U:-" * nest + f"${{V{i + 1}}}" + "}" * nest
            for i in range(MAX_CHAIN_DEPTH - 1)
        }
        env[f"V{MAX_CHAIN_DEPTH - 1}"] = "end"
        self.assertEqual(resolve_env([env]).values["V0"], "end")


class TestMissing(unittest.TestCase):
    def test_missing_reference_expands_empty_with_diagnostic(self) -> None:
        result = resolve_env([{"URL": "http://${HOST}/"}])
        self.assertEqual(result.values["URL"], "http:///")
        self.assertEqual(result.missing, (MissingReference("URL", "HOST"),))
        self.assertFalse(result.complete)

    def test_missing_sorted_and_deduplicated(self) -> None:
        env = {"B": "${Y}${X}${Y}", "A": "${Z}", "C": "${B}"}
        result = resolve_env([env])
        self.assertEqual(
            result.missing,
            (
                MissingReference("A", "Z"),
                MissingReference("B", "X"),
                MissingReference("B", "Y"),
            ),
        )

    def test_missing_inside_taken_default(self) -> None:
        result = resolve_env([{"X": "${A:-${B}}"}])
        self.assertEqual(result.missing, (MissingReference("X", "B"),))

    def test_untaken_default_is_not_evaluated(self) -> None:
        result = resolve_env([{"A": "set", "X": "${A:-${MISSING}}"}])
        self.assertEqual(result.missing, ())

    def test_defined_empty_is_not_missing(self) -> None:
        result = resolve_env([{"E": "", "X": "${E}"}])
        self.assertEqual(result.values["X"], "")
        self.assertEqual(result.missing, ())

    def test_strict_raises_with_all_missing(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_env([{"B": "${Q}", "A": "${P}"}], strict=True)
        self.assertEqual(
            ctx.exception.missing,
            (MissingReference("A", "P"), MissingReference("B", "Q")),
        )
        self.assertEqual(str(ctx.exception), "undefined variables referenced: A -> P, B -> Q")
        self.assertIsInstance(ctx.exception, ValueError)

    def test_strict_passes_when_complete(self) -> None:
        result = resolve_env([{"A": "${B:-x}"}], strict=True)
        self.assertEqual(result.values, {"A": "x"})


class TestCycles(unittest.TestCase):
    def test_self_reference(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_env([{"A": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "A"))
        self.assertEqual(str(ctx.exception), "reference cycle: A -> A")

    def test_self_reference_in_taken_default(self) -> None:
        with self.assertRaises(CycleError):
            resolve_env([{"A": "${UNSET:-${A}}"}])

    def test_self_reference_with_default_is_still_a_cycle(self) -> None:
        with self.assertRaises(CycleError):
            resolve_env([{"PATH": "${PATH:-/bin}"}])

    def test_two_node_cycle(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_env([{"B": "${A}", "A": "${B}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_cycle_reported_from_its_entry_point(self) -> None:
        env = {"A": "${B}", "B": "${C}", "C": "${D}", "D": "${B}"}
        with self.assertRaises(CycleError) as ctx:
            resolve_env([env])
        self.assertEqual(ctx.exception.cycle, ("B", "C", "D", "B"))

    def test_cycle_across_layers(self) -> None:
        with self.assertRaises(CycleError):
            resolve_env([{"A": "${B}"}, {"B": "${A}"}])

    def test_override_breaks_cycle(self) -> None:
        result = resolve_env([{"A": "${B}", "B": "${A}"}, {"B": "b"}])
        self.assertEqual(result.values, {"A": "b", "B": "b"})

    def test_untaken_default_cycle_is_not_evaluated(self) -> None:
        result = resolve_env([{"S": "set", "A": "${S:-${A}}"}])
        self.assertEqual(result.values["A"], "set")

    def test_cycle_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            resolve_env([{"A": "${B}", "B": "${A}"}])


class TestMalformed(unittest.TestCase):
    def assert_syntax_error(self, value: str, message: str) -> None:
        with self.assertRaisesRegex(EnvResolveError, message):
            resolve_env([{"KEY": value}])

    def test_stray_dollar(self) -> None:
        for value in ("$", "a$", "$HOME", "${A}$", "$ {A}", "${A:-$}"):
            with self.subTest(value=value):
                self.assert_syntax_error(value, "stray '\\$'")

    def test_invalid_reference_names(self) -> None:
        for value in ("${}", "${1A}", "${-A}", "${ A}", "${:-x}", "${é}"):
            with self.subTest(value=value):
                self.assert_syntax_error(value, "invalid variable name")

    def test_unsupported_operators(self) -> None:
        for value in ("${A-x}", "${A:=x}", "${A:?x}", "${A:+x}", "${A }", "${A.B}", "${A:x}"):
            with self.subTest(value=value):
                self.assert_syntax_error(value, "unexpected")

    def test_unterminated(self) -> None:
        for value in ("${A", "${A:-x", "${A:-${B}", "${A:-", "${A:", "pre ${A"):
            with self.subTest(value=value):
                self.assert_syntax_error(value, "unterminated|unexpected")

    def test_unterminated_message(self) -> None:
        self.assert_syntax_error("${A:-x", "layer 0: KEY: unterminated reference to A")

    def test_error_names_layer_and_key(self) -> None:
        with self.assertRaisesRegex(EnvResolveError, r"^layer 1: B: stray"):
            resolve_env([{"A": "ok"}, {"B": "$x"}])

    def test_overridden_malformed_value_still_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env([{"A": "${"}, {"A": "fine"}])

    def test_nul_in_value(self) -> None:
        with self.assertRaisesRegex(EnvResolveError, "NUL"):
            resolve_env([{"A": "a\x00b"}])

    def test_invalid_variable_names(self) -> None:
        for key in ("", "1A", "A-B", "A B", "A\n", "\nA", "é", "A=B", "$A", "A.B"):
            with self.subTest(key=key):
                with self.assertRaisesRegex(EnvResolveError, "invalid variable name"):
                    resolve_env([{key: "x"}])

    def test_layers_type(self) -> None:
        for layers in ("A=1", b"A=1", {"A": "1"}, None, 3, {"A", "B"}):
            with self.subTest(layers=layers):
                with self.assertRaisesRegex(TypeError, "sequence of mappings"):
                    resolve_env(layers)  # type: ignore[arg-type]

    def test_layer_type(self) -> None:
        for layer in ([("A", "1")], "A=1", None):
            with self.subTest(layer=layer):
                with self.assertRaisesRegex(TypeError, "layer 1 must be a mapping"):
                    resolve_env([{}, layer])  # type: ignore[list-item]

    def test_non_string_key(self) -> None:
        for key in (1, None, b"A", ("A",)):
            with self.subTest(key=key):
                with self.assertRaisesRegex(TypeError, "variable names must be strings"):
                    resolve_env([{key: "x"}])  # type: ignore[dict-item]

    def test_non_string_value(self) -> None:
        for value in (1, None, b"x", True, ["x"]):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "value of A must be a string"):
                    resolve_env([{"A": value}])  # type: ignore[dict-item]

    def test_strict_must_be_bool(self) -> None:
        for strict in (1, "yes", None):
            with self.subTest(strict=strict):
                with self.assertRaisesRegex(TypeError, "strict must be a bool"):
                    resolve_env([], strict=strict)  # type: ignore[arg-type]


class TestDeterminismAndShape(unittest.TestCase):
    def test_values_sorted_by_name(self) -> None:
        result = resolve_env([{"c": "3", "A": "1"}, {"b": "2", "_": "0"}])
        self.assertEqual(list(result.values), ["A", "_", "b", "c"])

    def test_insertion_order_does_not_matter(self) -> None:
        env = {"A": "${B}${MISSING}", "B": "${C:-c}", "D": "${X}"}
        forward = resolve_env([env])
        backward = resolve_env([dict(reversed(list(env.items())))])
        self.assertEqual(forward, backward)
        self.assertEqual(list(forward.values), list(backward.values))

    def test_repeated_calls_equal(self) -> None:
        layers = [{"A": "${B:-1}", "B": "${Z}"}]
        self.assertEqual(resolve_env(layers), resolve_env(layers))

    def test_inputs_not_mutated(self) -> None:
        layer = {"A": "${B}", "B": "b"}
        resolve_env([layer])
        self.assertEqual(layer, {"A": "${B}", "B": "b"})

    def test_result_is_read_only(self) -> None:
        result = resolve_env([{"A": "1"}])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.missing = ()  # type: ignore[misc]
        with self.assertRaises(TypeError):
            result.values["A"] = "2"  # type: ignore[index]


if __name__ == "__main__":
    unittest.main()
