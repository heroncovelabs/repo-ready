import dataclasses
import unittest
from collections import OrderedDict

from repo_ready.d30a_env_resolve_226 import (
    MAX_DEPTH,
    EnvResolveError,
    MissingReference,
    Resolution,
    resolve_layers,
)


class TestHappyPath(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(resolve_layers([]), Resolution({}, (), (), ()))
        self.assertEqual(resolve_layers([{}, {}]).values, {})
        self.assertEqual(resolve_layers(({"A": ""},)).values, {"A": ""})

    def test_plain_values_and_references(self) -> None:
        result = resolve_layers([{"HOST": "db", "PORT": "5432", "URL": "pg://${HOST}:${PORT}/x"}])
        self.assertTrue(result.ok)
        self.assertEqual(result.values["URL"], "pg://db:5432/x")

    def test_later_layers_override(self) -> None:
        result = resolve_layers(
            [{"HOST": "localhost", "URL": "${HOST}"}, {"HOST": "prod"}, {"EXTRA": "1"}]
        )
        self.assertEqual(result.values, {"EXTRA": "1", "HOST": "prod", "URL": "prod"})

    def test_chained_references(self) -> None:
        result = resolve_layers([{"A": "${B}-a", "B": "${C}-b", "C": "c"}])
        self.assertEqual(result.values, {"A": "c-b-a", "B": "c-b", "C": "c"})

    def test_default_used_when_undefined_or_empty(self) -> None:
        result = resolve_layers(
            [{"EMPTY": "", "SET": "v", "X": "${NOPE:-d1}|${EMPTY:-d2}|${SET:-d3}|${EMPTY}"}]
        )
        self.assertEqual(result.values["X"], "d1|d2|v|")

    def test_empty_default(self) -> None:
        self.assertEqual(resolve_layers([{"X": "[${NOPE:-}]"}]).values["X"], "[]")

    def test_nested_default_templates(self) -> None:
        result = resolve_layers([{"B": "bee", "X": "${A:-${C:-${B}}}", "Y": "${A:-x${B}y}"}])
        self.assertEqual(result.values["X"], "bee")
        self.assertEqual(result.values["Y"], "xbeey")

    def test_default_not_evaluated_when_unneeded(self) -> None:
        result = resolve_layers([{"SET": "v", "X": "${SET:-${MISSING}}"}])
        self.assertTrue(result.ok)
        self.assertEqual(result.missing, ())

    def test_dollar_escape_and_literal_braces(self) -> None:
        result = resolve_layers([{"A": "a", "X": "$$HOME $${A} {} } ${A}$$"}])
        self.assertEqual(result.values["X"], "$HOME ${A} {} } a$")

    def test_escaped_dollar_is_not_re_expanded(self) -> None:
        result = resolve_layers([{"A": "$${B}", "B": "b", "X": "${A}"}])
        self.assertEqual(result.values["X"], "${B}")

    def test_unicode_and_newlines_in_values(self) -> None:
        result = resolve_layers([{"A": "héllo\nwörld", "X": "${A}!"}])
        self.assertEqual(result.values["X"], "héllo\nwörld!")

    def test_require_returns_copy(self) -> None:
        result = resolve_layers([{"A": "1"}])
        values = result.require()
        values["A"] = "changed"
        self.assertEqual(result.values, {"A": "1"})

    def test_result_is_frozen(self) -> None:
        result = resolve_layers([])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.cycles = ()  # type: ignore[misc]


class TestDeterminism(unittest.TestCase):
    def test_output_sorted_regardless_of_insertion_order(self) -> None:
        forward = OrderedDict([("Z", "${M1}"), ("A", "${M2}"), ("M", "m"), ("B", "${Z}")])
        backward = OrderedDict(reversed(list(forward.items())))
        first, second = resolve_layers([forward]), resolve_layers([backward])
        self.assertEqual(first, second)
        self.assertEqual(list(first.values), ["M"])
        self.assertEqual(first.unresolved, ("A", "B", "Z"))

    def test_repeated_calls_equal(self) -> None:
        layers = [{"A": "${B}", "B": "${A}", "C": "${X}"}]
        self.assertEqual(resolve_layers(layers), resolve_layers(layers))


class TestDiagnostics(unittest.TestCase):
    def test_missing_reference(self) -> None:
        result = resolve_layers([{"B": "${GONE}", "A": "${GONE}${ALSO}", "OK": "1"}])
        self.assertFalse(result.ok)
        self.assertEqual(result.values, {"OK": "1"})
        self.assertEqual(result.unresolved, ("A", "B"))
        self.assertEqual(
            result.missing,
            (MissingReference("ALSO", ("A",)), MissingReference("GONE", ("A", "B"))),
        )
        self.assertEqual(result.cycles, ())

    def test_missing_inside_used_default(self) -> None:
        result = resolve_layers([{"X": "${A:-${B}}"}])
        self.assertEqual(result.missing, (MissingReference("B", ("X",)),))
        self.assertEqual(result.unresolved, ("X",))

    def test_failure_propagates_to_dependents(self) -> None:
        result = resolve_layers([{"A": "${B}", "B": "${C:-${GONE}}", "D": "${A:-fallback}"}])
        self.assertEqual(result.unresolved, ("A", "B", "D"))
        self.assertEqual(result.missing, (MissingReference("GONE", ("B",)),))

    def test_self_reference_cycle(self) -> None:
        result = resolve_layers([{"A": "${A}"}])
        self.assertEqual(result.cycles, (("A",),))
        self.assertEqual(result.unresolved, ("A",))

    def test_self_reference_with_default_is_cycle(self) -> None:
        self.assertEqual(resolve_layers([{"A": "${A:-x}"}]).cycles, (("A",),))

    def test_cycle_canonical_rotation(self) -> None:
        result = resolve_layers([{"C": "${A}", "B": "${C}", "A": "${B}", "D": "${A}", "E": "e"}])
        self.assertEqual(result.cycles, (("A", "B", "C"),))
        self.assertEqual(result.unresolved, ("A", "B", "C", "D"))
        self.assertEqual(result.values, {"E": "e"})

    def test_multiple_cycles(self) -> None:
        result = resolve_layers([{"A": "${B}", "B": "${A}${C}", "C": "${B}", "X": "${Y}", "Y": "${X}"}])
        self.assertEqual(result.cycles, (("A", "B"), ("B", "C"), ("X", "Y")))

    def test_cycle_through_unused_default_is_ignored(self) -> None:
        result = resolve_layers([{"A": "a", "B": "${A:-${B}}"}])
        self.assertTrue(result.ok)
        self.assertEqual(result.values["B"], "a")

    def test_override_can_break_cycle(self) -> None:
        result = resolve_layers([{"A": "${B}", "B": "${A}"}, {"B": "b"}])
        self.assertEqual(result.values, {"A": "b", "B": "b"})

    def test_require_raises_with_diagnostics(self) -> None:
        result = resolve_layers([{"A": "${B}", "B": "${A}", "C": "${GONE}"}])
        with self.assertRaises(EnvResolveError) as ctx:
            result.require()
        self.assertEqual(
            str(ctx.exception),
            "unresolved environment: missing GONE (referenced by C); cycle A -> B -> A",
        )

    def test_depth_limit_boundary(self) -> None:
        def chain(length: int) -> dict[str, str]:
            layer = {f"V{i}": f"${{V{i + 1}}}" for i in range(length - 1)}
            layer[f"V{length - 1}"] = "end"
            return layer

        self.assertEqual(resolve_layers([chain(MAX_DEPTH)]).values["V0"], "end")
        with self.assertRaisesRegex(EnvResolveError, "reference chain deeper"):
            resolve_layers([chain(MAX_DEPTH + 1)])


class TestInvalidInput(unittest.TestCase):
    def assert_invalid(self, layers: object, message: str) -> None:
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_layers(layers)  # type: ignore[arg-type]
        self.assertIn(message, str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)

    def test_layers_container(self) -> None:
        for bad in (None, "A=1", b"A=1", {"A": "1"}, 42, {"A"}):
            with self.subTest(bad=bad):
                self.assert_invalid(bad, "layers must be a sequence of mappings")

    def test_layer_not_mapping(self) -> None:
        self.assert_invalid([{}, [("A", "1")]], "layer 1 must be a mapping")
        self.assert_invalid([None], "layer 0 must be a mapping")

    def test_invalid_keys(self) -> None:
        for key in ("", "1A", "A-B", "A B", "A\n", " A", "É", "A.B", 1, None):
            with self.subTest(key=key):
                self.assert_invalid([{key: "v"}], "layer 0: invalid variable name")

    def test_invalid_values(self) -> None:
        for value in (None, 1, True, b"x", ["x"]):
            with self.subTest(value=value):
                self.assert_invalid([{"A": value}], "layer 0 key A: value must be a string")
        self.assert_invalid([{"A": "a\x00b"}], "layer 0 key A: value contains NUL")

    def test_malformed_templates(self) -> None:
        cases = {
            "$": "'$' must be followed by '{' or '$' at offset 0",
            "x$A": "'$' must be followed by '{' or '$' at offset 1",
            "$ {A}": "'$' must be followed by '{' or '$'",
            "${}": "invalid variable name at offset 2",
            "${1A}": "invalid variable name",
            "${É}": "invalid variable name",
            "${A": "unterminated reference at offset 0",
            "ab${A:-x": "unterminated reference at offset 2",
            "${A:-${B}": "unterminated reference",
            "${A B}": "expected '}' or ':-' at offset 3",
            "${A-x}": "expected '}' or ':-'",
            "${A:x}": "expected '}' or ':-'",
            "${A:=x}": "expected '}' or ':-'",
            "${A\n}": "expected '}' or ':-'",
            "${A:-$}": "'$' must be followed by '{' or '$'",
            "${A:-${}}": "invalid variable name",
        }
        for value, message in cases.items():
            with self.subTest(value=value):
                self.assert_invalid([{"A": "ok"}, {"K": value}], f"layer 1 key K: {message}")

    def test_malformed_value_in_overridden_layer_rejected(self) -> None:
        self.assert_invalid([{"A": "${"}, {"A": "fine"}], "layer 0 key A: unterminated reference")

    def test_default_nesting_limit(self) -> None:
        def nested(depth: int) -> str:
            return "${X:-" * depth + "v" + "}" * depth

        self.assertEqual(resolve_layers([{"A": nested(MAX_DEPTH)}]).values["A"], "v")
        self.assert_invalid([{"A": nested(MAX_DEPTH + 1)}], "nested deeper than")

    def test_errors_do_not_leak_values(self) -> None:
        secret = "hunter2"
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_layers([{"TOKEN": secret + "${"}])
        self.assertNotIn(secret, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
