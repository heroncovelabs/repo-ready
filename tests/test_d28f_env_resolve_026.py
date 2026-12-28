import dataclasses
import unittest
from collections import OrderedDict

from repo_ready.d28f_env_resolve_026 import (
    EnvCycleError,
    EnvResolution,
    EnvResolveError,
    MissingKeyError,
    MissingReference,
    Reference,
    TemplateSyntaxError,
    merge_layers,
    parse_template,
    resolve_env,
)


class TestParseTemplate(unittest.TestCase):
    def test_empty_template(self) -> None:
        self.assertEqual(parse_template(""), ())

    def test_literal_only(self) -> None:
        self.assertEqual(parse_template("plain } text"), ("plain } text",))

    def test_reference_and_default(self) -> None:
        self.assertEqual(
            parse_template("a${X}b${Y:-d}"),
            ("a", Reference("X"), "b", Reference("Y", ("d",))),
        )

    def test_empty_and_nested_default(self) -> None:
        self.assertEqual(parse_template("${X:-}"), (Reference("X", ()),))
        self.assertEqual(
            parse_template("${A:-x${B:-y}}"),
            (Reference("A", ("x", Reference("B", ("y",)))),),
        )

    def test_dollar_escapes(self) -> None:
        self.assertEqual(parse_template("$$${X}"), ("$", Reference("X")))
        self.assertEqual(parse_template("pa$word$"), ("pa$word$",))

    def test_syntax_errors(self) -> None:
        cases = {
            "${": (2, "expected variable name after '${'"),
            "${}": (2, "expected variable name after '${'"),
            "${1A}": (2, "expected variable name after '${'"),
            "${A": (3, "unterminated '${'"),
            "${A:-x": (6, "unterminated '${'"),
            "${A-x}": (3, "unexpected '-' in reference to A"),
            "${A:=x}": (3, "unexpected ':' in reference to A"),
        }
        for template, (position, reason) in cases.items():
            with self.subTest(template=template):
                with self.assertRaises(TemplateSyntaxError) as ctx:
                    parse_template(template, key="K")
                self.assertEqual((ctx.exception.position, ctx.exception.reason), (position, reason))
                self.assertEqual(ctx.exception.key, "K")
                self.assertIsInstance(ctx.exception, ValueError)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_template(None)  # type: ignore[arg-type]


class TestMergeLayers(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(merge_layers([]), {})
        self.assertEqual(merge_layers([{}, {}]), {})

    def test_later_layers_win_and_keys_sorted(self) -> None:
        merged = merge_layers([{"B": "1", "A": "1"}, OrderedDict(C="2", B="2")])
        self.assertEqual(list(merged.items()), [("A", "1"), ("B", "2"), ("C", "2")])

    def test_invalid_layers_container(self) -> None:
        for layers in ("A=1", b"A=1", {"A": "1"}, None, 3):
            with self.subTest(layers=layers):
                with self.assertRaises(TypeError):
                    merge_layers(layers)  # type: ignore[arg-type]

    def test_malformed_records(self) -> None:
        cases = [
            ([["A", "1"]], TypeError, "layer 0 must be a mapping, got list"),
            ([{}, {1: "x"}], TypeError, "layer 1: key 1 must be a string"),
            ([{"A": 1}], TypeError, "layer 0: value of A must be a string"),
            ([{"A": None}], TypeError, "layer 0: value of A must be a string"),
            ([{"": "x"}], EnvResolveError, "layer 0: invalid variable name ''"),
            ([{"9A": "x"}], EnvResolveError, "layer 0: invalid variable name '9A'"),
            ([{"A-B": "x"}], EnvResolveError, "layer 0: invalid variable name 'A-B'"),
        ]
        for layers, error, message in cases:
            with self.subTest(layers=layers):
                with self.assertRaises(error) as ctx:
                    merge_layers(layers)  # type: ignore[arg-type]
                self.assertEqual(str(ctx.exception), message)


class TestResolveEnv(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(resolve_env([]), EnvResolution({}))
        self.assertEqual(resolve_env([{}]), EnvResolution({}))
        self.assertEqual(resolve_env([{"A": ""}]).values, {"A": ""})

    def test_happy_path_across_layers(self) -> None:
        base = {"HOST": "localhost", "PORT": "5432", "URL": "db://${HOST}:${PORT}/${DB:-app}"}
        override = {"HOST": "db.internal", "USER": "admin"}
        result = resolve_env((base, override))
        self.assertTrue(result.ok)
        self.assertEqual(
            result.values,
            {
                "HOST": "db.internal",
                "PORT": "5432",
                "URL": "db://db.internal:5432/app",
                "USER": "admin",
            },
        )
        self.assertEqual(list(result.values), ["HOST", "PORT", "URL", "USER"])
        self.assertEqual(result.require(), result.values)

    def test_transitive_chain(self) -> None:
        result = resolve_env([{"A": "${B}-a", "B": "${C}-b", "C": "c"}])
        self.assertEqual(result.values, {"A": "c-b-a", "B": "c-b", "C": "c"})

    def test_default_used_when_unset_or_empty(self) -> None:
        result = resolve_env([{"EMPTY": "", "SET": "v", "A": "${EMPTY:-d}", "B": "${SET:-d}"}])
        self.assertEqual(result.values["A"], "d")
        self.assertEqual(result.values["B"], "v")
        self.assertEqual(resolve_env([{"A": "${NOPE:-}"}]).values, {"A": ""})

    def test_nested_default(self) -> None:
        result = resolve_env([{"B": "b", "A": "${X:-${Y:-${B}}}"}])
        self.assertEqual(result.values["A"], "b")

    def test_unused_default_is_not_followed(self) -> None:
        result = resolve_env([{"A": "${B:-${MISSING}}", "B": "set"}])
        self.assertTrue(result.ok)
        self.assertEqual(result.values["A"], "set")

    def test_escaped_dollar_is_not_a_reference(self) -> None:
        result = resolve_env([{"A": "$${A}", "B": "cost $5"}])
        self.assertEqual(result.values, {"A": "${A}", "B": "cost $5"})

    def test_resolved_values_are_not_re_expanded(self) -> None:
        result = resolve_env([{"A": "$${B}", "B": "x", "C": "${A}"}])
        self.assertEqual(result.values["C"], "${B}")

    def test_missing_key_diagnostics(self) -> None:
        result = resolve_env(
            [{"A": "${ZED}${YAK}", "B": "${A}", "C": "${ZED}", "D": "ok", "E": "${YAK:-${ZED}}"}]
        )
        self.assertFalse(result.ok)
        self.assertEqual(result.values, {"D": "ok"})
        self.assertEqual(result.unresolved, ("A", "B", "C", "E"))
        self.assertEqual(
            result.missing,
            (
                MissingReference("YAK", "A"),
                MissingReference("ZED", "A"),
                MissingReference("ZED", "C"),
                MissingReference("ZED", "E"),
            ),
        )
        with self.assertRaises(MissingKeyError) as ctx:
            result.require()
        self.assertEqual(ctx.exception.missing, result.missing)
        self.assertEqual(
            str(ctx.exception),
            "missing variables: YAK (referenced by A), ZED (referenced by A), "
            "ZED (referenced by C), ZED (referenced by E)",
        )

    def test_unresolved_dependency_does_not_fall_back_to_default(self) -> None:
        result = resolve_env([{"A": "${B:-fallback}", "B": "${MISSING}"}])
        self.assertEqual(result.unresolved, ("A", "B"))
        self.assertEqual(result.missing, (MissingReference("MISSING", "B"),))

    def test_self_cycle(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([{"A": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "A"))
        self.assertEqual(str(ctx.exception), "reference cycle: A -> A")

    def test_cycle_is_reported_deterministically(self) -> None:
        forward = {"OK": "x", "A": "${B}", "B": "${C:-}", "C": "${A}"}
        reverse = dict(reversed(list(forward.items())))
        for layer in (forward, reverse):
            with self.subTest(order=list(layer)):
                with self.assertRaises(EnvCycleError) as ctx:
                    resolve_env([layer])
                self.assertEqual(ctx.exception.cycle, ("A", "B", "C", "A"))

    def test_cycle_through_used_default(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([{"A": "${UNSET:-${B}}", "B": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_override_can_break_cycle(self) -> None:
        result = resolve_env([{"A": "${B}", "B": "${A}"}, {"B": "fixed"}])
        self.assertEqual(result.values, {"A": "fixed", "B": "fixed"})

    def test_syntax_error_names_key(self) -> None:
        with self.assertRaises(TemplateSyntaxError) as ctx:
            resolve_env([{"GOOD": "x", "BAD": "${oops"}])
        self.assertEqual(str(ctx.exception), "BAD: unterminated '${' at position 6")

    def test_long_chain_boundary(self) -> None:
        layer = {f"V{i}": f"${{V{i + 1}}}" for i in range(200)}
        layer["V200"] = "end"
        result = resolve_env([layer])
        self.assertEqual(set(result.values.values()), {"end"})
        self.assertEqual(len(result.values), 201)

    def test_secret_like_values_pass_through_untouched(self) -> None:
        token = "hunter2"
        result = resolve_env([{"TOKEN": token, "HEADER": "Bearer ${TOKEN}"}])
        self.assertEqual(result.values["HEADER"], "Bearer hunter2")

    def test_deterministic_and_frozen(self) -> None:
        layers = [{"B": "${A}", "A": "1", "C": "${MISSING}"}]
        first = resolve_env(layers)
        self.assertEqual(first, resolve_env([dict(reversed(list(layers[0].items())))]))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            first.missing = ()  # type: ignore[misc]

    def test_inputs_are_not_mutated(self) -> None:
        layer = {"A": "${B:-x}"}
        resolve_env([layer])
        self.assertEqual(layer, {"A": "${B:-x}"})


if __name__ == "__main__":
    unittest.main()
