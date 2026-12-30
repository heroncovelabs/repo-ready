import unittest
from collections import OrderedDict

from repo_ready.d30b_env_resolve_196 import (
    CycleError,
    EnvResolveError,
    MissingReference,
    MissingVariableError,
    Reference,
    Resolution,
    TemplateSyntaxError,
    merge_layers,
    parse_template,
    resolve_env,
)


class TestParseTemplate(unittest.TestCase):
    def test_literals_references_and_escapes(self) -> None:
        self.assertEqual(
            parse_template("http://${HOST:-localhost}:${PORT}/$$x}"),
            ("http://", Reference("HOST", "localhost"), ":", Reference("PORT"), "/$x}"),
        )

    def test_empty_and_plain_text(self) -> None:
        self.assertEqual(parse_template(""), ())
        self.assertEqual(parse_template("plain"), ("plain",))
        self.assertEqual(parse_template("$$"), ("$",))

    def test_empty_default_is_not_none(self) -> None:
        self.assertEqual(parse_template("${A:-}"), (Reference("A", ""),))
        self.assertEqual(parse_template("${_a1}"), (Reference("_a1"),))

    def test_rejects_malformed_expressions(self) -> None:
        bad = [
            "$",
            "$A",
            "a$",
            "${",
            "${A",
            "${}",
            "${1A}",
            "${A-B}",
            "${A:=x}",
            "${A:-x$y}",
            "${A:-x{y}",
            "${ A}",
            "${A }",
            "${A\n}",
            "${A}${",
        ]
        for template in bad:
            with self.subTest(template=template), self.assertRaises(TemplateSyntaxError):
                parse_template(template)

    def test_rejects_non_string(self) -> None:
        for template in (None, 3, b"${A}"):
            with self.subTest(template=template), self.assertRaises(TypeError):
                parse_template(template)


class TestMergeLayers(unittest.TestCase):
    def test_later_layers_win_and_keys_are_sorted(self) -> None:
        values, sources = merge_layers([{"B": "1", "A": "1"}, {}, OrderedDict(B="2", C="3")])
        self.assertEqual(list(values.items()), [("A", "1"), ("B", "2"), ("C", "3")])
        self.assertEqual(list(sources.items()), [("A", 0), ("B", 2), ("C", 2)])

    def test_empty_inputs(self) -> None:
        self.assertEqual(merge_layers([]), ({}, {}))
        self.assertEqual(merge_layers(({},)), ({}, {}))

    def test_rejects_bad_layers(self) -> None:
        type_errors = [None, "A=1", {"A": "1"}, [["A", "1"]], [{1: "x"}], [{"A": 1}], [{"A": None}]]
        for layers in type_errors:
            with self.subTest(layers=layers), self.assertRaises(TypeError):
                merge_layers(layers)
        for key in ("", "1A", "A-B", "A B", "A\n", "Ä"):
            with self.subTest(key=key), self.assertRaises(EnvResolveError):
                merge_layers([{key: "x"}])


class TestResolveEnv(unittest.TestCase):
    def test_happy_path_with_layers(self) -> None:
        result = resolve_env(
            [
                {"HOST": "localhost", "PORT": "8080", "URL": "http://${HOST}:${PORT}/${PATH_PREFIX:-api}"},
                {"HOST": "example.test"},
            ]
        )
        self.assertEqual(
            result,
            Resolution(
                values={"HOST": "example.test", "PORT": "8080", "URL": "http://example.test:8080/api"},
                sources={"HOST": 1, "PORT": 0, "URL": 0},
                missing=(),
            ),
        )

    def test_chained_references_resolve_transitively(self) -> None:
        result = resolve_env([{"A": "${B}-a", "B": "${C}-b", "C": "c"}])
        self.assertEqual(result.values, {"A": "c-b-a", "B": "c-b", "C": "c"})

    def test_default_used_when_empty_or_undefined(self) -> None:
        result = resolve_env([{"EMPTY": "", "SET": "v", "X": "${EMPTY:-d1}|${UNSET:-d2}|${SET:-d3}|${UNSET:-}"}])
        self.assertEqual(result.values["X"], "d1|d2|v|")

    def test_empty_value_without_default_is_not_missing(self) -> None:
        result = resolve_env([{"EMPTY": "", "X": "[${EMPTY}]"}])
        self.assertEqual((result.values["X"], result.missing), ("[]", ()))

    def test_escaped_dollar_is_not_reexpanded(self) -> None:
        result = resolve_env([{"A": "$${B}", "B": "x", "C": "${A}"}])
        self.assertEqual(result.values, {"A": "${B}", "B": "x", "C": "${B}"})

    def test_empty_layers(self) -> None:
        self.assertEqual(resolve_env([]), Resolution(values={}, sources={}, missing=()))
        self.assertEqual(resolve_env([{}, {}]).values, {})

    def test_output_order_is_deterministic(self) -> None:
        forward = resolve_env([{"A": "${B}", "B": "1", "C": "${A}"}])
        backward = resolve_env([{"C": "${A}", "B": "1", "A": "${B}"}])
        self.assertEqual(forward, backward)
        self.assertEqual(list(backward.values), ["A", "B", "C"])

    def test_long_chain_does_not_recurse(self) -> None:
        size = 5000
        layer = {f"V{i}": f"${{V{i + 1}}}" for i in range(size)}
        layer[f"V{size}"] = "end"
        self.assertEqual(resolve_env([layer]).values["V0"], "end")

    def test_strict_missing_reports_all_sorted(self) -> None:
        with self.assertRaises(MissingVariableError) as caught:
            resolve_env([{"B": "${Y}${X}${X}", "A": "${Z}"}])
        self.assertEqual(
            caught.exception.missing,
            (MissingReference("A", "Z"), MissingReference("B", "X"), MissingReference("B", "Y")),
        )
        self.assertIn("X (referenced by B)", str(caught.exception))

    def test_non_strict_missing_expands_to_empty(self) -> None:
        result = resolve_env([{"A": "<${GONE}>", "B": "${A}"}], strict=False)
        self.assertEqual(result.values, {"A": "<>", "B": "<>"})
        self.assertEqual(result.missing, (MissingReference("A", "GONE"),))

    def test_cycle_detection(self) -> None:
        cases = [
            ({"A": "${A}"}, ("A", "A")),
            ({"A": "${B}", "B": "${A}"}, ("A", "B", "A")),
            ({"A": "${B}", "B": "${C}", "C": "${B:-x}"}, ("B", "C", "B")),
        ]
        for layer, cycle in cases:
            with self.subTest(layer=layer), self.assertRaises(CycleError) as caught:
                resolve_env([layer])
            self.assertEqual(caught.exception.cycle, cycle)
            self.assertIn(" -> ".join(cycle), str(caught.exception))

    def test_override_can_break_cycle(self) -> None:
        result = resolve_env([{"A": "${B}", "B": "${A}"}, {"B": "fixed"}])
        self.assertEqual(result.values, {"A": "fixed", "B": "fixed"})

    def test_syntax_error_names_key(self) -> None:
        with self.assertRaisesRegex(TemplateSyntaxError, r"^BAD: "):
            resolve_env([{"GOOD": "x", "BAD": "$oops"}])

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "1"})
        with self.assertRaises(TypeError):
            resolve_env([{"A": "1"}], strict="no")
        with self.assertRaises(EnvResolveError):
            resolve_env([{"bad-name": "1"}])

    def test_errors_are_value_errors(self) -> None:
        for error in (TemplateSyntaxError, CycleError, MissingVariableError):
            self.assertTrue(issubclass(error, EnvResolveError))
        self.assertTrue(issubclass(EnvResolveError, ValueError))


if __name__ == "__main__":
    unittest.main()
