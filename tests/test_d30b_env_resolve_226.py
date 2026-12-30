import unittest

from repo_ready.d30b_env_resolve_226 import (
    MAX_DEPTH,
    MAX_LENGTH,
    EnvCycleError,
    EnvResolveError,
    MissingKey,
    TemplateSyntaxError,
    resolve_layers,
    resolve_template,
)


def chain(length: int, prefix: str = "V") -> dict[str, str]:
    """Variables forming ``length`` successive references."""
    layer = {f"{prefix}{i:03}": f"${{{prefix}{i + 1:03}}}" for i in range(length)}
    layer[f"{prefix}{length:03}"] = "end"
    return layer


class TestResolution(unittest.TestCase):
    def test_layers_override_and_sort(self) -> None:
        result = resolve_layers([{"B": "${A}/b", "A": "low"}, {"A": "high"}])
        self.assertEqual(list(result.values.items()), [("A", "high"), ("B", "high/b")])
        self.assertTrue(result.ok)

    def test_empty_inputs(self) -> None:
        for layers in ([], (), [{}]):
            self.assertEqual(dict(resolve_layers(layers).values), {})
        self.assertEqual(resolve_template("", []).text, "")

    def test_override_between_empty_and_filled(self) -> None:
        self.assertEqual(resolve_template("${A:-d}", [{"A": ""}, {"A": "x"}]).text, "x")
        self.assertEqual(resolve_template("${A:-d}", [{"A": "x"}, {"A": ""}]).text, "d")

    def test_overridden_value_leaves_no_diagnostics(self) -> None:
        result = resolve_layers([{"A": "${GONE}${A}"}, {"A": "ok"}])
        self.assertEqual(result.missing, ())

    def test_defaults_escapes_and_literals(self) -> None:
        cases = {
            "${X:-}": "",
            "${X:-${Y:-z}}!": "z!",
            "$${X}": "${X}",
            "$$$$": "$$",
            "{a}": "{a}",
            "${X:-a:-b}": "a:-b",
        }
        for template, expected in cases.items():
            self.assertEqual(resolve_template(template, []).text, expected, template)

    def test_resolved_text_is_not_expanded_again(self) -> None:
        self.assertEqual(resolve_template("${A}", [{"A": "$${B}"}]).text, "${B}")

    def test_missing_diagnostics_sorted_and_unique(self) -> None:
        result = resolve_layers([{"B": "${Z}${M}${M}", "A": "${Z}"}])
        self.assertEqual(
            result.missing,
            (MissingKey("M", "B"), MissingKey("Z", "A"), MissingKey("Z", "B")),
        )
        self.assertFalse(result.ok)
        self.assertEqual(result.values["B"], "")

    def test_missing_only_in_evaluated_defaults(self) -> None:
        self.assertEqual(resolve_template("${A:-${NO}}", [{"A": "x"}]).missing, ())
        self.assertEqual(resolve_template("${A:-${NO}}", []).missing, (MissingKey("NO", ""),))


class TestCycles(unittest.TestCase):
    def test_cycles(self) -> None:
        for layer, cycle in (
            ({"A": "${A}"}, ("A", "A")),
            ({"A": "${B}", "B": "${C}", "C": "${A}"}, ("A", "B", "C", "A")),
            ({"A": "${B:-x}", "B": "${A:-y}"}, ("A", "B", "A")),
            ({"A": "${NO:-${A}}"}, ("A", "A")),
        ):
            with self.assertRaises(EnvCycleError) as ctx:
                resolve_layers([layer])
            self.assertEqual(ctx.exception.cycle, cycle)

    def test_unused_default_and_shared_reference_are_not_cycles(self) -> None:
        result = resolve_layers([{"A": "${B:-${A}}${B}", "B": "b"}])
        self.assertEqual(result.values["A"], "bb")

    def test_template_ignores_unreachable_cycle(self) -> None:
        self.assertEqual(resolve_template("ok", [{"A": "${A}"}]).text, "ok")


class TestInvalidInput(unittest.TestCase):
    def test_malformed_templates(self) -> None:
        bad = ["$", "a$", "$A", "${", "${}", "${1A}", "${A", "${A:-x", "${A-x}", "${A:?x}",
               "${A:=x}", "${A }", "${ A}", "${A:-$B}", "${{ A }}", "${É}"]
        for template in bad:
            with self.subTest(template=template):
                with self.assertRaises(TemplateSyntaxError):
                    resolve_template(template, [])
                with self.assertRaises(TemplateSyntaxError):
                    resolve_layers([{"K": template}, {"K": "overridden"}])

    def test_malformed_records(self) -> None:
        bad: list[object] = [
            None, {}, "A=1", [None], [[("A", "1")]], [{1: "x"}], [{"": "x"}],
            [{"1A": "x"}], [{"A-B": "x"}], [{"A\n": "x"}], [{"A": None}],
            [{"A": 1}], [{"A": "\0"}],
        ]
        for layers in bad:
            with self.subTest(layers=layers), self.assertRaises(EnvResolveError):
                resolve_layers(layers)  # type: ignore[arg-type]
        with self.assertRaises(EnvResolveError):
            resolve_template(None, [])  # type: ignore[arg-type]

    def test_errors_do_not_leak_values(self) -> None:
        with self.assertRaises(TemplateSyntaxError) as ctx:
            resolve_layers([{"A": "hunter2$"}])
        self.assertNotIn("hunter2", str(ctx.exception))


class TestLimits(unittest.TestCase):
    def test_length(self) -> None:
        full = "x" * MAX_LENGTH
        self.assertEqual(resolve_template("${A}", [{"A": full}]).text, full)
        for template, layers in (
            (full + "x", []),
            ("${A}x", [{"A": full}]),
            ("", [{"A": full + "x"}]),
        ):
            with self.assertRaises(EnvResolveError):
                resolve_template(template, layers)

    def test_reference_depth_is_independent_of_names(self) -> None:
        resolve_layers([chain(MAX_DEPTH)])
        too_deep = chain(MAX_DEPTH + 1)
        # Reversed names make the shallow end of the chain resolve first.
        reverse = {f"R{i:03}": f"${{R{i - 1:03}}}" for i in range(1, MAX_DEPTH + 2)}
        reverse["R000"] = "end"
        for layer in (too_deep, reverse, chain(5000)):
            with self.assertRaises(EnvResolveError):
                resolve_layers([layer])

    def test_default_nesting_depth(self) -> None:
        def nested(levels: int) -> str:
            return "${A:-" * levels + "z" + "}" * levels

        self.assertEqual(resolve_template(nested(MAX_DEPTH), []).text, "z")
        with self.assertRaises(EnvResolveError):
            resolve_template(nested(MAX_DEPTH + 1), [])


if __name__ == "__main__":
    unittest.main()
