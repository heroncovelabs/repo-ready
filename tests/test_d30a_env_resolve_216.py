import unittest

from repo_ready.d30a_env_resolve_216 import (
    EnvCycleError,
    EnvLayer,
    EnvResolveError,
    MissingReference,
    UnresolvedVariableError,
    parse_template,
    resolve_env,
)


def resolve(*mappings, strict=True):
    layers = [EnvLayer(f"layer{i}", mapping) for i, mapping in enumerate(mappings)]
    return resolve_env(layers, strict=strict)


class TestResolveHappyPaths(unittest.TestCase):
    def test_plain_values_and_references(self) -> None:
        result = resolve({"HOST": "db", "PORT": "5432", "URL": "postgres://${HOST}:${PORT}/app"})
        self.assertEqual(dict(result.values), {"HOST": "db", "PORT": "5432", "URL": "postgres://db:5432/app"})
        self.assertEqual(result.missing, ())

    def test_later_layer_overrides_earlier(self) -> None:
        result = resolve({"HOST": "db", "URL": "${HOST}"}, {"HOST": "replica"})
        self.assertEqual(result.values["URL"], "replica")
        self.assertEqual(dict(result.sources), {"HOST": "layer1", "URL": "layer0"})

    def test_default_used_when_unset_or_empty(self) -> None:
        result = resolve({"EMPTY": "", "A": "${UNSET:-one}", "B": "${EMPTY:-two}", "C": "${A:-three}"})
        self.assertEqual(result.values["A"], "one")
        self.assertEqual(result.values["B"], "two")
        self.assertEqual(result.values["C"], "one")

    def test_empty_value_without_default_is_not_missing(self) -> None:
        result = resolve({"EMPTY": "", "A": "x${EMPTY}y"})
        self.assertEqual(result.values["A"], "xy")
        self.assertEqual(result.missing, ())

    def test_nested_defaults_are_resolved_lazily(self) -> None:
        result = resolve({"BASE": "/srv", "DIR": "${DATA_DIR:-${BASE}/data}", "LOG": "${SET:-${NOPE}}", "SET": "on"})
        self.assertEqual(result.values["DIR"], "/srv/data")
        self.assertEqual(result.values["LOG"], "on")
        self.assertEqual(result.missing, ())

    def test_dollar_escape_and_literal_braces(self) -> None:
        result = resolve({"A": "cost $$5 {x} }", "B": "$${A}"})
        self.assertEqual(result.values["A"], "cost $5 {x} }")
        self.assertEqual(result.values["B"], "${A}")

    def test_empty_default(self) -> None:
        self.assertEqual(resolve({"A": "[${UNSET:-}]"}).values["A"], "[]")

    def test_values_are_sorted_and_read_only(self) -> None:
        result = resolve({"b": "2", "A": "1", "_c": "3"})
        self.assertEqual(list(result.values), ["A", "_c", "b"])
        self.assertEqual(list(result.sources), ["A", "_c", "b"])
        with self.assertRaises(TypeError):
            result.values["A"] = "x"

    def test_is_deterministic(self) -> None:
        layers = [EnvLayer("base", {"Z": "${Y}", "Y": "${X}", "X": "x"})]
        self.assertEqual(resolve_env(layers), resolve_env(layers))

    def test_long_reference_chain(self) -> None:
        mapping = {f"V{i}": f"${{V{i + 1}}}" for i in range(200)}
        mapping["V200"] = "end"
        result = resolve(mapping)
        self.assertTrue(all(value == "end" for value in result.values.values()))


class TestEmptyInputs(unittest.TestCase):
    def test_no_layers(self) -> None:
        result = resolve_env([])
        self.assertEqual((dict(result.values), dict(result.sources), result.missing), ({}, {}, ()))

    def test_empty_layer(self) -> None:
        self.assertEqual(dict(resolve({}).values), {})

    def test_empty_template(self) -> None:
        self.assertEqual(parse_template(""), ())
        self.assertEqual(resolve({"A": ""}).values["A"], "")


class TestMissingDiagnostics(unittest.TestCase):
    def test_strict_mode_raises_with_sorted_diagnostics(self) -> None:
        with self.assertRaises(UnresolvedVariableError) as ctx:
            resolve({"B": "${ZED}${ALPHA}", "A": "${ZED}"})
        self.assertEqual(
            ctx.exception.missing,
            (MissingReference("ALPHA", "B"), MissingReference("ZED", "A"), MissingReference("ZED", "B")),
        )
        self.assertIn("ALPHA (referenced by B)", str(ctx.exception))

    def test_lenient_mode_reports_and_expands_to_empty(self) -> None:
        result = resolve({"A": "<${GONE}>", "B": "${A}${GONE}"}, strict=False)
        self.assertEqual(dict(result.values), {"A": "<>", "B": "<>"})
        self.assertEqual(result.missing, (MissingReference("GONE", "A"), MissingReference("GONE", "B")))

    def test_missing_inside_used_default_is_reported(self) -> None:
        result = resolve({"A": "${UNSET:-${ALSO_UNSET}}"}, strict=False)
        self.assertEqual(result.missing, (MissingReference("ALSO_UNSET", "A"),))

    def test_missing_error_is_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve({"A": "${B}"})


class TestCycleDetection(unittest.TestCase):
    def test_self_reference(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve({"A": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_multi_variable_cycle_reports_path(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve({"START": "${A}", "A": "${B}", "B": "${C}", "C": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "B", "C", "A"))
        self.assertIn("A -> B -> C -> A", str(ctx.exception))

    def test_cycle_through_set_variable_default(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve({"A": "${B:-x}", "B": "${A}"})

    def test_cycle_raised_even_in_lenient_mode(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve({"A": "${B}", "B": "${A}"}, strict=False)

    def test_override_breaks_cycle(self) -> None:
        result = resolve({"A": "${B}", "B": "${A}"}, {"B": "fixed"})
        self.assertEqual(dict(result.values), {"A": "fixed", "B": "fixed"})

    def test_unused_default_reference_is_not_a_cycle(self) -> None:
        self.assertEqual(resolve({"A": "${B:-${A}}", "B": "b"}).values["A"], "b")


class TestMalformedTemplates(unittest.TestCase):
    def test_rejects_malformed_templates(self) -> None:
        bad = [
            "$",
            "trailing $",
            "$HOME",
            "${",
            "${}",
            "${A",
            "${A:-default",
            "${A:-${B}",
            "${1A}",
            "${A-B}",
            "${A:=x}",
            "${A B}",
            "${A }",
            "${ A}",
            "${A:-$}",
            "${A}\n$",
        ]
        for template in bad:
            with self.subTest(template=template):
                with self.assertRaises(EnvResolveError):
                    parse_template(template)
                with self.assertRaises(EnvResolveError):
                    EnvLayer("base", {"KEY": template})

    def test_error_names_layer_and_variable(self) -> None:
        with self.assertRaises(EnvResolveError) as ctx:
            EnvLayer("prod", {"URL": "${HOST"})
        self.assertIn("'prod'", str(ctx.exception))
        self.assertIn("URL", str(ctx.exception))

    def test_overridden_malformed_value_is_still_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve({"A": "${"}, {"A": "fine"})

    def test_parse_template_rejects_non_string(self) -> None:
        for value in (None, 1, b"${A}"):
            with self.subTest(value=value), self.assertRaises(EnvResolveError):
                parse_template(value)

    def test_overly_deep_nesting_is_a_resolve_error(self) -> None:
        mapping = {f"V{i}": f"${{V{i + 1}}}" for i in range(5000)}
        mapping["V5000"] = "end"
        with self.assertRaises(EnvResolveError):
            resolve(mapping)
        with self.assertRaises(EnvResolveError):
            parse_template("${A:-" * 5000 + "}" * 5000)


class TestInvalidInputs(unittest.TestCase):
    def test_rejects_invalid_variable_names(self) -> None:
        for key in ("", "1A", "A-B", "A B", " A", "A\n", "\N{LATIN CAPITAL LETTER A WITH DIAERESIS}", 1, None):
            with self.subTest(key=key), self.assertRaises(EnvResolveError):
                EnvLayer("base", {key: "v"})

    def test_rejects_non_string_values(self) -> None:
        for value in (None, 1, True, b"x", ["x"]):
            with self.subTest(value=value), self.assertRaises(EnvResolveError):
                EnvLayer("base", {"A": value})

    def test_rejects_non_mapping_values(self) -> None:
        for values in (None, [("A", "1")], "A=1"):
            with self.subTest(values=values), self.assertRaises(EnvResolveError):
                EnvLayer("base", values)

    def test_rejects_bad_layer_names(self) -> None:
        bad = ("", " ", " base", "base ", "a\nb", "base\n", "a\tb", "a\x85b", "a\N{LINE SEPARATOR}b", "a\N{PARAGRAPH SEPARATOR}b", None, 3)
        for name in bad:
            with self.subTest(name=name), self.assertRaises(EnvResolveError):
                EnvLayer(name, {})

    def test_accepts_layer_name_with_inner_spaces(self) -> None:
        self.assertEqual(EnvLayer("local overrides", {}).name, "local overrides")

    def test_rejects_bad_layers_argument(self) -> None:
        for layers in (None, "base", {"A": "1"}, [{"A": "1"}], [EnvLayer("x", {}), None]):
            with self.subTest(layers=layers), self.assertRaises(EnvResolveError):
                resolve_env(layers)

    def test_rejects_duplicate_layer_names(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env([EnvLayer("base", {}), EnvLayer("base", {"A": "1"})])

    def test_rejects_non_bool_strict(self) -> None:
        for strict in (None, 0, 1, "yes"):
            with self.subTest(strict=strict), self.assertRaises(EnvResolveError):
                resolve_env([], strict=strict)

    def test_layer_values_are_copied(self) -> None:
        source = {"A": "1"}
        layer = EnvLayer("base", source)
        source["A"] = "changed"
        self.assertEqual(layer.values["A"], "1")


if __name__ == "__main__":
    unittest.main()
