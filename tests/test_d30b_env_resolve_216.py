import unittest

from repo_ready.d30b_env_resolve_216 import (
    MAX_NESTING,
    CycleError,
    EnvResolveError,
    Layer,
    MissingKeyError,
    MissingReference,
    Resolution,
    resolve,
)


def resolve_values(*mappings: dict, strict: bool = True) -> dict:
    layers = [Layer(f"layer{i}", mapping) for i, mapping in enumerate(mappings)]
    return dict(resolve(layers, strict=strict).values)


class TestResolveHappyPath(unittest.TestCase):
    def test_plain_values_pass_through(self) -> None:
        self.assertEqual(resolve_values({"HOST": "localhost", "PORT": "8080"}), {"HOST": "localhost", "PORT": "8080"})

    def test_references_are_expanded(self) -> None:
        values = resolve_values({"HOST": "db", "PORT": "5432", "URL": "pg://${HOST}:${PORT}/app"})
        self.assertEqual(values["URL"], "pg://db:5432/app")

    def test_transitive_references(self) -> None:
        values = resolve_values({"A": "${B}-a", "B": "${C}-b", "C": "c"})
        self.assertEqual(values, {"A": "c-b-a", "B": "c-b", "C": "c"})

    def test_later_layers_override_and_sources_are_tracked(self) -> None:
        result = resolve(
            [
                Layer("defaults", {"HOST": "localhost", "URL": "http://${HOST}"}),
                Layer("prod.env", {"HOST": "example.org"}),
            ]
        )
        self.assertEqual(dict(result.values), {"HOST": "example.org", "URL": "http://example.org"})
        self.assertEqual(dict(result.sources), {"HOST": "prod.env", "URL": "defaults"})
        self.assertEqual(result.missing, ())

    def test_default_used_when_unset_or_empty(self) -> None:
        values = resolve_values({"EMPTY": "", "A": "${UNSET:-x}", "B": "${EMPTY:-y}", "C": "${EMPTY}"})
        self.assertEqual(values, {"A": "x", "B": "y", "C": "", "EMPTY": ""})

    def test_default_ignored_when_set(self) -> None:
        self.assertEqual(resolve_values({"A": "set", "B": "${A:-fallback}"})["B"], "set")

    def test_empty_default(self) -> None:
        self.assertEqual(resolve_values({"A": "<${UNSET:-}>"})["A"], "<>")

    def test_nested_default_references(self) -> None:
        values = resolve_values({"HOST": "h", "A": "${UNSET:-${ALSO_UNSET:-${HOST}}}"})
        self.assertEqual(values["A"], "h")

    def test_default_may_contain_colons_and_dashes(self) -> None:
        self.assertEqual(resolve_values({"A": "${UNSET:-a:-b-c}"})["A"], "a:-b-c")

    def test_dollar_escape_and_literal_braces(self) -> None:
        values = resolve_values({"A": "cost $$5 {x} }"})
        self.assertEqual(values["A"], "cost $5 {x} }")

    def test_escaped_reference_is_not_expanded(self) -> None:
        self.assertEqual(resolve_values({"A": "$${B}"})["A"], "${B}")

    def test_expanded_values_are_not_reparsed(self) -> None:
        self.assertEqual(resolve_values({"A": "$${B}", "C": "${A}"})["C"], "${B}")


class TestEdgeCases(unittest.TestCase):
    def test_no_layers(self) -> None:
        self.assertEqual(resolve([]), Resolution(values={}, sources={}, missing=()))

    def test_empty_layers(self) -> None:
        result = resolve((Layer("a", {}), Layer("b", {})))
        self.assertEqual((dict(result.values), dict(result.sources)), ({}, {}))

    def test_empty_value(self) -> None:
        self.assertEqual(resolve_values({"A": ""}), {"A": ""})

    def test_boundary_key_names(self) -> None:
        values = resolve_values({"_": "u", "a": "${_}", "Z9": "${a}"})
        self.assertEqual(values, {"Z9": "u", "_": "u", "a": "u"})

    def test_output_is_sorted_and_deterministic(self) -> None:
        layers = [Layer("base", {"Z": "${A}", "M": "m", "A": "a"})]
        first = resolve(layers)
        self.assertEqual(list(first.values), ["A", "M", "Z"])
        self.assertEqual(list(first.sources), ["A", "M", "Z"])
        self.assertEqual(first, resolve(layers))

    def test_layer_values_are_sorted_and_read_only(self) -> None:
        layer = Layer("base", {"B": "2", "A": "1"})
        self.assertEqual(list(layer.values), ["A", "B"])
        with self.assertRaises(TypeError):
            layer.values["C"] = "3"  # type: ignore[index]

    def test_layer_copies_input(self) -> None:
        source = {"A": "1"}
        layer = Layer("base", source)
        source["A"] = "changed"
        self.assertEqual(layer.values["A"], "1")

    def test_max_nesting_boundary(self) -> None:
        def nested(levels: int) -> str:
            return "${U:-" * levels + "x" + "}" * levels

        self.assertEqual(resolve_values({"A": nested(MAX_NESTING)})["A"], "x")
        with self.assertRaises(EnvResolveError):
            Layer("base", {"A": nested(MAX_NESTING + 1)})

    def test_very_long_chain_is_rejected_cleanly(self) -> None:
        chain = {f"K{i}": f"${{K{i + 1}}}" for i in range(5000)}
        chain["K5000"] = "end"
        with self.assertRaises(EnvResolveError):
            resolve([Layer("base", chain)])


class TestCycles(unittest.TestCase):
    def test_self_reference(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_values({"A": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_longer_cycle_is_reported_in_order(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_values({"OK": "fine", "C": "${A}", "A": "${B}", "B": "x${C}"})
        self.assertEqual(ctx.exception.cycle, ("A", "B", "C", "A"))
        self.assertIn("A -> B -> C -> A", str(ctx.exception))

    def test_cycle_through_default(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_values({"A": "${UNSET:-${B}}", "B": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_cycle_detected_in_non_strict_mode(self) -> None:
        with self.assertRaises(CycleError):
            resolve_values({"A": "${B}", "B": "${A}"}, strict=False)

    def test_override_can_break_cycle(self) -> None:
        values = resolve_values({"A": "${B}", "B": "${A}"}, {"B": "b"})
        self.assertEqual(values, {"A": "b", "B": "b"})

    def test_cycle_error_is_env_resolve_error(self) -> None:
        self.assertTrue(issubclass(CycleError, EnvResolveError))
        self.assertTrue(issubclass(EnvResolveError, ValueError))


class TestMissingKeys(unittest.TestCase):
    def test_strict_mode_raises_with_sorted_diagnostics(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_values({"Z": "${NOPE}", "A": "${NOPE}${ALSO}", "B": "${ALSO}"})
        self.assertEqual(
            ctx.exception.missing,
            (
                MissingReference("ALSO", "A"),
                MissingReference("ALSO", "B"),
                MissingReference("NOPE", "A"),
                MissingReference("NOPE", "Z"),
            ),
        )
        self.assertIn("NOPE (referenced by Z)", str(ctx.exception))

    def test_non_strict_mode_expands_to_empty_and_reports(self) -> None:
        result = resolve([Layer("base", {"A": "[${NOPE}]", "B": "${A}"})], strict=False)
        self.assertEqual(dict(result.values), {"A": "[]", "B": "[]"})
        self.assertEqual(result.missing, (MissingReference("NOPE", "A"),))

    def test_missing_inside_default_is_reported(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_values({"A": "${UNSET:-${GONE}}"})
        self.assertEqual(ctx.exception.missing, (MissingReference("GONE", "A"),))

    def test_names_are_case_sensitive(self) -> None:
        with self.assertRaises(MissingKeyError):
            resolve_values({"home": "x", "A": "${HOME}"})


class TestInvalidInput(unittest.TestCase):
    def test_rejects_malformed_templates(self) -> None:
        bad = [
            "$",
            "a$b",
            "$ {A}",
            "${}",
            "${:-x}",
            "${1A}",
            "${A B}",
            "${A",
            "${A:-x",
            "${A-x}",
            "${A:x}",
            "${A:=x}",
            "${A }",
            "${A:-${B}",
            "${A:-$x}",
            "x\x00y",
        ]
        for template in bad:
            with self.subTest(template=template), self.assertRaises(EnvResolveError):
                Layer("base", {"KEY": template})

    def test_rejects_invalid_keys(self) -> None:
        for key in ("", "1A", "A-B", "A B", "A\n", " A", "A.B", "é", 3, None, b"A"):
            with self.subTest(key=key), self.assertRaises(EnvResolveError):
                Layer("base", {key: "v"})

    def test_rejects_non_string_values(self) -> None:
        for value in (None, 1, True, b"v", ["v"]):
            with self.subTest(value=value), self.assertRaises(EnvResolveError):
                Layer("base", {"A": value})

    def test_rejects_invalid_layer_names(self) -> None:
        for name in ("", " ", "a b", "base\n", "a/b", None, 1):
            with self.subTest(name=name), self.assertRaises(EnvResolveError):
                Layer(name, {})

    def test_rejects_non_mapping_values(self) -> None:
        for values in (None, [("A", "1")], "A=1"):
            with self.subTest(values=values), self.assertRaises(EnvResolveError):
                Layer("base", values)

    def test_rejects_bad_layers_argument(self) -> None:
        for layers in (None, "base", b"base", {"A": "1"}, Layer("base", {}), [{"A": "1"}], [None]):
            with self.subTest(layers=layers), self.assertRaises(EnvResolveError):
                resolve(layers)

    def test_rejects_duplicate_layer_names(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve([Layer("base", {"A": "1"}), Layer("base", {"B": "2"})])

    def test_rejects_non_bool_strict(self) -> None:
        for strict in (None, 0, 1, "yes"):
            with self.subTest(strict=strict), self.assertRaises(EnvResolveError):
                resolve([], strict=strict)


if __name__ == "__main__":
    unittest.main()
