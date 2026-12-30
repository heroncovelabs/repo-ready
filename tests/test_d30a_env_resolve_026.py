import dataclasses
import unittest

from repo_ready.d30a_env_resolve_026 import (
    MAX_CHAIN_DEPTH,
    EnvCycleError,
    EnvResolveError,
    EnvTemplateError,
    Literal,
    MissingKey,
    MissingKeyError,
    Reference,
    ResolveResult,
    Template,
    parse_template,
    resolve_env,
)


class TestParseTemplate(unittest.TestCase):
    def test_plain_text_is_single_literal(self) -> None:
        self.assertEqual(parse_template("hello"), Template((Literal("hello"),)))

    def test_empty_text_has_no_nodes(self) -> None:
        self.assertEqual(parse_template(""), Template(()))

    def test_bare_reference(self) -> None:
        self.assertEqual(parse_template("${HOST}"), Template((Reference("HOST"),)))

    def test_reference_with_default(self) -> None:
        self.assertEqual(
            parse_template("${PORT:-8080}"),
            Template((Reference("PORT", Template((Literal("8080"),))),)),
        )

    def test_empty_default_is_not_none(self) -> None:
        node = parse_template("${A:-}").nodes[0]
        assert isinstance(node, Reference)
        self.assertEqual(node.default, Template(()))

    def test_mixed_literal_and_references(self) -> None:
        nodes = parse_template("http://${HOST:-localhost}:${PORT}/").nodes
        self.assertEqual(nodes[0], Literal("http://"))
        self.assertEqual(nodes[2], Literal(":"))
        self.assertEqual(nodes[4], Literal("/"))

    def test_bare_dollar_and_closing_brace_are_literal(self) -> None:
        self.assertEqual(parse_template("$5 } $"), Template((Literal("$5 } $"),)))

    def test_nested_reference_in_default(self) -> None:
        node = parse_template("${A:-x${B:-y}z}").nodes[0]
        assert isinstance(node, Reference)
        assert node.default is not None
        self.assertEqual(node.default.nodes[0], Literal("x"))
        inner = node.default.nodes[1]
        assert isinstance(inner, Reference)
        self.assertEqual(inner.name, "B")
        self.assertEqual(node.default.nodes[2], Literal("z"))

    def test_unclosed_reference_raises(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${HOST")

    def test_unclosed_default_raises(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${A:-abc")

    def test_empty_name_raises(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${}")

    def test_name_starting_with_digit_raises(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${1A}")

    def test_dash_without_colon_raises(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${A-x}")

    def test_non_string_text_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_template(b"${A}")  # type: ignore[arg-type]

    def test_none_text_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_template(None)  # type: ignore[arg-type]


class TestResultTypes(unittest.TestCase):
    def test_result_is_frozen(self) -> None:
        result = resolve_env([])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.values = ()  # type: ignore[misc]

    def test_missing_key_rejects_bad_name(self) -> None:
        with self.assertRaises(EnvTemplateError):
            MissingKey("bad-name", "OK")

    def test_missing_key_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            MissingKey(1, "OK")  # type: ignore[arg-type]

    def test_reference_rejects_wrong_default_type(self) -> None:
        with self.assertRaises(TypeError):
            Reference("A", "x")  # type: ignore[arg-type]

    def test_template_rejects_list_nodes(self) -> None:
        with self.assertRaises(TypeError):
            Template([Literal("a")])  # type: ignore[arg-type]

    def test_result_rejects_non_tuple_values(self) -> None:
        with self.assertRaises(TypeError):
            ResolveResult(values=[], missing=())  # type: ignore[arg-type]

    def test_as_dict(self) -> None:
        result = resolve_env([{"A": "1", "B": "${A}2"}])
        self.assertEqual(result.as_dict(), {"A": "1", "B": "12"})


class TestResolveHappyPaths(unittest.TestCase):
    def test_empty_layers_gives_empty_result(self) -> None:
        self.assertEqual(resolve_env([]), ResolveResult((), ()))

    def test_empty_layer_gives_empty_result(self) -> None:
        self.assertEqual(resolve_env([{}]), ResolveResult((), ()))

    def test_literal_values_pass_through(self) -> None:
        self.assertEqual(resolve_env([{"A": "plain"}]).as_dict(), {"A": "plain"})

    def test_empty_value_stays_empty(self) -> None:
        self.assertEqual(resolve_env([{"A": ""}]).as_dict(), {"A": ""})

    def test_reference_to_environ(self) -> None:
        result = resolve_env([{"URL": "http://${HOST}"}], {"HOST": "example"})
        self.assertEqual(result.as_dict(), {"URL": "http://example"})

    def test_default_used_when_name_absent(self) -> None:
        result = resolve_env([{"PORT": "${PORT_IN:-8080}"}])
        self.assertEqual(result.as_dict(), {"PORT": "8080"})
        self.assertEqual(result.missing, ())

    def test_default_ignored_when_environ_has_value(self) -> None:
        result = resolve_env([{"PORT": "${P:-8080}"}], {"P": "9000"})
        self.assertEqual(result.as_dict(), {"PORT": "9000"})

    def test_environ_empty_string_counts_as_present(self) -> None:
        result = resolve_env([{"A": "[${P:-d}]"}], {"P": ""})
        self.assertEqual(result.as_dict(), {"A": "[]"})

    def test_empty_default_resolves_to_empty(self) -> None:
        result = resolve_env([{"A": "x${B:-}y"}])
        self.assertEqual(result.as_dict(), {"A": "xy"})
        self.assertEqual(result.missing, ())

    def test_default_can_reference_other_key(self) -> None:
        result = resolve_env([{"B": "bee", "A": "${X:-${B}}"}])
        self.assertEqual(result.as_dict(), {"A": "bee", "B": "bee"})

    def test_higher_layer_overrides_lower(self) -> None:
        result = resolve_env([{"A": "low"}, {"A": "high"}])
        self.assertEqual(result.as_dict(), {"A": "high"})

    def test_layer_template_expands_against_later_layer(self) -> None:
        result = resolve_env([{"A": "${B}-base"}, {"B": "top"}])
        self.assertEqual(result.as_dict(), {"A": "top-base", "B": "top"})

    def test_tuple_of_layers_accepted(self) -> None:
        result = resolve_env(({"A": "1"}, {"B": "2"}))
        self.assertEqual(result.as_dict(), {"A": "1", "B": "2"})

    def test_environ_none_equals_empty_mapping(self) -> None:
        layers = [{"A": "${X:-d}"}]
        self.assertEqual(resolve_env(layers, None), resolve_env(layers, {}))

    def test_layers_are_not_mutated(self) -> None:
        layer = {"A": "${B:-x}"}
        environ = {"Z": "1"}
        resolve_env([layer], environ)
        self.assertEqual(layer, {"A": "${B:-x}"})
        self.assertEqual(environ, {"Z": "1"})

    def test_dollar_without_brace_is_literal(self) -> None:
        self.assertEqual(resolve_env([{"A": "cost $5"}]).as_dict(), {"A": "cost $5"})


class TestDeterminism(unittest.TestCase):
    def test_values_sorted_by_key(self) -> None:
        result = resolve_env([{"zeta": "1", "alpha": "2", "Mid": "3"}])
        self.assertEqual(
            result.values, (("Mid", "3"), ("alpha", "2"), ("zeta", "1"))
        )

    def test_missing_sorted_and_deduplicated(self) -> None:
        result = resolve_env(
            [{"B": "${Z}${Y}", "A": "${Y}${Z}${Z}"}]
        )
        self.assertEqual(
            result.missing,
            (
                MissingKey("Y", "A"),
                MissingKey("Y", "B"),
                MissingKey("Z", "A"),
                MissingKey("Z", "B"),
            ),
        )

    def test_repeated_runs_identical(self) -> None:
        layers = [{"A": "${B:-1}", "C": "${A}${D}"}, {"B": "2"}]
        self.assertEqual(resolve_env(layers, {"D": "x"}), resolve_env(layers, {"D": "x"}))

    def test_missing_order_independent_of_insertion(self) -> None:
        first = resolve_env([{"A": "${Q}", "B": "${P}"}])
        second = resolve_env([{"B": "${P}", "A": "${Q}"}])
        self.assertEqual(first.missing, second.missing)


class TestMissingKeys(unittest.TestCase):
    def test_missing_reported_with_owner(self) -> None:
        result = resolve_env([{"URL": "http://${HOST}"}])
        self.assertEqual(result.missing, (MissingKey("HOST", "URL"),))
        self.assertEqual(result.as_dict(), {"URL": "http://"})

    def test_missing_inside_default_reports_owner(self) -> None:
        result = resolve_env([{"A": "${X:-${NOPE}}"}])
        self.assertEqual(result.missing, (MissingKey("NOPE", "A"),))

    def test_missing_name_with_default_not_reported(self) -> None:
        self.assertEqual(resolve_env([{"A": "${NOPE:-x}"}]).missing, ())

    def test_strict_raises_with_all_missing(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_env([{"A": "${X}${Y}"}], strict=True)
        self.assertEqual(ctx.exception.missing, (MissingKey("X", "A"), MissingKey("Y", "A")))
        self.assertIn("X (referenced by A)", str(ctx.exception))

    def test_strict_passes_when_nothing_missing(self) -> None:
        result = resolve_env([{"A": "${X:-1}"}], strict=True)
        self.assertEqual(result.as_dict(), {"A": "1"})

    def test_missing_key_error_is_resolve_error(self) -> None:
        self.assertTrue(issubclass(MissingKeyError, EnvResolveError))
        self.assertTrue(issubclass(EnvResolveError, ValueError))


class TestCycles(unittest.TestCase):
    def test_self_reference(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([{"A": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_two_key_cycle_path(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([{"A": "${B}", "B": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_longer_cycle_path_starts_at_repeated_key(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([{"X": "pre", "A": "${B}", "B": "${C}", "C": "${B}"}])
        self.assertEqual(ctx.exception.cycle, ("B", "C", "B"))

    def test_cycle_through_default(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env([{"A": "${B:-x}", "B": "${A:-y}"}])

    def test_cycle_message_names_path(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([{"A": "${B}", "B": "${A}"}])
        self.assertIn("A -> B -> A", str(ctx.exception))

    def test_cycle_is_resolve_error(self) -> None:
        self.assertTrue(issubclass(EnvCycleError, EnvResolveError))

    def test_environ_only_name_is_not_cycle(self) -> None:
        # A name supplied only by environ is final and never expanded again.
        result = resolve_env([{"B": "${A:-fallback}"}], {"A": "env"})
        self.assertEqual(result.as_dict(), {"B": "env"})

    def test_chain_at_depth_limit_resolves(self) -> None:
        layers = [{f"K{i}": f"${{K{i + 1}}}" for i in range(MAX_CHAIN_DEPTH - 1)}]
        layers[0][f"K{MAX_CHAIN_DEPTH - 1}"] = "end"
        result = resolve_env(layers)
        self.assertEqual(result.as_dict()["K0"], "end")

    def test_chain_beyond_depth_limit_raises(self) -> None:
        count = MAX_CHAIN_DEPTH + 5
        layers = [{f"K{i}": f"${{K{i + 1}}}" for i in range(count)}]
        layers[0][f"K{count}"] = "end"
        with self.assertRaises(EnvResolveError):
            resolve_env(layers)


class TestInvalidInput(unittest.TestCase):
    def test_layers_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "1"})  # type: ignore[arg-type]

    def test_layers_reject_string(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("AB")  # type: ignore[arg-type]

    def test_layers_reject_none(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env(None)  # type: ignore[arg-type]

    def test_layer_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([["A", "1"]])  # type: ignore[list-item]

    def test_layer_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([None])  # type: ignore[list-item]

    def test_empty_layer_list_element_wrong_type_even_if_empty(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([[]])  # type: ignore[list-item]

    def test_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{1: "x"}])  # type: ignore[dict-item]

    def test_tuple_key_rejected_without_hashing_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{("A", "B"): "x"}])  # type: ignore[dict-item]

    def test_key_must_be_valid_name(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env([{"bad-key": "x"}])

    def test_empty_key_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env([{"": "x"}])

    def test_value_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": 1}])  # type: ignore[dict-item]

    def test_value_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": ["x"]}])  # type: ignore[dict-item]

    def test_value_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": None}])  # type: ignore[dict-item]

    def test_bytes_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": b"x"}])  # type: ignore[dict-item]

    def test_malformed_template_in_layer_raises(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env([{"A": "${oops"}])

    def test_environ_must_be_mapping_or_none(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([], ["A"])  # type: ignore[arg-type]

    def test_environ_values_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([], {"A": 1})  # type: ignore[dict-item]

    def test_environ_keys_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([], {2: "x"})  # type: ignore[dict-item]

    def test_environ_invalid_name_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env([], {"PATH/x": "x"})

    def test_strict_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([], None, strict=1)  # type: ignore[arg-type]

    def test_invalid_environ_checked_even_when_unused(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": "1"}], {"X": 5})  # type: ignore[dict-item]


if __name__ == "__main__":
    unittest.main()
