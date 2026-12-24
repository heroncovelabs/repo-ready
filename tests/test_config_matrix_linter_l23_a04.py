import unittest

from repo_ready.config_linter_l23_a04 import (
    DEBUG_PRODUCTION,
    FAIL,
    OVERRIDE_UNUSED,
    REQUIRED_MISSING,
    SECRET_PLAINTEXT,
    WARN,
    LintFinding,
    lint,
)
from repo_ready.config_resolver_l23_a04 import (
    ConfigResolutionError,
    FieldSpec,
    InheritanceCycleError,
    SchemaError,
    UnresolvedVariableError,
    flatten,
    interpolate,
    resolve,
    resolve_chain,
    validate,
)

BASE = {"db": {"host": "localhost", "port": 5432}, "debug": False, "name": "app"}
ENVIRONMENTS = {
    "staging": {"db": {"host": "stg.internal"}},
    "prod": {"debug": True, "db": {"port": 5433}},
}
EXTENDS = {"staging": None, "prod": "staging"}


class TestInheritanceChain(unittest.TestCase):
    def test_chain_is_root_first(self) -> None:
        chain = resolve_chain({"base": {}, "staging": {}, "prod": {}}, {"staging": "base", "prod": "staging", "base": None}, "prod")
        self.assertEqual(chain, ("base", "staging", "prod"))

    def test_single_environment_chain(self) -> None:
        self.assertEqual(resolve_chain({"dev": {}}, {"dev": None}, "dev"), ("dev",))

    def test_cycle_is_detected_with_path(self) -> None:
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_chain({"a": {}, "b": {}}, {"a": "b", "b": "a"}, "a")
        self.assertEqual(str(ctx.exception), "inheritance cycle: a -> b -> a")

    def test_self_cycle(self) -> None:
        with self.assertRaises(InheritanceCycleError):
            resolve_chain({"a": {}}, {"a": "a"}, "a")

    def test_unknown_environment_and_parent(self) -> None:
        with self.assertRaises(ConfigResolutionError):
            resolve_chain({"a": {}}, {}, "missing")
        with self.assertRaises(ConfigResolutionError):
            resolve_chain({"a": {}}, {"a": "ghost"}, "a")


class TestDeepMergeAndProvenance(unittest.TestCase):
    def test_deep_merge_with_provenance(self) -> None:
        result = resolve(BASE, ENVIRONMENTS, EXTENDS, "prod")
        self.assertEqual(result.chain, ("staging", "prod"))
        self.assertEqual(
            result.values,
            {"db.host": "stg.internal", "db.port": 5433, "debug": True, "name": "app"},
        )
        self.assertEqual(
            result.provenance,
            {"db.host": "staging", "db.port": "prod", "debug": "prod", "name": "base"},
        )
        self.assertEqual(result.get("db.port"), 5433)

    def test_base_only_provenance(self) -> None:
        result = resolve(BASE, {"dev": {}}, {"dev": None}, "dev")
        self.assertEqual(set(result.provenance.values()), {"base"})

    def test_override_layer_is_applied_last(self) -> None:
        result = resolve(BASE, ENVIRONMENTS, EXTENDS, "prod", override={"name": "custom", "debug": False})
        self.assertEqual(result.get("name"), "custom")
        self.assertIs(result.get("debug"), False)
        self.assertEqual(result.provenance["name"], "override")
        self.assertEqual(result.provenance["debug"], "override")
        self.assertEqual(result.provenance["db.host"], "staging")

    def test_lists_replace_rather_than_merge(self) -> None:
        result = resolve({"hosts": [1, 2]}, {"e": {"hosts": [3]}}, {"e": None}, "e")
        self.assertEqual(result.get("hosts"), [3])
        self.assertEqual(result.provenance, {"hosts": "e"})

    def test_flatten_rejects_dotted_keys(self) -> None:
        with self.assertRaises(ConfigResolutionError):
            flatten({"a.b": 1})

    def test_base_not_mutated(self) -> None:
        base = {"db": {"host": "x"}}
        resolve(base, {"e": {"db": {"host": "y"}}}, {"e": None}, "e")
        self.assertEqual(base, {"db": {"host": "x"}})


class TestInterpolation(unittest.TestCase):
    def test_placeholder_is_replaced(self) -> None:
        self.assertEqual(interpolate("https://${HOST}/x", {"HOST": "h"}), "https://h/x")

    def test_non_string_unchanged(self) -> None:
        self.assertEqual(interpolate(5, {}), 5)

    def test_unresolved_variable_fails_closed(self) -> None:
        with self.assertRaises(UnresolvedVariableError) as ctx:
            resolve({"url": "http://${MISSING}"}, {"e": {}}, {"e": None}, "e", variables={})
        self.assertIn("${MISSING}", str(ctx.exception))
        self.assertIn("'url'", str(ctx.exception))

    def test_resolve_interpolates_values(self) -> None:
        result = resolve({"url": "http://${HOST}"}, {"e": {}}, {"e": None}, "e", variables={"HOST": "a"})
        self.assertEqual(result.get("url"), "http://a")


class TestSchema(unittest.TestCase):
    def test_valid_values_pass(self) -> None:
        schema = {
            "name": FieldSpec("str", required=True),
            "port": FieldSpec("int", minimum=1, maximum=65535),
            "ratio": FieldSpec("float"),
            "debug": FieldSpec("bool"),
            "mode": FieldSpec("enum", choices=("a", "b")),
            "level": FieldSpec("range", minimum=0, maximum=10),
        }
        validate({"name": "x", "port": 80, "ratio": 0.5, "debug": False, "mode": "a", "level": 10}, schema)

    def test_errors_are_sorted_by_path(self) -> None:
        schema = {"b": FieldSpec("int"), "a": FieldSpec("str", required=True)}
        with self.assertRaises(SchemaError) as ctx:
            validate({"b": "x"}, schema)
        self.assertEqual(
            str(ctx.exception),
            "a: required key is missing; b: expected int, got str",
        )

    def test_range_and_enum_boundaries(self) -> None:
        with self.assertRaises(SchemaError):
            validate({"level": 11}, {"level": FieldSpec("range", minimum=0, maximum=10)})
        with self.assertRaises(SchemaError):
            validate({"mode": "c"}, {"mode": FieldSpec("enum", choices=("a", "b"))})

    def test_bool_is_not_int(self) -> None:
        with self.assertRaises(SchemaError):
            validate({"port": True}, {"port": FieldSpec("int")})

    def test_invalid_field_specs(self) -> None:
        with self.assertRaises(SchemaError):
            FieldSpec("nope")
        with self.assertRaises(SchemaError):
            FieldSpec("enum")
        with self.assertRaises(SchemaError):
            FieldSpec("range")
        with self.assertRaises(SchemaError):
            FieldSpec("range", minimum=5, maximum=1)


class TestLinter(unittest.TestCase):
    def test_secret_plaintext_flagged_placeholder_not(self) -> None:
        findings = lint(
            {"db.password": "hunter2", "api.token": "${API_TOKEN}", "empty.secret": ""},
            {"db.password": "prod", "api.token": "prod", "empty.secret": "base"},
            "staging",
        )
        self.assertEqual(
            findings,
            (LintFinding(SECRET_PLAINTEXT, FAIL, "db.password", "prod", "secret-like key holds a plaintext value"),),
        )

    def test_debug_flag_in_production(self) -> None:
        findings = lint({"debug": True, "app.debug": "yes"}, {"debug": "prod", "app.debug": "base"}, "production")
        self.assertEqual([f.rule for f in findings], [DEBUG_PRODUCTION, DEBUG_PRODUCTION])
        self.assertEqual([f.key_path for f in findings], ["app.debug", "debug"])
        self.assertEqual({f.severity for f in findings}, {FAIL})

    def test_debug_flag_ignored_outside_production(self) -> None:
        self.assertEqual(lint({"debug": True}, {"debug": "dev"}, "staging"), ())
        self.assertEqual(lint({"debug": False}, {"debug": "prod"}, "prod"), ())

    def test_missing_required_key(self) -> None:
        findings = lint(
            {"db.port": 5},
            {"db.port": "base"},
            "dev",
            schema={"db.host": FieldSpec("str", required=True), "db.port": FieldSpec("int", required=True)},
        )
        self.assertEqual(
            findings,
            (LintFinding(REQUIRED_MISSING, FAIL, "db.host", "none", "required key is missing"),),
        )

    def test_unused_override_key(self) -> None:
        findings = lint(
            {"a": 1, "b": 2},
            {"a": "base", "b": "override"},
            "dev",
            override={"b": 2, "z": 3},
            lower_layer_keys=("a", "b"),
        )
        self.assertEqual(
            findings,
            (LintFinding(OVERRIDE_UNUSED, WARN, "z", "override", "override key is not used by any layer"),),
        )

    def test_findings_sorted_by_key_path(self) -> None:
        findings = lint(
            {"z.password": "p", "a.password": "q"},
            {"z.password": "base", "a.password": "base"},
            "dev",
        )
        self.assertEqual([f.key_path for f in findings], ["a.password", "z.password"])

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            lint({}, {}, "")
        with self.assertRaises(ValueError):
            LintFinding(SECRET_PLAINTEXT, "INFO", "a", "base", "m")
        with self.assertRaises(ValueError):
            LintFinding("unknown.rule", WARN, "a", "base", "m")


if __name__ == "__main__":
    unittest.main()
