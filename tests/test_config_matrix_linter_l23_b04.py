import dataclasses
import unittest

from repo_ready.config_linter_l23_b04 import (
    ERROR,
    MISSING_REQUIRED,
    PRODUCTION_DEBUG,
    SECRET_PLAINTEXT,
    UNUSED_OVERRIDE,
    WARNING,
    Finding,
    is_production,
    lint_config,
    render_findings,
)
from repo_ready.config_resolver_l23_b04 import (
    FieldSpec,
    InheritanceCycleError,
    Layer,
    SchemaIssue,
    UnknownLayerError,
    UnresolvedVariableError,
    flatten,
    interpolate,
    resolve_chain,
    resolve_config,
    resolve_environment,
    validate_schema,
)


def _layers():
    return [
        Layer("base", {"app": {"name": "svc", "port": 8000}, "db": {"host": "localhost", "pool": {"size": 5}}}),
        Layer("prod", {"db": {"host": "db.prod", "pool": {"size": 20}}}, extends="base"),
        Layer("prod-override", {"app": {"port": 9000}}, extends="prod"),
    ]


class TestInheritance(unittest.TestCase):
    def test_chain_is_root_first(self) -> None:
        chain = resolve_chain(_layers(), "prod-override")
        self.assertEqual([l.name for l in chain], ["base", "prod", "prod-override"])

    def test_deep_merge(self) -> None:
        resolved = resolve_config(_layers(), "prod-override")
        self.assertEqual(
            resolved.values,
            {"app": {"name": "svc", "port": 9000}, "db": {"host": "db.prod", "pool": {"size": 20}}},
        )
        self.assertEqual(resolved.chain, ("base", "prod", "prod-override"))

    def test_provenance_per_leaf(self) -> None:
        resolved = resolve_config(_layers(), "prod-override")
        self.assertEqual(
            dict(resolved.provenance),
            {"app.name": "base", "app.port": "prod-override", "db.host": "prod", "db.pool.size": "prod"},
        )
        self.assertEqual(list(resolved.provenance), sorted(resolved.provenance))
        self.assertEqual(resolved.layer_of("db.pool.size"), "prod")
        self.assertIsNone(resolved.layer_of("db.pool"))

    def test_scalar_replaces_subtree_and_clears_provenance(self) -> None:
        layers = [Layer("base", {"db": {"host": "h", "port": 1}}), Layer("env", {"db": "sqlite://"}, extends="base")]
        resolved = resolve_config(layers, "env")
        self.assertEqual(resolved.values, {"db": "sqlite://"})
        self.assertEqual(dict(resolved.provenance), {"db": "env"})

    def test_subtree_replaces_scalar(self) -> None:
        layers = [Layer("base", {"db": "x"}), Layer("env", {"db": {"host": "h"}}, extends="base")]
        resolved = resolve_config(layers, "env")
        self.assertEqual(dict(resolved.provenance), {"db.host": "env"})

    def test_lists_are_leaves(self) -> None:
        layers = [Layer("base", {"hosts": ["a", "b"]}), Layer("env", {"hosts": ["c"]}, extends="base")]
        resolved = resolve_config(layers, "env")
        self.assertEqual(resolved.values["hosts"], ["c"])
        self.assertEqual(dict(resolved.provenance), {"hosts": "env"})

    def test_inputs_not_mutated(self) -> None:
        base = {"a": {"b": 1}}
        layers = [Layer("base", base), Layer("env", {"a": {"c": 2}}, extends="base")]
        resolve_config(layers, "env")
        self.assertEqual(base, {"a": {"b": 1}})

    def test_two_layer_cycle(self) -> None:
        layers = [Layer("a", {}, extends="b"), Layer("b", {}, extends="a")]
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_config(layers, "a")
        self.assertEqual(ctx.exception.cycle, ("a", "b", "a"))

    def test_self_cycle(self) -> None:
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_chain([Layer("a", {}, extends="a")], "a")
        self.assertEqual(ctx.exception.cycle, ("a", "a"))

    def test_cycle_reached_through_tail(self) -> None:
        layers = [Layer("top", {}, extends="x"), Layer("x", {}, extends="y"), Layer("y", {}, extends="x")]
        with self.assertRaises(InheritanceCycleError) as ctx:
            resolve_chain(layers, "top")
        self.assertEqual(ctx.exception.cycle, ("x", "y", "x"))

    def test_unknown_layers(self) -> None:
        with self.assertRaises(UnknownLayerError):
            resolve_chain(_layers(), "nope")
        with self.assertRaises(UnknownLayerError) as ctx:
            resolve_chain([Layer("a", {}, extends="ghost")], "a")
        self.assertEqual(ctx.exception.referenced_by, "a")

    def test_mapping_registry_and_duplicates(self) -> None:
        registry = {l.name: l for l in _layers()}
        self.assertEqual(resolve_config(registry, "prod").values["db"]["host"], "db.prod")
        with self.assertRaises(ValueError):
            resolve_chain([Layer("a"), Layer("a")], "a")
        with self.assertRaises(ValueError):
            resolve_chain({"b": Layer("a")}, "b")

    def test_invalid_keys_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Layer("a", {"x.y": 1})
        with self.assertRaises(ValueError):
            Layer("a", {"x": {"": 1}})

    def test_resolve_environment(self) -> None:
        resolved = resolve_environment(
            {"a": 1, "b": 2}, {"b": 3}, {"a": 4}, environment_name="staging"
        )
        self.assertEqual(resolved.chain, ("base", "staging", "override"))
        self.assertEqual(dict(resolved.provenance), {"a": "override", "b": "staging"})
        no_override = resolve_environment({"a": 1}, {"a": 2})
        self.assertEqual(no_override.chain, ("base", "environment"))


class TestInterpolation(unittest.TestCase):
    def test_substitutes_variables(self) -> None:
        layers = [Layer("base", {"url": "postgres://${HOST}:${PORT}/db", "on": "${FLAG}", "n": ["${HOST}"]})]
        resolved = resolve_config(layers, "base", variables={"HOST": "h", "PORT": 5432, "FLAG": True})
        self.assertEqual(resolved.values, {"url": "postgres://h:5432/db", "on": "true", "n": ["h"]})
        self.assertEqual(resolved.raw["url"], "postgres://${HOST}:${PORT}/db")

    def test_escape(self) -> None:
        self.assertEqual(interpolate({"a": "$${LITERAL}"}), {"a": "${LITERAL}"})

    def test_unresolved_fails_closed(self) -> None:
        layers = [Layer("base", {"db": {"url": "${DB_URL}", "user": "${USER} ${ALSO}"}})]
        with self.assertRaises(UnresolvedVariableError) as ctx:
            resolve_config(layers, "base", variables={"USER": "u"})
        self.assertEqual(ctx.exception.unresolved, (("db.url", "DB_URL"), ("db.user", "ALSO")))
        self.assertIn("db.url", str(ctx.exception))

    def test_none_and_malformed_are_unresolved(self) -> None:
        with self.assertRaises(UnresolvedVariableError) as ctx:
            interpolate({"a": "${X}", "b": "${}", "c": "${1bad}"}, {"X": None})
        self.assertEqual(ctx.exception.unresolved, (("a", "X"), ("b", ""), ("c", "1bad")))

    def test_list_paths_reported(self) -> None:
        with self.assertRaises(UnresolvedVariableError) as ctx:
            interpolate({"hosts": ["ok", "${H}"]})
        self.assertEqual(ctx.exception.unresolved, (("hosts[1]", "H"),))

    def test_interpolation_can_be_disabled(self) -> None:
        resolved = resolve_config([Layer("base", {"a": "${X}"})], "base", interpolate_values=False)
        self.assertEqual(resolved.values, {"a": "${X}"})


class TestSchema(unittest.TestCase):
    SCHEMA = {
        "app.name": FieldSpec("str", required=True),
        "app.port": FieldSpec("int", minimum=1, maximum=65535),
        "app.ratio": FieldSpec("float", minimum=0.0, maximum=1.0),
        "app.debug": FieldSpec("bool"),
        "app.mode": FieldSpec("enum", choices=("fast", "safe")),
        "app.region": FieldSpec("str", required=True),
    }

    def test_valid(self) -> None:
        values = {"app": {"name": "s", "port": 80, "ratio": 1, "debug": False, "mode": "safe", "region": "eu"}}
        self.assertEqual(validate_schema(values, self.SCHEMA), [])

    def test_issues_sorted(self) -> None:
        values = {"app": {"name": 3, "port": 70000, "ratio": -0.5, "debug": "yes", "mode": "slow"}}
        issues = validate_schema(values, self.SCHEMA)
        self.assertEqual(
            [(i.path, i.code) for i in issues],
            [
                ("app.debug", "type"),
                ("app.mode", "enum"),
                ("app.name", "type"),
                ("app.port", "range"),
                ("app.ratio", "range"),
                ("app.region", "required"),
            ],
        )
        self.assertIsInstance(issues[0], SchemaIssue)

    def test_bool_is_not_int(self) -> None:
        issues = validate_schema({"p": True}, {"p": FieldSpec("int")})
        self.assertEqual([i.code for i in issues], ["type"])
        issues = validate_schema({"p": True}, {"p": FieldSpec("float")})
        self.assertEqual([i.code for i in issues], ["type"])

    def test_enum_is_type_strict(self) -> None:
        issues = validate_schema({"lvl": True}, {"lvl": FieldSpec("enum", choices=(1, 2))})
        self.assertEqual([i.code for i in issues], ["enum"])

    def test_bad_specs(self) -> None:
        with self.assertRaises(ValueError):
            FieldSpec("list")
        with self.assertRaises(ValueError):
            FieldSpec("enum")
        with self.assertRaises(ValueError):
            FieldSpec("str", minimum=1)
        with self.assertRaises(ValueError):
            FieldSpec("int", minimum=5, maximum=1)
        with self.assertRaises(ValueError):
            FieldSpec("str", choices=("a",))


class TestLinter(unittest.TestCase):
    def test_secret_plaintext_flagged_with_provenance(self) -> None:
        layers = [
            Layer("base", {"db": {"password": "${DB_PASSWORD}", "user": "app"}}),
            Layer("dev", {"db": {"password": "hunter2"}, "api_key": "vault:kv/api"}, extends="base"),
        ]
        resolved = resolve_config(layers, "dev")
        findings = lint_config(resolved, override_layers=())
        self.assertEqual(
            [(f.rule, f.path, f.layer, f.severity) for f in findings],
            [(SECRET_PLAINTEXT, "db.password", "dev", ERROR)],
        )

    def test_secret_reference_judged_before_interpolation(self) -> None:
        resolved = resolve_config(
            [Layer("base", {"auth_token": "${TOKEN}"})], "base", variables={"TOKEN": "abc"}
        )
        self.assertEqual(lint_config(resolved), [])

    def test_secret_shaped_values(self) -> None:
        layers = [Layer("base", {"aws": {"id": "AKIAABCDEFGHIJKLMNOP"}, "tls": "-----BEGIN RSA PRIVATE KEY-----\n..."})]
        findings = lint_config(resolve_config(layers, "base"))
        self.assertEqual([(f.rule, f.path) for f in findings], [(SECRET_PLAINTEXT, "aws.id"), (SECRET_PLAINTEXT, "tls")])

    def test_secret_key_names(self) -> None:
        values = {"client_secret": "x", "private_key": "x", "passwd": "x", "tokenizer": "x", "secret_ref": "", "port": 1}
        findings = lint_config(resolve_config([Layer("base", values)], "base"))
        self.assertEqual([f.path for f in findings], ["client_secret", "passwd", "private_key"])

    def test_production_debug(self) -> None:
        layers = [
            Layer("base", {"debug": False, "log": {"sql_debug": "true"}, "debugger_port": 1}),
            Layer("production", {"debug": True}, extends="base"),
        ]
        findings = lint_config(resolve_config(layers, "production"))
        self.assertEqual(
            [(f.rule, f.path, f.layer) for f in findings],
            [(PRODUCTION_DEBUG, "debug", "production"), (PRODUCTION_DEBUG, "log.sql_debug", "base")],
        )

    def test_debug_allowed_outside_production(self) -> None:
        layers = [Layer("base", {"debug": True}), Layer("staging", {"x": 1}, extends="base")]
        resolved = resolve_config(layers, "staging")
        self.assertEqual(lint_config(resolved, override_layers=()), [])
        forced = lint_config(resolved, environment="prod", override_layers=())
        self.assertEqual([f.rule for f in forced], [PRODUCTION_DEBUG])

    def test_is_production(self) -> None:
        self.assertTrue(is_production("prod"))
        self.assertTrue(is_production("PRODUCTION"))
        self.assertTrue(is_production("prod-override"))
        self.assertFalse(is_production("preprod"))
        self.assertTrue(is_production("live", production_names=("live",)))

    def test_missing_required(self) -> None:
        schema = {"db.host": FieldSpec("str", required=True), "db.port": FieldSpec("int", required=True), "x": FieldSpec("int")}
        resolved = resolve_config([Layer("base", {"db": {"host": "h"}})], "base")
        findings = lint_config(resolved, schema=schema)
        self.assertEqual(findings, [Finding(MISSING_REQUIRED, ERROR, "db.port", None, "required key is missing")])

    def test_unused_override(self) -> None:
        layers = [
            Layer("base", {"db": {"host": "h", "pool": {"size": 5}}}),
            Layer("prod", {"db": {"host": "p"}}, extends="base"),
            Layer("override", {"db": {"hots": "typo", "pool": {"size": 9}}, "feature": {"x": 1}, "cache": 2}, extends="prod"),
        ]
        schema = {"cache": FieldSpec("int")}
        findings = lint_config(resolve_config(layers, "override"), schema=schema)
        self.assertEqual(
            [(f.rule, f.severity, f.path, f.layer) for f in findings],
            [
                (UNUSED_OVERRIDE, WARNING, "db.hots", "override"),
                (UNUSED_OVERRIDE, WARNING, "feature.x", "override"),
            ],
        )

    def test_unused_override_explicit_layers(self) -> None:
        layers = [Layer("base", {"a": 1}), Layer("env", {"b": 2}, extends="base"), Layer("ovr", {"a": 3}, extends="env")]
        resolved = resolve_config(layers, "ovr")
        findings = lint_config(resolved, override_layers=("env", "ovr"))
        self.assertEqual([(f.path, f.layer) for f in findings], [("b", "env")])
        self.assertEqual(lint_config(resolve_config(layers[:1], "base")), [])

    def test_findings_sorted_and_deterministic(self) -> None:
        layers = [
            Layer("base", {"zeta": {"password": "p"}, "alpha": 1}),
            Layer("prod", {"debug": True, "extra": 1, "alpha": 2}, extends="base"),
        ]
        schema = {"needed": FieldSpec("str", required=True)}
        resolved = resolve_config(layers, "prod")
        first = lint_config(resolved, schema=schema)
        second = lint_config(resolved, schema=schema)
        self.assertEqual(first, second)
        self.assertEqual(
            [(f.severity, f.path, f.rule) for f in first],
            [
                (ERROR, "debug", PRODUCTION_DEBUG),
                (ERROR, "needed", MISSING_REQUIRED),
                (ERROR, "zeta.password", SECRET_PLAINTEXT),
                (WARNING, "debug", UNUSED_OVERRIDE),
                (WARNING, "extra", UNUSED_OVERRIDE),
            ],
        )
        text = render_findings(first)
        self.assertTrue(text.startswith("error production-debug debug [prod]: "))
        self.assertIn("error missing-required needed [-]: ", text)
        self.assertEqual(render_findings([]), "")

    def test_finding_is_frozen_and_validates_severity(self) -> None:
        finding = Finding(SECRET_PLAINTEXT, ERROR, "a", "base", "m")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            finding.path = "b"  # type: ignore[misc]
        with self.assertRaises(ValueError):
            Finding(SECRET_PLAINTEXT, "fatal", "a", None, "m")


class TestFlatten(unittest.TestCase):
    def test_flatten_sorted_paths(self) -> None:
        self.assertEqual(flatten({"b": {"c": 1, "a": {}}, "a": [1]}), {"a": [1], "b.a": {}, "b.c": 1})


if __name__ == "__main__":
    unittest.main()
