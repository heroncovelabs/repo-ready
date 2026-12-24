import pytest

from repo_ready.config_linter_l23_a04 import (
    ERROR,
    MISSING_REQUIRED,
    PRODUCTION_DEBUG,
    SECRET_PLAINTEXT,
    UNUSED_OVERRIDE,
    WARNING,
    Finding,
    lint_config,
)
from repo_ready.config_resolver_l23_a04 import (
    ConfigResolutionError,
    FieldSpec,
    InheritanceCycleError,
    Layer,
    SchemaViolation,
    UnknownLayerError,
    UnresolvedVariableError,
    flatten,
    resolve,
    resolve_chain,
    validate_schema,
)

BASE = Layer(
    "base",
    {
        "app": {"name": "shop", "debug": False},
        "db": {"host": "localhost", "port": 5432, "pool": {"size": 5, "timeout": 30}},
    },
)
PRODUCTION = Layer(
    "production",
    {"db": {"host": "db.internal", "pool": {"size": 20}}},
    extends="base",
)


def layers(*extra):
    return [BASE, PRODUCTION, *extra]


# --- inheritance and cycles -------------------------------------------------


def test_chain_runs_from_root_to_environment():
    by_name = {layer.name: layer for layer in layers()}
    assert resolve_chain(by_name, "production") == ["base", "production"]


def test_direct_cycle_is_detected():
    cyclic = [Layer("a", {}, extends="b"), Layer("b", {}, extends="a")]
    with pytest.raises(InheritanceCycleError) as info:
        resolve(cyclic, "a")
    assert info.value.cycle == ("a", "b", "a")
    assert "a -> b -> a" in str(info.value)


def test_self_cycle_is_detected():
    with pytest.raises(InheritanceCycleError) as info:
        resolve([Layer("a", {}, extends="a")], "a")
    assert info.value.cycle == ("a", "a")


def test_cycle_reached_through_ancestor_reports_only_the_loop():
    cyclic = [
        Layer("leaf", {}, extends="mid"),
        Layer("mid", {}, extends="top"),
        Layer("top", {}, extends="mid"),
    ]
    with pytest.raises(InheritanceCycleError) as info:
        resolve(cyclic, "leaf")
    assert info.value.cycle == ("mid", "top", "mid")


def test_unknown_parent_and_environment_raise():
    with pytest.raises(UnknownLayerError):
        resolve([Layer("a", {}, extends="missing")], "a")
    with pytest.raises(UnknownLayerError):
        resolve(layers(), "staging")


def test_duplicate_reserved_and_dotted_layer_inputs_are_rejected():
    with pytest.raises(ConfigResolutionError):
        resolve([BASE, BASE], "base")
    with pytest.raises(ConfigResolutionError):
        resolve([Layer("override", {})], "override")
    with pytest.raises(ConfigResolutionError):
        Layer("bad", {"db.host": "x"})


def test_deep_merge_base_environment_override():
    result = resolve(layers(), "production", overrides={"db": {"pool": {"timeout": 60}}})
    assert result.chain == ("base", "production", "override")
    assert result.values == {
        "app": {"name": "shop", "debug": False},
        "db": {"host": "db.internal", "port": 5432, "pool": {"size": 20, "timeout": 60}},
    }


def test_resolve_does_not_mutate_layers():
    resolve(layers(), "production", overrides={"db": {"port": 1}})
    assert BASE.values["db"]["port"] == 5432
    assert PRODUCTION.values["db"]["pool"] == {"size": 20}


# --- provenance -------------------------------------------------------------


def test_provenance_records_last_layer_per_leaf():
    result = resolve(layers(), "production", overrides={"db": {"pool": {"timeout": 60}}})
    assert result.provenance == {
        "app.debug": "base",
        "app.name": "base",
        "db.host": "production",
        "db.pool.size": "production",
        "db.pool.timeout": "override",
        "db.port": "base",
    }
    assert list(result.provenance) == sorted(result.provenance)


def test_provenance_drops_children_replaced_by_scalar():
    result = resolve(layers(), "production", overrides={"db": {"pool": "pgbouncer"}})
    assert result.provenance["db.pool"] == "override"
    assert "db.pool.size" not in result.provenance
    assert "db.pool.timeout" not in result.provenance


def test_provenance_drops_scalar_replaced_by_mapping():
    result = resolve(
        [Layer("base", {"cache": "off"}), Layer("dev", {"cache": {"ttl": 5}}, extends="base")],
        "dev",
    )
    assert result.provenance == {"cache.ttl": "dev"}


# --- interpolation ----------------------------------------------------------


def test_interpolation_substitutes_variables_and_keeps_raw():
    env = Layer("dev", {"db": {"url": "pg://${DB_HOST}:${DB_PORT}/app"}}, extends="base")
    result = resolve([BASE, env], "dev", variables={"DB_HOST": "h", "DB_PORT": "1"})
    assert result.values["db"]["url"] == "pg://h:1/app"
    assert result.raw["db"]["url"] == "pg://${DB_HOST}:${DB_PORT}/app"


def test_interpolation_reaches_into_lists():
    result = resolve([Layer("a", {"hosts": ["${H}", "fixed"]})], "a", variables={"H": "x"})
    assert result.values["hosts"] == ["x", "fixed"]


def test_unresolved_variable_fails_closed_with_all_paths():
    env = Layer("dev", {"db": {"url": "${DB_URL}"}, "api": {"host": "${API_HOST}"}})
    with pytest.raises(UnresolvedVariableError) as info:
        resolve([env], "dev", variables={})
    assert info.value.unresolved == (("api.host", "${API_HOST}"), ("db.url", "${DB_URL}"))


def test_malformed_references_fail_closed():
    with pytest.raises(UnresolvedVariableError) as info:
        resolve([Layer("a", {"x": "${unterminated", "y": "${bad-name}"})], "a")
    assert info.value.unresolved == (("x", "malformed reference"), ("y", "${bad-name}"))


def test_unresolved_variable_in_list_reports_index_path():
    with pytest.raises(UnresolvedVariableError) as info:
        resolve([Layer("a", {"hosts": ["ok", "${H}"]})], "a")
    assert info.value.unresolved == (("hosts[1]", "${H}"),)


# --- schema validation ------------------------------------------------------


SCHEMA = {
    "app.name": FieldSpec("str", required=True),
    "app.debug": FieldSpec("bool"),
    "app.ratio": FieldSpec("float", minimum=0.0, maximum=1.0),
    "app.level": FieldSpec("enum", choices=("info", "warn")),
    "db.port": FieldSpec("int", required=True, minimum=1, maximum=65535),
    "db.user": FieldSpec("str", required=True),
}


def test_schema_accepts_valid_values():
    values = {
        "app": {"name": "shop", "debug": True, "ratio": 1, "level": "info"},
        "db": {"port": 5432, "user": "svc"},
    }
    assert validate_schema(values, SCHEMA) == []


def test_schema_reports_every_violation_kind_sorted():
    values = {
        "app": {"name": 3, "debug": 1, "ratio": 1.5, "level": "trace"},
        "db": {"port": True},
    }
    assert [(v.path, v.code) for v in validate_schema(values, SCHEMA)] == [
        ("app.debug", "type"),
        ("app.level", "enum"),
        ("app.name", "type"),
        ("app.ratio", "range"),
        ("db.port", "type"),
        ("db.user", "required"),
    ]


def test_schema_range_below_minimum():
    assert validate_schema({"db": {"port": 0, "user": "u"}, "app": {"name": "n"}}, SCHEMA) == [
        SchemaViolation("db.port", "range", "0 is below minimum 1")
    ]


def test_field_spec_rejects_inconsistent_definitions():
    with pytest.raises(ValueError):
        FieldSpec("list")
    with pytest.raises(ValueError):
        FieldSpec("enum")
    with pytest.raises(ValueError):
        FieldSpec("str", minimum=1)
    with pytest.raises(ValueError):
        FieldSpec("int", minimum=5, maximum=1)


def test_flatten_produces_dotted_paths():
    assert flatten({"a": {"b": {"c": 1}}, "d": {}}) == {"a.b.c": 1, "d": {}}


# --- lint rules -------------------------------------------------------------


def test_secret_plaintext_flags_literal_with_layer():
    env = Layer("dev", {"db": {"password": "hunter2"}}, extends="base")
    findings = lint_config(resolve([BASE, env], "dev"))
    assert findings == [
        Finding(
            "db.password",
            SECRET_PLAINTEXT,
            "dev",
            ERROR,
            "secret-like key holds a plaintext value; use a ${VAR} reference",
        )
    ]


def test_secret_reference_is_not_flagged_even_after_interpolation():
    env = Layer("dev", {"db": {"password": "${DB_PASSWORD}"}}, extends="base")
    result = resolve([BASE, env], "dev", variables={"DB_PASSWORD": "hunter2"})
    assert lint_config(result) == []


def test_credential_shaped_value_under_any_key_is_flagged():
    access_key = "AKIA" + "ABCD" * 4
    result = resolve([Layer("dev", {"aws": {"id": access_key}})], "dev")
    findings = lint_config(result)
    assert [(f.path, f.rule, f.layer) for f in findings] == [("aws.id", SECRET_PLAINTEXT, "dev")]
    assert findings[0].message == "value looks like a credential"


def test_production_debug_flag_is_flagged():
    prod = Layer("production", {"app": {"debug": True}, "sql_debug": "on"}, extends="base")
    findings = lint_config(resolve([BASE, prod], "production"))
    assert [(f.path, f.rule, f.layer, f.severity) for f in findings] == [
        ("app.debug", PRODUCTION_DEBUG, "production", ERROR),
        ("sql_debug", PRODUCTION_DEBUG, "production", ERROR),
    ]


def test_debug_flag_outside_production_or_disabled_is_ignored():
    dev = Layer("dev", {"app": {"debug": True}}, extends="base")
    assert lint_config(resolve([BASE, dev], "dev")) == []
    assert lint_config(resolve(layers(), "production")) == []


def test_custom_production_environment_names():
    live = Layer("live", {"app": {"debug": True}}, extends="base")
    findings = lint_config(resolve([BASE, live], "live"), production_environments={"live"})
    assert [f.rule for f in findings] == [PRODUCTION_DEBUG]


def test_missing_required_keys_are_flagged():
    schema = {"db.user": FieldSpec("str", required=True), "db.host": FieldSpec("str", required=True)}
    findings = lint_config(resolve(layers(), "production"), schema)
    assert findings == [
        Finding("db.user", MISSING_REQUIRED, None, ERROR, "required key is missing")
    ]


def test_unused_override_keys_are_flagged():
    overrides = {"db": {"prot": 1, "port": 6432}, "feature": {"beta": True}}
    schema = {"feature.beta": FieldSpec("bool")}
    findings = lint_config(resolve(layers(), "production", overrides=overrides), schema)
    assert findings == [
        Finding(
            "db.prot",
            UNUSED_OVERRIDE,
            "override",
            WARNING,
            "override key matches no inherited key or schema entry",
        )
    ]


def test_findings_are_sorted_and_deterministic():
    prod = Layer(
        "production",
        {"app": {"debug": True}, "auth": {"token": "hunter2"}},
        extends="base",
    )
    schema = {"auth.issuer": FieldSpec("str", required=True)}
    overrides = {"zzz": 1, "app": {"debgu": True}}
    result = resolve([BASE, prod], "production", overrides=overrides)
    findings = lint_config(result, schema)
    assert [(f.path, f.rule) for f in findings] == [
        ("app.debgu", UNUSED_OVERRIDE),
        ("app.debug", PRODUCTION_DEBUG),
        ("auth.issuer", MISSING_REQUIRED),
        ("auth.token", SECRET_PLAINTEXT),
        ("zzz", UNUSED_OVERRIDE),
    ]
    assert lint_config(result, schema) == findings
