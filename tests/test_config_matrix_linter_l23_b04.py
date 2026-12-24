import pytest

from repo_ready.config_linter_l23_b04 import LintFinding, lint_config
from repo_ready.config_resolver_l23_b04 import (
    ConfigError,
    ConfigValidationError,
    FieldSpec,
    InheritanceCycleError,
    UnknownLayerError,
    UnresolvedVariableError,
    check_schema,
    flatten,
    interpolate,
    resolve_config,
    validate_schema,
)

LAYERS = {
    "base": {"db": {"host": "localhost", "port": 5432}, "debug": False, "name": "app"},
    "staging": {"db": {"host": "stg-db"}, "debug": True},
    "override": {"db": {"port": 6000}},
}
PARENTS = {"staging": ["base"], "override": ["staging"]}


# ---------- inheritance and provenance ----------


def test_chain_is_parents_first_then_layer():
    result = resolve_config(LAYERS, PARENTS, "override")
    assert result.chain == ("base", "staging", "override")


def test_deep_merge_keeps_unset_sibling_keys():
    result = resolve_config(LAYERS, PARENTS, "override")
    assert result.values["db"] == {"host": "stg-db", "port": 6000}
    assert result.values["name"] == "app"
    assert result.values["debug"] is True


def test_provenance_records_last_setting_layer_per_leaf():
    result = resolve_config(LAYERS, PARENTS, "override")
    assert result.provenance == {
        "db.host": "staging",
        "db.port": "override",
        "debug": "staging",
        "name": "base",
    }


def test_target_without_parents_uses_only_itself():
    result = resolve_config(LAYERS, PARENTS, "base")
    assert result.chain == ("base",)
    assert result.provenance["db.port"] == "base"


def test_diamond_parent_applied_once_at_first_position():
    layers = {"c": {"x": 1}, "a": {"x": 2}, "b": {"x": 3}, "t": {}}
    parents = {"a": ["c"], "b": ["c"], "t": ["a", "b"]}
    result = resolve_config(layers, parents, "t")
    assert result.chain == ("c", "a", "b", "t")
    assert result.values == {"x": 3}
    assert result.provenance == {"x": "b"}


def test_list_value_is_replaced_not_merged():
    layers = {"base": {"hosts": ["a", "b"]}, "env": {"hosts": ["c"]}}
    result = resolve_config(layers, {"env": ["base"]}, "env")
    assert result.values["hosts"] == ["c"]


def test_leaf_replaced_by_mapping_clears_old_provenance():
    layers = {"base": {"cache": "redis"}, "env": {"cache": {"ttl": 5}}}
    result = resolve_config(layers, {"env": ["base"]}, "env")
    assert result.values == {"cache": {"ttl": 5}}
    assert result.provenance == {"cache.ttl": "env"}


def test_get_returns_dotted_leaf_and_raises_for_missing():
    result = resolve_config(LAYERS, PARENTS, "override")
    assert result.get("db.port") == 6000
    with pytest.raises(KeyError):
        result.get("db.missing")


def test_flatten_produces_dotted_keys():
    assert flatten({"a": {"b": 1}, "c": 2}) == {"a.b": 1, "c": 2}


# ---------- cycles and unknown layers ----------


def test_two_layer_cycle_is_detected_with_path():
    layers = {"a": {}, "b": {}}
    with pytest.raises(InheritanceCycleError, match="a -> b -> a"):
        resolve_config(layers, {"a": ["b"], "b": ["a"]}, "a")


def test_self_inheritance_is_a_cycle():
    with pytest.raises(InheritanceCycleError, match="a -> a"):
        resolve_config({"a": {}}, {"a": ["a"]}, "a")


def test_cycle_error_is_a_config_error():
    with pytest.raises(ConfigError):
        resolve_config({"a": {}}, {"a": ["a"]}, "a")


def test_unknown_parent_raises():
    with pytest.raises(UnknownLayerError):
        resolve_config({"a": {}}, {"a": ["ghost"]}, "a")


def test_unknown_target_raises():
    with pytest.raises(UnknownLayerError):
        resolve_config({"a": {}}, {}, "ghost")


def test_empty_target_name_raises():
    with pytest.raises(ConfigError):
        resolve_config({"a": {}}, {}, "")


def test_non_mapping_layer_raises():
    with pytest.raises(ConfigError):
        resolve_config({"a": "oops"}, {}, "a")


def test_invalid_parent_entry_raises():
    with pytest.raises(ConfigError):
        resolve_config({"a": {}, "b": {}}, {"b": ["a", ""]}, "b")


def test_invalid_key_with_dot_raises():
    with pytest.raises(ConfigError):
        resolve_config({"a": {"x.y": 1}}, {}, "a")


# ---------- interpolation ----------


def test_interpolation_replaces_references_in_strings():
    result = resolve_config(
        {"a": {"url": "http://${HOST}:${PORT}/"}},
        {},
        "a",
        variables={"HOST": "h", "PORT": 8080},
    )
    assert result.values["url"] == "http://h:8080/"


def test_interpolation_is_applied_after_merge():
    layers = {"base": {"dsn": "${HOST}"}, "env": {"HOST": "x"}}
    result = resolve_config(layers, {"env": ["base"]}, "env", variables={"HOST": "db1"})
    assert result.values == {"dsn": "db1", "HOST": "x"}


def test_unresolved_variable_fails_closed():
    with pytest.raises(UnresolvedVariableError, match=r"\$\{MISSING\} at url"):
        resolve_config({"a": {"url": "${MISSING}"}}, {}, "a", variables={})


def test_unterminated_reference_is_malformed():
    with pytest.raises(ConfigError, match="malformed"):
        interpolate({"x": "${HOST"}, {"HOST": "h"})


def test_invalid_variable_name_is_malformed():
    with pytest.raises(ConfigError, match="malformed"):
        interpolate({"x": "${1BAD}"}, {"1BAD": "h"})


def test_substituted_value_is_not_rescanned():
    assert interpolate({"x": "${A}"}, {"A": "${B}", "B": "no"}) == {"x": "${B}"}


def test_plain_text_passes_through_unchanged():
    assert interpolate({"x": "no refs here", "n": 3}, {}) == {"x": "no refs here", "n": 3}


# ---------- schema ----------

SCHEMA = {
    "name": FieldSpec("str", required=True),
    "port": FieldSpec("range", minimum=1, maximum=65535),
    "ratio": FieldSpec("float"),
    "debug": FieldSpec("bool"),
    "tier": FieldSpec("enum", choices=("free", "pro")),
}


def test_valid_values_produce_no_issues():
    values = {"name": "app", "port": 8080, "ratio": 0.5, "debug": False, "tier": "pro"}
    assert check_schema(values, SCHEMA) == ()
    validate_schema(values, SCHEMA)


def test_missing_required_key_is_reported_and_optional_is_not():
    issues = check_schema({}, SCHEMA)
    assert [(i.key, i.code) for i in issues] == [("name", "missing")]


def test_wrong_types_are_reported():
    values = {"name": 1, "port": True, "ratio": "x", "debug": 1, "tier": "pro"}
    issues = check_schema(values, SCHEMA)
    assert [(i.key, i.code) for i in issues] == [
        ("debug", "type"),
        ("name", "type"),
        ("port", "type"),
        ("ratio", "type"),
    ]


def test_int_field_rejects_float_and_bool():
    schema = {"n": FieldSpec("int")}
    assert check_schema({"n": 2.0}, schema)[0].code == "type"
    assert check_schema({"n": True}, schema)[0].code == "type"
    assert check_schema({"n": 2}, schema) == ()


def test_float_field_accepts_int():
    assert check_schema({"r": 1}, {"r": FieldSpec("float")}) == ()


def test_enum_value_outside_choices_is_reported():
    issues = check_schema({"name": "app", "tier": "gold"}, SCHEMA)
    assert [(i.key, i.code) for i in issues] == [("tier", "enum")]


def test_range_boundaries_are_inclusive():
    schema = {"p": FieldSpec("range", minimum=1, maximum=10)}
    assert check_schema({"p": 1}, schema) == ()
    assert check_schema({"p": 10}, schema) == ()
    assert check_schema({"p": 0}, schema)[0].code == "range"
    assert check_schema({"p": 11}, schema)[0].code == "range"


def test_validate_schema_raises_with_all_issues():
    with pytest.raises(ConfigValidationError) as info:
        validate_schema({"port": 0, "tier": "gold"}, SCHEMA)
    assert [i.key for i in info.value.issues] == ["name", "port", "tier"]


def test_invalid_field_specs_are_rejected():
    with pytest.raises(ConfigError):
        FieldSpec("enum")
    with pytest.raises(ConfigError):
        FieldSpec("range")
    with pytest.raises(ConfigError):
        FieldSpec("range", minimum=5, maximum=1)
    with pytest.raises(ConfigError):
        FieldSpec("str", choices=("a",))
    with pytest.raises(ConfigError):
        FieldSpec("decimal")


# ---------- linter ----------


def _findings(findings, rule):
    return [(f.key, f.layer, f.severity) for f in findings if f.rule == rule]


def test_plaintext_secret_is_flagged_with_layer_and_dotted_key():
    layers = {"base": {"db": {"password": "hunter2"}}}
    findings = lint_config(layers, {}, "base")
    assert findings == (
        LintFinding(
            "secret-plaintext",
            "error",
            "db.password",
            "base",
            "secret-like key holds a plaintext value; use a ${VAR} reference",
        ),
    )


def test_secret_reference_and_empty_secret_are_not_flagged():
    layers = {"base": {"api_token": "${API_TOKEN}", "client_secret": ""}}
    assert lint_config(layers, {}, "base") == ()


def test_secret_key_detection_ignores_separators_and_case():
    layers = {"base": {"Api-Key": "abc", "private_key": "pem", "port": "8080"}}
    keys = [f.key for f in lint_config(layers, {}, "base") if f.rule == "secret-plaintext"]
    assert keys == ["Api-Key", "private_key"]


def test_production_debug_flag_flagged_only_for_production():
    layers = {"base": {"debug": False}, "prod": {"debug": "yes"}}
    parents = {"prod": ["base"]}
    flagged = lint_config(layers, parents, "prod", environment="Production")
    assert _findings(flagged, "production-debug") == [("debug", "prod", "error")]
    assert _findings(lint_config(layers, parents, "prod", environment="staging"), "production-debug") == []
    assert _findings(lint_config(layers, parents, "prod"), "production-debug") == []


def test_production_debug_false_is_not_flagged():
    layers = {"base": {"debug": False}}
    assert lint_config(layers, {}, "base", environment="prod") == ()


def test_missing_required_key_flagged_with_empty_layer():
    schema = {"app.name": FieldSpec("str", required=True), "app.port": FieldSpec("int")}
    findings = lint_config({"base": {}}, {}, "base", schema=schema)
    assert findings == (
        LintFinding("missing-required", "error", "app.name", "", "required key is not set by any layer"),
    )


def test_unused_override_flagged_when_not_in_base_or_schema():
    layers = {"base": {"a": 1}, "prod": {"a": 2, "b": 3}}
    parents = {"prod": ["base"]}
    assert _findings(lint_config(layers, parents, "prod"), "unused-override") == [("b", "prod", "warning")]


def test_override_declared_in_schema_is_not_unused():
    layers = {"base": {"a": 1}, "prod": {"b": 3}}
    schema = {"b": FieldSpec("int")}
    assert _findings(lint_config(layers, {"prod": ["base"]}, "prod", schema=schema), "unused-override") == []


def test_override_of_base_key_is_not_unused():
    layers = {"base": {"a": 1}, "prod": {"a": 2}}
    assert _findings(lint_config(layers, {"prod": ["base"]}, "prod"), "unused-override") == []


def test_findings_are_sorted_by_key_and_deterministic():
    layers = {
        "base": {"z": {"token": "t1"}, "a": {"secret": "s1"}},
        "prod": {"debug": True, "m": 1},
    }
    parents = {"prod": ["base"]}
    schema = {"q.required": FieldSpec("str", required=True)}
    first = lint_config(layers, parents, "prod", schema=schema, environment="prod")
    second = lint_config(layers, parents, "prod", schema=schema, environment="prod")
    assert first == second
    assert [(f.key, f.rule) for f in first] == [
        ("a.secret", "secret-plaintext"),
        ("debug", "production-debug"),
        ("debug", "unused-override"),
        ("m", "unused-override"),
        ("q.required", "missing-required"),
        ("z.token", "secret-plaintext"),
    ]


def test_lint_rejects_bad_environment_type():
    with pytest.raises(ConfigError):
        lint_config({"a": {}}, {}, "a", environment=5)
