import dataclasses

import pytest

from repo_ready.config_linter_l23_d04 import (
    RULE_MISSING,
    RULE_PROD_DEBUG,
    RULE_SECRET,
    RULE_UNUSED_OVERRIDE,
    SEVERITY_ERROR,
    SEVERITY_WARNING,
    LintFinding,
    lint_config,
)
from repo_ready.config_resolver_l23_d04 import (
    ConfigError,
    FieldSpec,
    InheritanceCycleError,
    Layer,
    ResolvedConfig,
    SchemaSpecError,
    UnknownLayerError,
    UnresolvedVariableError,
    interpolate,
    resolve_config,
    validate_config,
)


def base_layer() -> Layer:
    return Layer(
        "base",
        {
            "debug": True,
            "api_key": "hunter2",
            "db": {"host": "localhost", "port": 5432},
        },
    )


def layers_map(*extra: Layer) -> dict[str, Layer]:
    result = {"base": base_layer()}
    for layer in extra:
        result[layer.name] = layer
    return result


def staging_layers() -> dict[str, Layer]:
    return layers_map(Layer("staging", {"db": {"host": "stg.db"}}, extends="base"))


def production_layers() -> dict[str, Layer]:
    return layers_map(
        Layer("production", {"db": {"host": "${DB_HOST}"}}, extends="base"),
    )


# --- inheritance and deep merge -------------------------------------------


def test_deep_merge_values_and_provenance():
    result = resolve_config(staging_layers(), "staging")
    assert result.chain == ("base", "staging")
    assert result.values == {
        "api_key": "hunter2",
        "db": {"host": "stg.db", "port": 5432},
        "debug": True,
    }
    assert result.provenance == {
        "api_key": "base",
        "db.host": "staging",
        "db.port": "base",
        "debug": "base",
    }
    assert result.unused_override_keys == ()


def test_root_layer_resolves_to_itself():
    result = resolve_config(layers_map(), "base")
    assert result.chain == ("base",)
    assert result.provenance["db.port"] == "base"


def test_three_level_chain_later_layer_wins():
    layers = staging_layers()
    layers["feature"] = Layer("feature", {"db": {"host": "feat.db"}}, extends="staging")
    result = resolve_config(layers, "feature")
    assert result.chain == ("base", "staging", "feature")
    assert result.values["db"] == {"host": "feat.db", "port": 5432}
    assert result.provenance["db.host"] == "feature"
    assert result.provenance["db.port"] == "base"


def test_resolved_config_is_frozen():
    result = resolve_config(layers_map(), "base")
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.target = "other"  # type: ignore[misc]


# --- overrides and provenance ---------------------------------------------


def test_override_layer_wins_and_is_recorded():
    result = resolve_config(
        staging_layers(),
        "staging",
        overrides={"debug": False, "db": {"port": 6000}},
    )
    assert result.values["debug"] is False
    assert result.values["db"]["port"] == 6000
    assert result.provenance["debug"] == "override"
    assert result.provenance["db.port"] == "override"
    assert result.provenance["db.host"] == "staging"
    assert result.unused_override_keys == ()


def test_unused_override_keys_are_listed_sorted():
    result = resolve_config(
        staging_layers(),
        "staging",
        overrides={"zeta": 1, "alpha": {"b": 2}, "db": {"port": 1}},
    )
    assert result.unused_override_keys == ("alpha.b", "zeta")
    assert result.provenance["alpha.b"] == "override"


def test_override_scalar_replaces_mapping_subtree():
    result = resolve_config(staging_layers(), "staging", overrides={"db": "none"})
    assert result.values["db"] == "none"
    assert result.provenance["db"] == "override"
    assert "db.host" not in result.provenance
    assert "db.port" not in result.provenance
    assert result.unused_override_keys == ()


def test_override_mapping_replaces_scalar_leaf():
    layers = layers_map(Layer("flat", {"mode": "fast"}, extends="base"))
    result = resolve_config(layers, "flat", overrides={"mode": {"level": 2}})
    assert result.values["mode"] == {"level": 2}
    assert result.provenance["mode.level"] == "override"
    assert "mode" not in result.provenance


# --- cycles and unknown layers --------------------------------------------


def test_two_layer_cycle_raises():
    layers = {
        "a": Layer("a", {"x": 1}, extends="b"),
        "b": Layer("b", {"y": 2}, extends="a"),
    }
    with pytest.raises(InheritanceCycleError, match="a -> b -> a"):
        resolve_config(layers, "a")


def test_self_cycle_raises():
    layers = {"a": Layer("a", {}, extends="a")}
    with pytest.raises(InheritanceCycleError, match="a -> a"):
        resolve_config(layers, "a")


def test_cycle_not_including_target_reports_cycle_only():
    layers = {
        "x": Layer("x", {}, extends="a"),
        "a": Layer("a", {}, extends="b"),
        "b": Layer("b", {}, extends="a"),
    }
    with pytest.raises(InheritanceCycleError, match="inheritance cycle: a -> b -> a"):
        resolve_config(layers, "x")


def test_unknown_target_raises():
    with pytest.raises(UnknownLayerError):
        resolve_config(layers_map(), "missing")


def test_unknown_parent_raises():
    layers = {"x": Layer("x", {}, extends="nope")}
    with pytest.raises(UnknownLayerError, match="nope"):
        resolve_config(layers, "x")


def test_cycle_error_is_config_error():
    assert issubclass(InheritanceCycleError, ConfigError)
    assert issubclass(UnknownLayerError, ConfigError)
    assert issubclass(UnresolvedVariableError, ConfigError)


def test_invalid_layer_names_rejected():
    with pytest.raises(ConfigError):
        Layer("bad name", {})
    with pytest.raises(ConfigError):
        Layer("", {})
    with pytest.raises(ConfigError, match="reserved"):
        Layer("override", {})
    with pytest.raises(ConfigError):
        Layer("x", {}, extends="bad parent")


def test_non_mapping_layer_values_rejected():
    with pytest.raises(ConfigError):
        Layer("x", values=[1, 2])  # type: ignore[arg-type]


def test_dotted_key_rejected_during_resolution():
    layers = {"x": Layer("x", {"a.b": 1})}
    with pytest.raises(ConfigError, match="invalid key"):
        resolve_config(layers, "x")


# --- interpolation --------------------------------------------------------


def test_interpolation_resolves_variable_from_variables():
    result = resolve_config(
        production_layers(), "production", variables={"DB_HOST": "pg.internal"}
    )
    assert result.values["db"]["host"] == "pg.internal"
    assert result.provenance["db.host"] == "production"


def test_unresolved_variable_fails_closed_with_path():
    with pytest.raises(UnresolvedVariableError, match=r"db\.host: unresolved variable \$\{DB_HOST\}"):
        resolve_config(production_layers(), "production")


def test_unresolved_variable_with_other_variables_still_fails():
    with pytest.raises(UnresolvedVariableError):
        resolve_config(production_layers(), "production", variables={"OTHER": "x"})


def test_interpolate_multiple_references():
    assert interpolate("http://${HOST}:${PORT}", {"HOST": "h", "PORT": 8080}) == "http://h:8080"


def test_interpolate_leaves_bare_dollar_untouched():
    assert interpolate("$HOST and $", {"HOST": "h"}) == "$HOST and $"


def test_interpolate_unresolved_reports_path():
    with pytest.raises(UnresolvedVariableError, match="svc.url: unresolved variable"):
        interpolate("${MISSING}", {}, path="svc.url")


# --- schema validation ----------------------------------------------------


def sample_values():
    return {
        "db": {"host": "h", "port": "5432"},
        "debug": "yes",
        "level": "error",
        "ratio": 1.5,
        "count": True,
        "pool": 0,
    }


def sample_schema():
    return {
        "db.host": FieldSpec("str", required=True),
        "db.port": FieldSpec("int"),
        "db.user": FieldSpec("str"),
        "debug": FieldSpec("bool"),
        "level": FieldSpec("enum", choices=("info", "warn")),
        "ratio": FieldSpec("float"),
        "count": FieldSpec("int"),
        "pool": FieldSpec("range", minimum=1, maximum=10),
        "missing.key": FieldSpec("str", required=True),
    }


def test_schema_issues_sorted_with_messages():
    issues = validate_config(sample_values(), sample_schema())
    assert [i.path for i in issues] == [
        "count",
        "db.port",
        "debug",
        "level",
        "missing.key",
        "pool",
    ]
    by_path = {i.path: i.message for i in issues}
    assert by_path["count"] == "expected int, got bool"
    assert by_path["db.port"] == "expected int, got str"
    assert by_path["debug"] == "expected bool, got str"
    assert by_path["level"] == "must be one of ['info', 'warn'], got 'error'"
    assert by_path["missing.key"] == "required key is missing"
    assert by_path["pool"] == "must be within [1, 10], got 0"


def test_valid_values_produce_no_issues():
    values = {"db": {"host": "h", "port": 1}, "ratio": 2, "pool": 10, "level": "info"}
    schema = {
        "db.host": FieldSpec("str", required=True),
        "db.port": FieldSpec("int"),
        "ratio": FieldSpec("float"),
        "pool": FieldSpec("range", minimum=1, maximum=10),
        "level": FieldSpec("enum", choices=("info", "warn")),
    }
    assert validate_config(values, schema) == ()


def test_range_boundaries_are_inclusive():
    schema = {"pool": FieldSpec("range", minimum=1, maximum=10)}
    assert validate_config({"pool": 1}, schema) == ()
    assert validate_config({"pool": 10}, schema) == ()
    assert len(validate_config({"pool": 11}, schema)) == 1


def test_mapping_where_scalar_expected_is_reported():
    issues = validate_config({"db": {"host": {"x": 1}}}, {"db.host": FieldSpec("str")})
    assert [i.message for i in issues] == ["expected str, got a mapping"]


def test_optional_missing_key_is_not_reported():
    assert validate_config({}, {"db.user": FieldSpec("str")}) == ()


def test_float_field_accepts_int_but_not_bool():
    assert validate_config({"r": 2}, {"r": FieldSpec("float")}) == ()
    assert len(validate_config({"r": True}, {"r": FieldSpec("float")})) == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"type": "bogus"},
        {"type": "enum"},
        {"type": "enum", "choices": ()},
        {"type": "str", "choices": ("a",)},
        {"type": "range"},
        {"type": "range", "minimum": 5, "maximum": 1},
        {"type": "int", "minimum": 1, "maximum": 2},
        {"type": "str", "required": "yes"},
    ],
)
def test_malformed_field_specs_rejected(kwargs):
    with pytest.raises(SchemaSpecError):
        FieldSpec(**kwargs)


# --- linter ---------------------------------------------------------------


def test_production_flags_secret_and_debug_with_provenance():
    resolved = resolve_config(
        production_layers(), "production", variables={"DB_HOST": "pg.internal"}
    )
    findings = lint_config(resolved, environment="production")
    assert findings == (
        LintFinding(RULE_SECRET, SEVERITY_ERROR, "api_key", "base", findings[0].message),
        LintFinding(RULE_PROD_DEBUG, SEVERITY_ERROR, "debug", "base", findings[1].message),
    )


def test_debug_is_not_flagged_outside_production():
    resolved = resolve_config(
        staging_layers(), "staging", variables={"DB_HOST": "unused"}
    )
    findings = lint_config(resolved, environment="staging")
    assert [f.rule for f in findings] == [RULE_SECRET]


def test_production_environment_match_is_case_insensitive():
    resolved = ResolvedConfig(
        target="p", chain=("p",), values={"debug": True}, provenance={"debug": "p"}
    )
    findings = lint_config(resolved, environment="Production")
    assert [f.rule for f in findings] == [RULE_PROD_DEBUG]


def test_production_with_debug_disabled_is_clean():
    resolved = ResolvedConfig(
        target="p", chain=("p",), values={"debug": False}, provenance={"debug": "p"}
    )
    assert lint_config(resolved, environment="production") == ()


def test_reference_and_blank_secrets_are_not_flagged():
    resolved = ResolvedConfig(
        target="t",
        chain=("t",),
        values={"token": "${TOKEN}", "api_key": "   ", "name": "plain"},
        provenance={"token": "t", "api_key": "t", "name": "t"},
    )
    assert lint_config(resolved, environment="dev") == ()


def test_plaintext_secret_keys_are_flagged_with_dotted_paths():
    resolved = ResolvedConfig(
        target="t",
        chain=("t",),
        values={"db": {"password": "p"}, "auth": {"api-key": "k"}, "name": "plain"},
        provenance={"db.password": "t", "auth.api-key": "t", "name": "t"},
    )
    findings = lint_config(resolved, environment="dev")
    assert [(f.rule, f.path, f.severity) for f in findings] == [
        (RULE_SECRET, "auth.api-key", SEVERITY_ERROR),
        (RULE_SECRET, "db.password", SEVERITY_ERROR),
    ]


def test_missing_required_key_reported_with_no_layer():
    schema = {
        "db.host": FieldSpec("str", required=True),
        "db.pool": FieldSpec("int", required=True),
        "db.port": FieldSpec("int", required=True),
    }
    resolved = resolve_config(staging_layers(), "staging")
    findings = lint_config(resolved, environment="staging", schema=schema)
    missing = [f for f in findings if f.rule == RULE_MISSING]
    assert missing == [
        LintFinding(RULE_MISSING, SEVERITY_ERROR, "db.pool", None, missing[0].message)
    ]


def test_unused_override_is_warning_and_sorted_after_errors():
    resolved = resolve_config(
        staging_layers(), "staging", overrides={"extra": {"flag": True}}
    )
    findings = lint_config(resolved, environment="staging")
    assert [(f.rule, f.path, f.severity, f.layer) for f in findings] == [
        (RULE_SECRET, "api_key", SEVERITY_ERROR, "base"),
        (RULE_UNUSED_OVERRIDE, "extra.flag", SEVERITY_WARNING, "override"),
    ]


def test_findings_are_deterministic():
    resolved = resolve_config(
        production_layers(), "production", variables={"DB_HOST": "pg"}
    )
    assert lint_config(resolved, environment="production") == lint_config(
        resolved, environment="production"
    )


@pytest.mark.parametrize("environment", ["", "   "])
def test_empty_environment_rejected(environment):
    resolved = resolve_config(layers_map(), "base")
    with pytest.raises(ValueError, match="environment"):
        lint_config(resolved, environment=environment)


def test_non_resolved_input_rejected():
    with pytest.raises(TypeError):
        lint_config({"debug": True}, environment="production")  # type: ignore[arg-type]
