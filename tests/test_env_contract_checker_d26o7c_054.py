from repo_ready.env_contract_checker_d26o7c_054 import (
    parse_env_example,
    validate_environment,
)

def test_parse_comments_quotes_and_annotations():
    contract = parse_env_example(
        """
        # comment
        PORT="8080" # type: int
        DEBUG=true # type: bool
        SITE='https://example.test' # type: url
        PASSWORD=placeholder # type: secret
        """
    )
    assert contract["PORT"].example == "8080"
    assert contract["PORT"].type == "int"
    assert contract["SITE"].example == "https://example.test"
    assert contract["PASSWORD"].sensitive

def test_valid_configuration():
    contract = parse_env_example(
        "PORT=8080 # type: int\nDEBUG=false # type: bool\nSITE=https://example.test # type: url"
    )
    result = validate_environment(contract, {"PORT": "8080", "DEBUG": "false", "SITE": "https://example.test"})
    assert result.valid
    assert result.errors == ()

def test_missing_and_extra_keys():
    contract = parse_env_example("PORT=8080\nHOST=localhost")
    result = validate_environment(contract, {"PORT": "8080", "DEBUG": "1"})
    assert result.missing == ("HOST",)
    assert result.extra == ("DEBUG",)
    assert not result.valid

def test_type_errors():
    contract = parse_env_example(
        "PORT=8080 # type: int\nDEBUG=true # type: bool\nSITE=https://example.test # type: url"
    )
    result = validate_environment(
        contract,
        {"PORT": "not-a-number", "DEBUG": "perhaps", "SITE": "not a url"},
    )
    assert len(result.type_errors) == 3
    assert not result.valid

def test_secret_values_are_masked_in_diagnostics():
    contract = parse_env_example("API_TOKEN=placeholder # type: secret")
    result = validate_environment(contract, {"API_TOKEN": "super-secret-value"})
    assert result.valid

    bad_contract = parse_env_example("API_TOKEN=placeholder # type: secret")
    bad_result = validate_environment(bad_contract, {"API_TOKEN": 12345})
    rendered = "\n".join(bad_result.errors)
    assert "12345" not in rendered
    assert "***" in rendered

def test_sensitive_name_is_masked_even_without_annotation():
    contract = parse_env_example("DATABASE_PASSWORD=placeholder")
    result = validate_environment(contract, {"DATABASE_PASSWORD": 9876})
    assert "9876" not in str(result)
    assert "***" in str(result)
