import copy
import unittest
from decimal import Decimal
from typing import Any

from repo_ready.arbos_dogfood_readiness_check import (
    CHECKS,
    DogfoodIssue,
    evaluate_dogfood_readiness,
    render_checklist,
)

# Built from parts so no complete key literal appears in the source.
SECRET = "aB3d" * 8
KEY = "ormk_" + "read_" + SECRET


def valid_config(visibility: str = "public repo") -> dict[str, Any]:
    return {
        "visibility": visibility,
        "openapi": {
            "openapi": "3.1.0",
            "info": {"title": "Bot Bridge", "version": "1.0.0"},
            "servers": [{"url": "https://bridge.example.test/v1"}, {"url": "http://localhost:8080"}],
            "components": {"securitySchemes": {"bridgeKey": {"type": "apiKey", "name": "X-Api-Key", "in": "header"}}},
            "security": [{"bridgeKey": []}],
            "paths": {"/health": {"get": {"responses": {"200": {"description": "reachable"}}}}},
        },
        "api_key": KEY,
        "spend": {
            "monthly_ceiling": "250.00",
            "per_job_ceiling": 25,
            "alert_at_percent": 80,
            "hard_stop": True,
            "spent_to_date": Decimal("10.50"),
        },
    }


def fields(config: dict[str, Any], **kwargs: Any) -> list[tuple[str, str]]:
    report = evaluate_dogfood_readiness(config, **kwargs)
    return [(issue.field, issue.message) for issue in report.issues]


class ValidConfigTest(unittest.TestCase):
    def test_public_repo_config_is_ready(self) -> None:
        report = evaluate_dogfood_readiness(valid_config())
        self.assertTrue(report.ok)
        self.assertEqual(report.visibility, "public repo")
        self.assertEqual(report.failed_checks(), [])

    def test_private_repo_config_is_ready(self) -> None:
        self.assertTrue(evaluate_dogfood_readiness(valid_config("private repo")).ok)

    def test_bearer_scheme_and_operation_security(self) -> None:
        config = valid_config("private repo")
        spec = config["openapi"]
        spec["components"]["securitySchemes"] = {"token": {"type": "http", "scheme": "Bearer"}}
        del spec["security"]
        spec["paths"]["/health"]["get"]["security"] = [{"token": []}]
        self.assertTrue(evaluate_dogfood_readiness(config).ok)

    def test_input_is_not_mutated_and_result_is_deterministic(self) -> None:
        config = valid_config()
        config["api_key"] = "bad"
        config["spend"]["hard_stop"] = False
        snapshot = copy.deepcopy(config)
        first = evaluate_dogfood_readiness(config)
        second = evaluate_dogfood_readiness(config)
        self.assertEqual(first, second)
        self.assertEqual(config, snapshot)
        self.assertEqual(list(first.issues), sorted(first.issues))


class InvalidInputTest(unittest.TestCase):
    def test_non_mapping_config_raises(self) -> None:
        for value in (None, [], "config", 3):
            with self.subTest(value=value), self.assertRaises(TypeError):
                evaluate_dogfood_readiness(value)  # type: ignore[arg-type]

    def test_malformed_required_operations_raise(self) -> None:
        for operations in ([("fetch", "/health")], [("get", "health")], [("get",)], ["get /health"]):
            with self.subTest(operations=operations), self.assertRaises(ValueError):
                evaluate_dogfood_readiness(valid_config(), required_operations=operations)  # type: ignore[arg-type]

    def test_empty_config_fails_every_check(self) -> None:
        report = evaluate_dogfood_readiness({})
        self.assertFalse(report.ok)
        self.assertIsNone(report.visibility)
        self.assertEqual(report.failed_checks(), list(CHECKS))

    def test_unknown_visibility(self) -> None:
        config = valid_config()
        config["visibility"] = "public"
        self.assertEqual(fields(config), [("visibility", 'must be "public repo" or "private repo"')])


class OpenApiTest(unittest.TestCase):
    def test_spec_must_be_mapping(self) -> None:
        config = valid_config()
        config["openapi"] = "openapi: 3.1.0"
        self.assertEqual(fields(config), [("openapi", "spec is missing or not a mapping")])

    def test_version_and_info(self) -> None:
        config = valid_config()
        config["openapi"]["openapi"] = "2.0"
        config["openapi"]["info"] = {"title": "  "}
        self.assertEqual(
            fields(config),
            [
                ("openapi.info.title", "is missing"),
                ("openapi.info.version", "is missing"),
                ("openapi.openapi", "must be an OpenAPI 3.x version string"),
            ],
        )

    def test_servers(self) -> None:
        config = valid_config()
        config["openapi"]["servers"] = [
            {"url": "http://bridge.example.test"},
            {"url": "ftp://bridge.example.test"},
            {"url": "/relative"},
            {},
            "https://bridge.example.test",
            {"url": "http://127.0.0.1:9000"},
        ]
        self.assertEqual(
            fields(config),
            [
                ("openapi.servers[0].url", "uses plain http for a non-loopback host"),
                ("openapi.servers[1].url", "must use https"),
                ("openapi.servers[2].url", "has no host"),
                ("openapi.servers[3].url", "is missing"),
                ("openapi.servers[4].url", "is missing"),
            ],
        )

    def test_no_servers(self) -> None:
        for servers in (None, [], {"url": "https://bridge.example.test"}):
            config = valid_config()
            config["openapi"]["servers"] = servers
            with self.subTest(servers=servers):
                self.assertEqual(fields(config), [("openapi.servers", "lists no servers")])

    def test_security_scheme_required(self) -> None:
        for schemes in (None, {}, {"basic": {"type": "http", "scheme": "basic"}}, {"k": {"type": "apiKey"}}):
            config = valid_config()
            config["openapi"]["components"]["securitySchemes"] = schemes
            with self.subTest(schemes=schemes):
                self.assertEqual(
                    fields(config),
                    [("openapi.components.securitySchemes", "declares no API key or bearer scheme")],
                )

    def test_required_operation_missing(self) -> None:
        config = valid_config()
        config["openapi"]["paths"] = {"/health": {"post": {"responses": {"200": {}}}}}
        self.assertEqual(fields(config), [("openapi.paths./health.get", "required operation is not defined")])

    def test_required_operation_needs_200(self) -> None:
        config = valid_config()
        config["openapi"]["paths"]["/health"]["get"]["responses"] = {"204": {}}
        self.assertEqual(fields(config), [("openapi.paths./health.get", "does not declare a 200 response")])

    def test_integer_response_code_is_accepted(self) -> None:
        config = valid_config()
        config["openapi"]["paths"]["/health"]["get"]["responses"] = {200: {}}
        self.assertEqual(fields(config), [])

    def test_custom_required_operations(self) -> None:
        config = valid_config()
        self.assertEqual(
            fields(config, required_operations=[("GET", "/health"), ("post", "/v1/jobs")]),
            [("openapi.paths./v1/jobs.post", "required operation is not defined")],
        )

    def test_private_repo_requires_secured_operations(self) -> None:
        message = "must require an API key or bearer scheme in a private repo"
        for security in (None, [], [{}], [{"bridgeKey": []}, {}], [{"unknown": []}]):
            config = valid_config("private repo")
            if security is None:
                del config["openapi"]["security"]
            else:
                config["openapi"]["paths"]["/health"]["get"]["security"] = security
            with self.subTest(security=security):
                self.assertEqual(fields(config), [("openapi.paths./health.get", message)])

    def test_public_repo_allows_anonymous_health(self) -> None:
        config = valid_config("public repo")
        config["openapi"]["paths"]["/health"]["get"]["security"] = []
        self.assertTrue(evaluate_dogfood_readiness(config).ok)


class ApiKeyTest(unittest.TestCase):
    def check(self, key: object) -> list[str]:
        config = valid_config()
        config["api_key"] = key
        return [message for field, message in fields(config) if field == "api_key"]

    def test_valid_scopes(self) -> None:
        for scope in ("read", "submit"):
            with self.subTest(scope=scope):
                self.assertEqual(self.check("ormk_" + scope + "_" + SECRET), [])

    def test_missing_key(self) -> None:
        for key in (None, "", 42):
            with self.subTest(key=key):
                self.assertEqual(self.check(key), ["is missing"])

    def test_whitespace(self) -> None:
        self.assertEqual(self.check(KEY + "\n"), ["has surrounding whitespace"])

    def test_malformed_shape(self) -> None:
        for key in ("ormk_" + SECRET, "ormk_read_" + SECRET + "!", "ORMK_read_" + SECRET, "ormk_read_"):
            with self.subTest(key=key):
                self.assertEqual(self.check(key), ["must have the form ormk_<scope>_<secret>"])

    def test_wrong_prefix(self) -> None:
        self.assertEqual(self.check("abcd_read_" + SECRET), ["must start with ormk_"])

    def test_admin_scope_is_too_broad(self) -> None:
        self.assertEqual(self.check("ormk_admin_" + SECRET), ["scope 'admin' is broader than dogfood allows"])

    def test_unknown_scope(self) -> None:
        self.assertEqual(self.check("ormk_all_" + SECRET), ["scope 'all' is not a known scope"])

    def test_secret_length(self) -> None:
        for secret in (SECRET[:-1], SECRET + "x"):
            with self.subTest(length=len(secret)):
                self.assertEqual(self.check("ormk_read_" + secret), ["secret must be 32 characters"])

    def test_messages_never_echo_the_key(self) -> None:
        for key in ("ormk_admin_" + SECRET, "abcd_read_" + SECRET, "ormk_read_" + SECRET[:-1]):
            config = valid_config()
            config["api_key"] = key
            rendered = render_checklist(evaluate_dogfood_readiness(config))
            with self.subTest(key=key):
                self.assertNotIn(SECRET[:-1], rendered)


class SpendTest(unittest.TestCase):
    def check(self, **overrides: Any) -> list[tuple[str, str]]:
        config = valid_config()
        for key, value in overrides.items():
            if value is ...:
                del config["spend"][key]
            else:
                config["spend"][key] = value
        return fields(config)

    def test_spend_must_be_mapping(self) -> None:
        config = valid_config()
        config["spend"] = [250]
        self.assertEqual(fields(config), [("spend", "guardrails are missing or not a mapping")])

    def test_missing_fields(self) -> None:
        self.assertEqual(
            self.check(monthly_ceiling=..., per_job_ceiling=..., alert_at_percent=..., hard_stop=...),
            [
                ("spend.alert_at_percent", "is missing"),
                ("spend.hard_stop", "must be enabled"),
                ("spend.monthly_ceiling", "is missing"),
                ("spend.per_job_ceiling", "is missing"),
            ],
        )

    def test_spent_to_date_is_optional(self) -> None:
        self.assertEqual(self.check(spent_to_date=...), [])

    def test_amount_types(self) -> None:
        message = "must be an integer, Decimal or decimal string"
        for value in (250.0, True, [250], None):
            with self.subTest(value=value):
                expected = "is missing" if value is None else message
                self.assertEqual(self.check(monthly_ceiling=value), [("spend.monthly_ceiling", expected)])

    def test_invalid_amounts(self) -> None:
        for value in ("abc", "", "NaN", "Infinity", Decimal("NaN")):
            with self.subTest(value=value):
                self.assertEqual(self.check(monthly_ceiling=value), [("spend.monthly_ceiling", "is not a valid amount")])

    def test_too_many_decimals(self) -> None:
        self.assertEqual(
            self.check(per_job_ceiling="1.005"),
            [("spend.per_job_ceiling", "has more than two decimal places")],
        )

    def test_non_positive_ceilings(self) -> None:
        self.assertEqual(
            self.check(monthly_ceiling="0", per_job_ceiling=-1),
            [("spend.monthly_ceiling", "must be positive"), ("spend.per_job_ceiling", "must be positive")],
        )

    def test_per_job_exceeds_monthly(self) -> None:
        self.assertEqual(self.check(per_job_ceiling="250.01"), [("spend.per_job_ceiling", "exceeds monthly_ceiling")])
        self.assertEqual(self.check(per_job_ceiling="250.00"), [])

    def test_alert_threshold(self) -> None:
        cases: list[tuple[object, str]] = [
            (0, "must be between 1 and 99"),
            (100, "must be between 1 and 99"),
            (80.0, "must be an integer"),
            (True, "must be an integer"),
            ("80", "must be an integer"),
        ]
        for value, message in cases:
            with self.subTest(value=value):
                self.assertEqual(self.check(alert_at_percent=value), [("spend.alert_at_percent", message)])
        for value in (1, 99):
            with self.subTest(value=value):
                self.assertEqual(self.check(alert_at_percent=value), [])

    def test_hard_stop_must_be_true(self) -> None:
        for value in (False, "yes", 1):
            with self.subTest(value=value):
                self.assertEqual(self.check(hard_stop=value), [("spend.hard_stop", "must be enabled")])

    def test_spent_to_date(self) -> None:
        self.assertEqual(self.check(spent_to_date="-0.01"), [("spend.spent_to_date", "must not be negative")])
        self.assertEqual(self.check(spent_to_date="250"), [("spend.spent_to_date", "has reached monthly_ceiling")])
        self.assertEqual(self.check(spent_to_date="249.99"), [])


class ReportTest(unittest.TestCase):
    def test_to_dict(self) -> None:
        config = valid_config("private repo")
        config["spend"]["hard_stop"] = False
        self.assertEqual(
            evaluate_dogfood_readiness(config).to_dict(),
            {
                "ok": False,
                "visibility": "private repo",
                "failed_checks": ["spend"],
                "issues": [{"check": "spend", "field": "spend.hard_stop", "message": "must be enabled"}],
            },
        )

    def test_issue_ordering(self) -> None:
        issues = [DogfoodIssue("spend", "b", "x"), DogfoodIssue("api_key", "a", "y")]
        self.assertEqual(sorted(issues)[0].check, "api_key")

    def test_render_ready(self) -> None:
        self.assertEqual(
            render_checklist(evaluate_dogfood_readiness(valid_config())),
            "# Graded dogfood readiness checklist (public repo)\n"
            "\n"
            "- [x] visibility\n"
            "- [x] openapi\n"
            "- [x] api_key\n"
            "- [x] spend\n"
            "\n"
            "Ready for dogfood.\n"
            "\n"
            "-- The Ormas team\n",
        )

    def test_render_not_ready(self) -> None:
        config = valid_config()
        config["visibility"] = None
        config["spend"]["alert_at_percent"] = 100
        rendered = render_checklist(evaluate_dogfood_readiness(config))
        self.assertIn("# Graded dogfood readiness checklist (unknown visibility)\n", rendered)
        self.assertIn("- [ ] visibility\n", rendered)
        self.assertIn("- [x] openapi\n", rendered)
        self.assertIn("- [ ] spend\n  - `spend.alert_at_percent`: must be between 1 and 99\n", rendered)
        self.assertTrue(rendered.endswith("Not ready for dogfood.\n\n-- The Ormas team\n"))


if __name__ == "__main__":
    unittest.main()
