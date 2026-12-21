"""Tests for the OpenAPI path and response-field breaking-change guard.

The guard protects the API contract of a public repo and of a private repo.
The fixtures below use the words "public repo", "private repo" and "Graded"
to make clear which contract each case protects; they carry no personal
names and no model or provider names.
"""

import copy
import json
import unittest

from repo_ready.openapi_breaking_diff_guard import (
    FINDING_KINDS,
    HTTP_METHODS,
    OpenApiDiffFinding,
    OpenApiDiffReport,
    checkOpenApiBreakingDiff,
)


def _spec(paths, **extra):
    return {
        "openapi": "3.0.3",
        "info": {"title": "public repo contract", "version": "1.0.0"},
        "paths": paths,
        **extra,
    }


def _object(properties, required=None, **extra):
    schema = {"type": "object", "properties": properties}
    if required is not None:
        schema["required"] = required
    schema.update(extra)
    return schema


def _json_body(schema):
    return {"content": {"application/json": {"schema": schema}}}


def _json_response(schema, description="ok"):
    return {"description": description, "content": {"application/json": {"schema": schema}}}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {
                    "200": _json_response(
                        _object({"id": {"type": "integer"}, "email": {"type": "string"}})
                    )
                },
            },
            "post": {
                "requestBody": _json_body(
                    _object(
                        {"email": {"type": "string"}, "name": {"type": "string"}},
                        required=["email"],
                    )
                ),
                "responses": {"201": {"description": "created"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {
                "responses": {
                    "200": {"description": "ok"},
                    "404": {"description": "missing"},
                }
            },
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    }
)


def _kinds(report):
    return [
        (finding.kind, finding.path, finding.method, finding.location, finding.name)
        for finding in report.findings
    ]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        report = checkOpenApiBreakingDiff(BASE, copy.deepcopy(BASE))
        self.assertEqual(report.findings, ())
        self.assertFalse(report.breaking)

    def test_identical_private_repo_contract(self) -> None:
        document = _spec(
            {"/internal/orders": {"get": {"responses": {"200": {"description": "ok"}}}}}
        )
        document["info"]["title"] = "private repo contract"
        report = checkOpenApiBreakingDiff(document, copy.deepcopy(document))
        self.assertEqual(report.findings, ())

    def test_empty_and_missing_paths(self) -> None:
        self.assertEqual(checkOpenApiBreakingDiff({}, {}).findings, ())
        self.assertEqual(
            checkOpenApiBreakingDiff(_spec({}), {"openapi": "3.0.3"}).findings, ()
        )
        self.assertEqual(
            checkOpenApiBreakingDiff({"paths": None}, {"paths": None}).findings, ()
        )

    def test_additions_are_not_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/orders"] = {
            "get": {"responses": {"200": {"description": "ok"}}}
        }
        after["paths"]["/health"]["get"]["responses"]["503"] = {"description": "down"}
        after["paths"]["/users"]["put"] = {"responses": {"200": {"description": "ok"}}}
        after["paths"]["/users"]["get"]["parameters"].append(
            {"name": "cursor", "in": "query"}
        )
        after["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]["properties"]["created_at"] = {"type": "string"}
        self.assertEqual(checkOpenApiBreakingDiff(BASE, after).findings, ())

    def test_non_operation_keys_are_ignored(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/health"]["summary"] = "health check"
        after["paths"]["/health"]["x-internal"] = {"owner": "platform"}
        self.assertEqual(checkOpenApiBreakingDiff(BASE, after).findings, ())

    def test_unrelated_top_level_sections_are_ignored(self) -> None:
        after = copy.deepcopy(BASE)
        after["servers"] = [{"url": "https://api.example.test"}]
        after["tags"] = [{"name": "users"}]
        self.assertEqual(checkOpenApiBreakingDiff(BASE, after).findings, ())


class TestRemovedRoutes(unittest.TestCase):
    def test_removed_path(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/health"]
        report = checkOpenApiBreakingDiff(BASE, after)
        self.assertTrue(report.breaking)
        self.assertEqual(report.to_dict()["breaking"], True)
        self.assertEqual(
            report.findings,
            (
                OpenApiDiffFinding(
                    "path_removed",
                    "/health",
                    None,
                    None,
                    None,
                    "path /health was removed",
                ),
            ),
        )

    def test_removed_path_does_not_report_its_operations(self) -> None:
        report = checkOpenApiBreakingDiff(BASE, _spec({}))
        self.assertEqual(
            [(f.kind, f.path) for f in report.findings],
            [
                ("path_removed", "/health"),
                ("path_removed", "/users"),
                ("path_removed", "/users/{id}"),
            ],
        )

    def test_removed_operation(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users"]["post"]
        report = checkOpenApiBreakingDiff(BASE, after)
        self.assertEqual(
            _kinds(report), [("operation_removed", "/users", "post", None, None)]
        )
        self.assertEqual(
            report.findings[0].message, "operation POST /users was removed"
        )

    def test_renamed_path_prefix_is_a_removed_path(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/accounts/{id}"] = after["paths"].pop("/users/{id}")
        report = checkOpenApiBreakingDiff(BASE, after)
        self.assertEqual(
            _kinds(report), [("path_removed", "/users/{id}", None, None, None)]
        )

    def test_renamed_template_parameter_is_the_same_route(self) -> None:
        before = _spec(
            {"/users/{id}": {"get": {"responses": {"200": {"description": "ok"}}}}}
        )
        after = _spec(
            {"/users/{userId}": {"get": {"responses": {"200": {"description": "ok"}}}}}
        )
        self.assertEqual(checkOpenApiBreakingDiff(before, after).findings, ())

    def test_literal_segments_compare_case_insensitively(self) -> None:
        before = _spec(
            {"/Users": {"get": {"responses": {"200": {"description": "ok"}}}}}
        )
        after = _spec(
            {"/users": {"get": {"responses": {"200": {"description": "ok"}}}}}
        )
        self.assertEqual(checkOpenApiBreakingDiff(before, after).findings, ())

    def test_removed_operation_on_renamed_template_uses_the_declared_path(self) -> None:
        before = _spec(
            {"/users/{id}": {"get": {"responses": {"200": {"description": "ok"}}}}}
        )
        after = _spec({"/users/{slug}": {"put": {"responses": {"200": {"description": "ok"}}}}})
        report = checkOpenApiBreakingDiff(before, after)
        self.assertEqual(
            _kinds(report), [("operation_removed", "/users/{id}", "get", None, None)]
        )

    def test_webhook_removal_is_reported(self) -> None:
        before = _spec(
            {},
            webhooks={
                "newOrder": {
                    "post": {"responses": {"200": {"description": "processed"}}}
                }
            },
        )
        after = _spec({}, webhooks={})
        report = checkOpenApiBreakingDiff(before, after)
        self.assertEqual(
            _kinds(report), [("path_removed", "/newOrder", None, None, None)]
        )


class TestStatusCodes(unittest.TestCase):
    def test_removed_status_code(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users/{id}"]["get"]["responses"]["404"]
        report = checkOpenApiBreakingDiff(BASE, after)
        self.assertEqual(
            _kinds(report),
            [
                ("status_code_changed", "/users/{id}", "get", None, "404"),
                ("response_removed", "/users/{id}", "get", "status", "404"),
            ],
        )
        self.assertTrue(
            any("no longer declares status code 404" in f.message for f in report.findings)
        )

    def test_returned_response_removed(self) -> None:
        before = _spec(
            {"/orders": {"get": {"responses": {"201": {"description": "created"}}}}}
        )
        after = _spec(
            {"/orders": {"get": {"responses": {"200": {"description": "ok"}}}}}
        )
        report = checkOpenApiBreakingDiff(before, after)
        self.assertEqual(
            _kinds(report),
            [
                ("status_code_changed", "/orders", "get", None, "201"),
                ("response_removed", "/orders", "get", "status", "201"),
            ],
        )

    def test_new_status_code_is_compatible(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/health"]["get"]["responses"]["429"] = {"description": "slow down"}
        self.assertEqual(checkOpenApiBreakingDiff(BASE, after).findings, ())

    def test_status_code_spelled_as_a_number(self) -> None:
        before = _spec({"/ping": {"get": {"responses": {200: {"description": "ok"}}}}})
        after = _spec({"/ping": {"get": {"responses": {}}}})
        self.assertEqual(
            _kinds(checkOpenApiBreakingDiff(before, after)),
            [
                ("status_code_changed", "/ping", "get", None, "200"),
                ("response_removed", "/ping", "get", "status", "200"),
            ],
        )

    def test_status_codes_from_path_item_apply_to_every_operation(self) -> None:
        before = _spec(
            {
                "/a": {
                    "responses": {"200": {"description": "ok"}, "404": {"description": "missing"}},
                    "get": {},
                    "put": {},
                }
            }
        )
        after = copy.deepcopy(before)
        del after["paths"]["/a"]["responses"]["404"]
        self.assertEqual(
            _kinds(checkOpenApiBreakingDiff(before, after)),
            [
                ("status_code_changed", "/a", "get", None, "404"),
                ("response_removed", "/a", "get", "status", "404"),
                ("status_code_changed", "/a", "put", None, "404"),
                ("response_removed", "/a", "put", "status", "404"),
            ],
        )

    def test_operation_responses_override_path_item_responses(self) -> None:
        before = _spec(
            {
                "/a": {
                    "responses": {"200": {"description": "ok"}, "404": {"description": "missing"}},
                    "get": {"responses": {"200": {"description": "ok"}}},
                }
            }
        )
        after = _spec({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        self.assertEqual(checkOpenApiBreakingDiff(before, after).findings, ())

    def test_x_status_code_extension_declares_status_codes(self) -> None:
        before = _spec(
            {"/a": {"get": {"responses": {"200": {"description": "ok"}}, "x-status-code": ["202"]}}}
        )
        after = copy.deepcopy(before)
        after["paths"]["/a"]["get"]["x-status-code"] = []
        report = checkOpenApiBreakingDiff(before, after)
        self.assertEqual(
            _kinds(report),
            [("status_code_changed", "/a", "get", None, "202")],
        )

    def test_wildcard_status_code_is_matched(self) -> None:
        both = _spec(
            {
                "/a": {
                    "get": {
                        "responses": {
                            "200": {"description": "ok"},
                            "2XX": {"description": "ok"},
                        }
                    }
                }
            }
        )
        concrete_only = _spec({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        self.assertEqual(checkOpenApiBreakingDiff(both, concrete_only).findings, ())
        self.assertEqual(checkOpenApiBreakingDiff(concrete_only, both).findings, ())
        narrowed = _spec({"/a": {"get": {"responses": {"201": {"description": "made"}}}}})
        report = checkOpenApiBreakingDiff(both, narrowed)
        self.assertEqual(
            _kinds(report),
            [
                ("status_code_changed", "/a", "get", None, "200"),
                ("response_removed", "/a", "get", "status", "200"),
            ],
        )

    def test_removed_operation_does_not_repeat_its_status_codes(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/health"]["get"]
        self.assertEqual(
            _kinds(checkOpenApiBreakingDiff(BASE, after)),
            [("operation_removed", "/health", "get", None, None)],
        )

    def test_response_kept_while_status_code_stops_being_declared(self) -> None:
        before = _spec(
            {"/a": {"get": {"responses": {"200": {"description": "ok"}, "201": {"description": "made"}}}}}
        )
        after = copy.deepcopy(before)
        del after["paths"]["/a"]["get"]["responses"]["201"]
        after["paths"]["/a"]["get"]["x-status-code"] = ["201"]
        report = checkOpenApiBreakingDiff(before, after)
        self.assertEqual(
            _kinds(report),
            [("response_removed", "/a", "get", "status", "201")],
        )


class TestResponseFields(unittest.TestCase):
    def test_removed_response_field(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]["properties"]["email"]
        report = checkOpenApiBreakingDiff(BASE, after)
        self.assertEqual(
            _kinds(report),
            [("response_field_removed", "/users", "get", "application/json", "email")],
        )
        self.assertEqual(
            report.findings[0].message,
            "response 200 of operation GET /users no longer declares field 'email'",
        )

    def test_response_field_became_optional_is_a_removed_field(self) -> None:
        before = _spec(
            {
                "/users": {
                    "get": {
                        "responses": {
                            "200": _json_response(
                                _object({"id": {"type": "integer"}}, required=["id"])
                            )
                        }
                    }
                }
            }
        )
        after = copy.deepcopy(before)
        del after["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]["required"]
        self.assertEqual(
            _kinds(checkOpenApiBreakingDiff(before, after)),
            [("response_field_removed", "/users", "get", "application/json", "id")],
        )

    def test_nested_response_field_is_named_by_its_dotted_path(self) -> None:
        before = _spec(
            {
                "/users": {
                    "get": {
                        "responses": {
                            "200": _json_response(
                                _object(
                                    {
                                        "address": _object(
                                            {"city": {"type": "string"}, "zip": {"type": "string"}}
                                        )
                                    }
                                )
                            )
                        }
                    }
                }
            }
        )
        after = copy.deepcopy(before)
        del after["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]["properties"]["address"]["properties"]["city"]
        report = checkOpenApiBreakingDiff(before, after)
        self.assertEqual(
            _kinds(report),
            [("response_field_removed", "/users", "get", "application/json", "address.city")],
        )

    def test_response_field_type_change(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]["properties"]["id"]["type"] = "string"
        report = checkOpenApiBreakingDiff(BASE, after)
        self.assertEqual(
            _kinds(report),
            [("response_field_type_changed", "/users", "get", "application/json", "id")],
        )

    def test_widening_response_field_type_is_compatible(self) -> None:
        before = _spec(
            {
                "/users": {
                    "get": {
                        "responses": {
                            "200": _json_response(_object({"id": {"type": "integer"}}))
                        }
                    }
                }
            }
        )
        after = copy.deepcopy(before)
        after["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]["properties"]["id"]["type"] = "number"
        self.assertEqual(checkOpenApiBreakingDiff(before, after).findings, ())

    def test_response_field_enum_narrowed(self) -> None:
        before = _spec(
            {
                "/users": {
                    "get": {
                        "responses": {
                            "200": _json_response(
                                _object(
                                    {
                                        "status": {
                                            "type": "string",
                                            "enum": ["active", "paused", "gone"],
                                        }
                                    }
                                )
                            )
                        }
                    }
                }
            }
        )
        after = copy.deepcopy(before)
        after["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]["properties"]["status"]["enum"] = ["active", "gone"]
        report = checkOpenApiBreakingDiff(before, after)
        self.assertEqual(
            _kinds(report),
            [("response_field_enum_narrowed", "/users", "get", "application/json", "status")],
        )

    def test_response_array_item_field_removed(self) -> None:
        before = _spec(
            {
                "/users": {
                    "get": {
                        "responses": {
                            "200": _json_response(
                                {
                                    "type": "array",
                                    "items": _object({"id": {"type": "integer"}}),
                                }
                            )
                        }
                    }
                }
            }
        )
        after = copy.deepcopy(before)
        del after["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]["items"]["properties"]["id"]
        self.assertEqual(
            _kinds(checkOpenApiBreakingDiff(before, after)),
            [("response_field_removed", "/users", "get", "application/json", "[].id")],
        )

    def test_response_scalar_type_change(self) -> None:
        before = _spec(
            {
                "/ping": {
                    "get": {
                        "responses": {
                            "200": _json_response({"type": "string"})
                        }
                    }
                }
            }
        )
        after = copy.deepcopy(before)
        after["paths"]["/ping"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]["type"] = "integer"
        self.assertEqual(
            _kinds(checkOpenApiBreakingDiff(before, after)),
            [("response_field_type_changed", "/ping", "get", "application/json", None)],
        )

    def test_removed_response_media_type(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]
        report = checkOpenApiBreakingDiff(BASE, after)
        self.assertEqual(
            _kinds(report), [("response_body_removed", "/users", "get", "response", "200")]
        )

    def test_removed_response_body(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users"]["get"]["responses"]["200"]["content"]
        report = checkOpenApiBreakingDiff(BASE, after)
        self.assertEqual(
            _kinds(report), [("response_body_removed", "/users", "get", "response", "200")]
        )

    def test_swagger2_response_schema_and_headers(self) -> None:
        before = {
            "swagger": "2.0",
            "info": {"title": "Graded contract", "version": "1"},
            "paths": {
                "/users": {
                    "get": {
                        "responses": {
                            "200": {
                                "description": "ok",
                                "schema": _object(
                                    {"id": {"type": "integer"}, "name": {"type": "string"}}
                                ),
                                "headers": {"X-Rate-Limit": {"type": "integer"}},
                            }
                        }
                    }
                }
            },
        }
        after = copy.deepcopy(before)
        del after["paths"]["/users"]["get"]["responses"]["200"]["schema"]["properties"]["name"]
        del after["paths"]["/users"]["get"]["responses"]["200"]["headers"]["X-Rate-Limit"]
        report = checkOpenApiBreakingDiff(before, after)
        self.assertEqual(
            _kinds(report),
            [
                ("response_field_removed", "/users", "get", "header", "X-Rate-Limit"),
                ("response_field_removed", "/users", "get", "response", "name"),
            ],
        )


class TestRequestSchemas(unittest.TestCase):
    def test_new_required_request_field(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["required"].append("name")
        report = checkOpenApiBreakingDiff(BASE, after)
        self.assertEqual(
            _kinds(report),
            [("request_field_became_required", "/users", "post", "application/json", "name")],
        )

    def test_newly_declared_required_request_field(self) -> None:
        after = copy.deepcopy(BASE)
        schema = after["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["properties"]["tenant"] = {"type": "string"}
        schema["required"].append("tenant")
        self.assertEqual(
            _kinds(checkOpenApiBreakingDiff(BASE, after)),
            [("request_field_became_required", "/users", "post", "application/json", "tenant")],
        )

    def test_removed_request_field(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["name"]
        report = checkOpenApiBreakingDiff(BASE, after)
        self.assertEqual(
            _kinds(report),
            [("request_field_removed", "/users", "post", "application/json", "name")],
        )

    def test_removed_required_request_field_is_reported_once(self) -> None:
        after = copy.deepcopy(BASE)
        schema = after["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        del schema["properties"]["email"]
        schema["required"] = []
        report = checkOpenApiBreakingDiff(BASE, after)
        self.assertEqual(
            _kinds(report),
            [("request_field_removed", "/users", "post", "application/json", "email")],
        )

    def test_request_field_type_change(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["email"]["type"] = "integer"
        report = checkOpenApiBreakingDiff(BASE, after)
        self.assertEqual(
            _kinds(report),
            [("request_field_type_changed", "/users", "post", "application/json", "email")],
        )

    def test_widening_request_field_type_is_compatible(self) -> None:
        before = copy.deepcopy(BASE)
        before["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["email"]["type"] = "integer"
        after = copy.deepcopy(before)
        after["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["email"]["type"] = "number"
        self.assertEqual(checkOpenApiBreakingDiff(before, after).findings, ())

    def test_request_field_enum_narrowed(self) -> None:
        before = copy.deepcopy(BASE)
        before["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["role"] = {"type": "string", "enum": ["user", "admin"]}
        after = copy.deepcopy(before)
        after["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["role"]["enum"] = ["user"]
        self.assertEqual(
            _kinds(checkOpenApiBreakingDiff(before, after)),
            [("request_field_enum_narrowed", "/users", "post", "application/json", "role")],
        )

    def test_added_max_length_is_a_tightened_request(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["name"]["maxLength"] = 64
        report = checkOpenApiBreakingDiff(BASE, after)
        self.assertEqual(
            _kinds(report),
            [("request_constraint_tightened", "/users", "post", "application/json", "name")],
        )
        self.assertIn("maxLength was added as 64", report.findings[0].message)

    def test_raised_lower_bound_is_a_tightened_request(self) -> None:
        before = copy.deepcopy(BASE)
        before["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["age"] = {"type": "integer", "minimum": 0}
        after = copy.deepcopy(before)
        after["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["age"]["minimum"] = 18
        report = checkOpenApiBreakingDiff(before, after)
        self.assertEqual(
            _kinds(report),
            [("request_constraint_tightened", "/users", "post", "application/json", "age")],
        )
        self.assertIn("minimum was raised from 0 to 18", report.findings[0].message)

    def test_lowered_upper_bound_is_a_tightened_request(self) -> None:
        before = copy.deepcopy(BASE)
        before["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["age"] = {"type": "integer", "maximum": 200}
        after = copy.deepcopy(before)
        after["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["age"]["maximum"] = 120
        self.assertEqual(
            _kinds(checkOpenApiBreakingDiff(before, after)),
            [("request_constraint_tightened", "/users", "post", "application/json", "age")],
        )

    def test_relaxed_bounds_are_compatible(self) -> None:
        before = copy.deepcopy(BASE)
        schema = before["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["properties"]["name"].update({"minLength": 2, "maxLength": 20})
        schema["properties"]["age"] = {"type": "integer", "minimum": 18, "maximum": 120}
        after = copy.deepcopy(before)
        schema = after["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["properties"]["name"].update({"minLength": 1, "maxLength": 40})
        schema["properties"]["age"].update({"minimum": 0, "maximum": 150})
        self.assertEqual(checkOpenApiBreakingDiff(before, after).findings, ())

    def test_pattern_and_unique_items_are_tightened_requests(self) -> None:
        before = copy.deepcopy(BASE)
        before["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["tags"] = {"type": "array", "items": {"type": "string"}}
        after = copy.deepcopy(before)
        schema = after["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["properties"]["name"]["pattern"] = "^[a-z]+$"
        schema["properties"]["tags"]["uniqueItems"] = True
        self.assertEqual(
            _kinds(checkOpenApiBreakingDiff(before, after)),
            [
                ("request_constraint_tightened", "/users", "post", "application/json", "name"),
                ("request_constraint_tightened", "/users", "post", "application/json", "tags"),
            ],
        )

    def test_request_array_item_is_named_with_brackets(self) -> None:
        before = copy.deepcopy(BASE)
        before["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["tags"] = {
            "type": "array",
            "items": {"type": "string", "maxLength": 20},
        }
        after = copy.deepcopy(before)
        after["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["tags"]["items"]["maxLength"] = 10
        self.assertEqual(
            _kinds(checkOpenApiBreakingDiff(before, after)),
            [
                (
                    "request_constraint_tightened",
                    "/users",
                    "post",
                    "application/json",
                    "tags[]",
                )
            ],
        )

    def test_nested_request_field_is_named_by_its_dotted_path(self) -> None:
        before = copy.deepcopy(BASE)
        schema = before["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["properties"]["address"] = _object({"city": {"type": "string"}})
        after = copy.deepcopy(before)
        schema = after["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["properties"]["address"]["properties"]["city"]["maxLength"] = 5
        self.assertEqual(
            _kinds(checkOpenApiBreakingDiff(before, after)),
            [
                (
                    "request_constraint_tightened",
                    "/users",
                    "post",
                    "application/json",
                    "address.city",
                )
            ],
        )

    def test_optional_request_body_becoming_required(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["post"]["requestBody"]["required"] = True
        self.assertEqual(
            _kinds(checkOpenApiBreakingDiff(BASE, after)),
            [("request_body_required", "/users", "post", "request", None)],
        )

    def test_removed_request_body(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users"]["post"]["requestBody"]
        self.assertEqual(
            _kinds(checkOpenApiBreakingDiff(BASE, after)),
            [("request_body_removed", "/users", "post", "request", None)],
        )

    def test_request_body_media_type_change(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["post"]["requestBody"]["content"] = {
            "application/xml": {"schema": {"type": "object"}}
        }
        self.assertEqual(
            _kinds(checkOpenApiBreakingDiff(BASE, after)),
            [
                (
                    "request_body_type_changed",
                    "/users",
                    "post",
                    "application/json",
                    None,
                )
            ],
        )

    def test_switching_to_another_json_media_type_is_compatible(self) -> None:
        after = copy.deepcopy(BASE)
        body = after["paths"]["/users"]["post"]["requestBody"]["content"]
        body["application/problem+json"] = body.pop("application/json")
        self.assertEqual(checkOpenApiBreakingDiff(BASE, after).findings, ())


class TestParameters(unittest.TestCase):
    def test_optional_parameter_becoming_required(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = checkOpenApiBreakingDiff(BASE, after)
        self.assertEqual(
            _kinds(report),
            [("required_parameter_added", "/users", "get", "query", "limit")],
        )
        self.assertEqual(
            report.findings[0].message,
            "operation GET /users now requires query parameter 'limit'",
        )

    def test_new_required_parameter(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/health"]["get"]["parameters"] = [
            {"name": "X-Api-Key", "in": "header", "required": True}
        ]
        self.assertEqual(
            _kinds(checkOpenApiBreakingDiff(BASE, after)),
            [("required_parameter_added", "/health", "get", "header", "X-Api-Key")],
        )

    def test_new_optional_parameter_is_compatible(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"].append(
            {"name": "page", "in": "query"}
        )
        self.assertEqual(checkOpenApiBreakingDiff(BASE, after).findings, ())

    def test_path_parameter_is_always_required(self) -> None:
        before = _spec({"/a/{id}": {"get": {}}})
        after = _spec(
            {"/a/{id}": {"get": {"parameters": [{"name": "id", "in": "path"}]}}}
        )
        self.assertEqual(checkOpenApiBreakingDiff(before, after).findings, ())
        same = _spec(
            {
                "/a/{id}": {
                    "get": {
                        "parameters": [{"name": "id", "in": "path"}],
                        "responses": {"200": {"description": "ok"}},
                    }
                }
            }
        )
        explicit = copy.deepcopy(same)
        explicit["paths"]["/a/{id}"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(checkOpenApiBreakingDiff(same, explicit).findings, ())

    def test_parameter_removed_or_moved(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users"]["get"]["parameters"][0]
        self.assertEqual(
            _kinds(checkOpenApiBreakingDiff(BASE, after)),
            [("parameter_mode_changed", "/users", "get", "query", "limit")],
        )
        moved = copy.deepcopy(BASE)
        moved["paths"]["/users"]["get"]["parameters"][0]["in"] = "header"
        self.assertEqual(
            _kinds(checkOpenApiBreakingDiff(BASE, moved)),
            [("parameter_mode_changed", "/users", "get", "query", "limit")],
        )

    def test_parameter_enum_value_removed(self) -> None:
        before = _spec(
            {
                "/users": {
                    "get": {
                        "parameters": [
                            {
                                "name": "sort",
                                "in": "query",
                                "schema": {"type": "string", "enum": ["asc", "desc"]},
                            }
                        ],
                        "responses": {"200": {"description": "ok"}},
                    }
                }
            }
        )
        after = copy.deepcopy(before)
        after["paths"]["/users"]["get"]["parameters"][0]["schema"]["enum"] = ["asc"]
        self.assertEqual(
            _kinds(checkOpenApiBreakingDiff(before, after)),
            [("enum_removed", "/users", "get", "query", "sort")],
        )

    def test_path_item_parameter_change_applies_to_every_operation(self) -> None:
        before = _spec(
            {
                "/a": {
                    "parameters": [{"name": "tenant", "in": "query"}],
                    "get": {"responses": {"200": {"description": "ok"}}},
                    "put": {"responses": {"200": {"description": "ok"}}},
                }
            }
        )
        after = copy.deepcopy(before)
        after["paths"]["/a"]["parameters"][0]["required"] = True
        self.assertEqual(
            _kinds(checkOpenApiBreakingDiff(before, after)),
            [
                ("required_parameter_added", "/a", "get", "query", "tenant"),
                ("required_parameter_added", "/a", "put", "query", "tenant"),
            ],
        )

    def test_operation_parameter_overrides_path_item_parameter(self) -> None:
        before = _spec({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        after = _spec(
            {
                "/a": {
                    "parameters": [{"name": "tenant", "in": "query", "required": True}],
                    "get": {
                        "parameters": [{"name": "tenant", "in": "query", "required": False}],
                        "responses": {"200": {"description": "ok"}},
                    },
                }
            }
        )
        self.assertEqual(checkOpenApiBreakingDiff(before, after).findings, ())


class TestReferences(unittest.TestCase):
    def _with_user(self, user, path_schema=None):
        return _spec(
            {
                "/users": {
                    "get": {
                        "responses": {
                            "200": {
                                "description": "ok",
                                "content": {
                                    "application/json": {
                                        "schema": path_schema
                                        or {"$ref": "#/components/schemas/User"}
                                    }
                                },
                            }
                        }
                    }
                }
            },
            components={"schemas": {"User": user}},
        )

    def test_response_field_removed_behind_ref(self) -> None:
        before = self._with_user(
            _object({"id": {"type": "integer"}, "name": {"type": "string"}})
        )
        after = self._with_user(_object({"id": {"type": "integer"}}))
        self.assertEqual(
            _kinds(checkOpenApiBreakingDiff(before, after)),
            [("response_field_removed", "/users", "get", "application/json", "name")],
        )

    def test_response_type_change_behind_ref(self) -> None:
        before = self._with_user(_object({"id": {"type": "integer"}}))
        after = self._with_user(_object({"id": {"type": "string"}}))
        self.assertEqual(
            _kinds(checkOpenApiBreakingDiff(before, after)),
            [("response_field_type_changed", "/users", "get", "application/json", "id")],
        )

    def test_recursive_ref_is_not_an_error(self) -> None:
        before = _spec(
            {
                "/nodes": {
                    "get": {
                        "responses": {
                            "200": {
                                "description": "ok",
                                "content": {
                                    "application/json": {
                                        "schema": {"$ref": "#/components/schemas/Node"}
                                    }
                                },
                            }
                        }
                    }
                }
            },
            components={
                "schemas": {
                    "Node": _object(
                        {
                            "value": {"type": "integer"},
                            "next": {"$ref": "#/components/schemas/Node"},
                        }
                    )
                }
            },
        )
        self.assertEqual(checkOpenApiBreakingDiff(before, copy.deepcopy(before)).findings, ())
        after = copy.deepcopy(before)
        del after["components"]["schemas"]["Node"]["properties"]["value"]
        self.assertEqual(
            _kinds(checkOpenApiBreakingDiff(before, after)),
            [("response_field_removed", "/nodes", "get", "application/json", "value")],
        )

    def test_request_schema_behind_ref(self) -> None:
        def document(body_schema):
            return _spec(
                {
                    "/orders": {
                        "post": {
                            "requestBody": _json_body(
                                {"$ref": "#/components/schemas/OrderInput"}
                            ),
                            "responses": {"201": {"description": "created"}},
                        }
                    }
                },
                components={"schemas": {"OrderInput": body_schema}},
            )

        before = document(_object({"sku": {"type": "string"}}, required=["sku"]))
        after = document(
            _object(
                {"sku": {"type": "string", "maxLength": 8}, "qty": {"type": "integer"}},
                required=["sku", "qty"],
            )
        )
        self.assertEqual(
            _kinds(checkOpenApiBreakingDiff(before, after)),
            [
                ("request_field_became_required", "/orders", "post", "application/json", "qty"),
                ("request_constraint_tightened", "/orders", "post", "application/json", "sku"),
            ],
        )

    def test_broken_refs_raise(self) -> None:
        before = _spec(
            {
                "/a": {
                    "get": {
                        "responses": {
                            "200": {
                                "description": "ok",
                                "content": {
                                    "application/json": {
                                        "schema": {
                                            "type": "object",
                                            "properties": {"id": {"type": "integer"}},
                                        }
                                    }
                                },
                            }
                        }
                    }
                }
            }
        )
        for ref, extra in (
            ("#/components/schemas/Missing", {}),
            ("other.json#/User", {}),
        ):
            after = _spec(
                {
                    "/a": {
                        "get": {
                            "responses": {
                                "200": {
                                    "description": "ok",
                                    "content": {
                                        "application/json": {"schema": {"$ref": ref}}
                                    },
                                }
                            }
                        }
                    }
                },
                **extra,
            )
            with self.subTest(ref=ref), self.assertRaises(ValueError):
                checkOpenApiBreakingDiff(before, after)

    def test_inline_schema_moved_behind_ref(self) -> None:
        before = _spec(
            {
                "/a": {
                    "get": {
                        "responses": {
                            "200": {
                                "description": "ok",
                                "content": {
                                    "application/json": {
                                        "schema": {
                                            "type": "object",
                                            "properties": {"id": {"type": "integer"}},
                                        }
                                    }
                                },
                            }
                        }
                    }
                }
            }
        )
        after = _spec(
            {
                "/a": {
                    "get": {
                        "responses": {
                            "200": {
                                "description": "ok",
                                "content": {
                                    "application/json": {
                                        "schema": {"$ref": "#/components/schemas/User"}
                                    }
                                },
                            }
                        }
                    }
                }
            },
            components={"schemas": {"User": {"type": "object", "properties": {}}}},
        )
        self.assertEqual(
            _kinds(checkOpenApiBreakingDiff(before, after)),
            [("response_field_type_changed", "/a", "get", "application/json", None)],
        )


class TestInputsAndOrdering(unittest.TestCase):
    def test_accepts_json_text_and_bytes(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/health"]
        expected = checkOpenApiBreakingDiff(BASE, after)
        self.assertEqual(
            checkOpenApiBreakingDiff(json.dumps(BASE), json.dumps(after).encode()),
            expected,
        )

    def test_does_not_mutate_inputs(self) -> None:
        before = copy.deepcopy(BASE)
        after = copy.deepcopy(BASE)
        del after["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["name"]
        checkOpenApiBreakingDiff(before, after)
        self.assertEqual(before, BASE)

    def test_order_is_deterministic(self) -> None:
        before = _spec(
            {
                "/b": {
                    "post": {"responses": {"201": {"description": "ok"}}},
                    "get": {"responses": {"200": {"description": "ok"}}},
                },
                "/a": {
                    "get": {"responses": {"200": {"description": "ok"}, "404": {"description": "no"}}},
                    "delete": {"responses": {"204": {"description": "ok"}}},
                },
                "/c": {"get": {"responses": {"200": {"description": "ok"}}}},
            }
        )
        after = _spec(
            {
                "/a": {"get": {"responses": {"200": {"description": "ok"}}}, "delete": {}},
                "/b": {"get": {"responses": {"200": {"description": "ok"}}}},
            }
        )
        report = checkOpenApiBreakingDiff(before, after)
        expected = [
            ("status_code_changed", "/a", "get", None, "404"),
            ("response_removed", "/a", "get", "status", "404"),
            ("status_code_changed", "/a", "delete", None, "204"),
            ("response_removed", "/a", "delete", "status", "204"),
            ("operation_removed", "/b", "post", None, None),
            ("path_removed", "/c", None, None, None),
        ]
        self.assertEqual(_kinds(report), expected)

        reordered = _spec(dict(reversed(list(before["paths"].items()))))
        self.assertEqual(_kinds(checkOpenApiBreakingDiff(reordered, after)), expected)

    def test_finding_kinds_and_constants(self) -> None:
        self.assertEqual(HTTP_METHODS[0], "get")
        self.assertIn("path_removed", FINDING_KINDS)
        self.assertIn("status_code_changed", FINDING_KINDS)
        self.assertIn("response_field_removed", FINDING_KINDS)
        self.assertIn("required_parameter_added", FINDING_KINDS)

    def test_report_to_dict(self) -> None:
        report = OpenApiDiffReport(
            (OpenApiDiffFinding("path_removed", "/a", None, None, None, "path /a was removed"),)
        )
        self.assertTrue(report.breaking)
        self.assertEqual(
            report.to_dict(),
            {
                "breaking": True,
                "findings": [
                    {
                        "kind": "path_removed",
                        "path": "/a",
                        "method": None,
                        "location": None,
                        "name": None,
                        "message": "path /a was removed",
                    }
                ],
            },
        )
        self.assertEqual(report.findings[0].to_dict(), report.to_dict()["findings"][0])

    def test_empty_report_is_not_breaking(self) -> None:
        self.assertFalse(OpenApiDiffReport(()).breaking)
        self.assertEqual(OpenApiDiffReport(()).to_dict(), {"breaking": False, "findings": []})

    def test_invalid_documents(self) -> None:
        with self.assertRaises(ValueError):
            checkOpenApiBreakingDiff("{not json", {})
        with self.assertRaises(TypeError):
            checkOpenApiBreakingDiff([], {})
        with self.assertRaises(TypeError):
            checkOpenApiBreakingDiff({}, None)
        for bad in (
            {"paths": []},
            {"paths": {"/a": "nope"}},
            {"paths": {"/a": {"get": []}}},
            {"paths": {"/a": {"get": {"responses": {"abc": {"description": "ok"}}}}}},
            {"paths": {"/a": {"get": {"parameters": {}}}}},
            {"paths": {"/a": {"get": {"parameters": ["x"]}}}},
            {"paths": {"/a": {"get": {"parameters": [{"name": "x"}]}}}},
            {"paths": {"/a": {"get": {"responses": {"200": {"description": "ok", "content": []}}}}}},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                checkOpenApiBreakingDiff(
                    {"paths": {"/a": {"get": {"responses": {"200": {"description": "ok"}}}}}},
                    bad,
                )


if __name__ == "__main__":
    unittest.main()
