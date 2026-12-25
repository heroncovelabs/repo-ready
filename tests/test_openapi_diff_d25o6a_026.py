import copy
import unittest

from repo_ready.openapi_diff_d25o6a_026 import (
    BREAKING,
    NON_BREAKING,
    Change,
    diff_openapi,
)


def _base() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [
                        {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                    ],
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "array",
                                        "items": {"$ref": "#/components/schemas/User"},
                                    }
                                }
                            }
                        }
                    },
                },
                "post": {
                    "requestBody": {
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["name"],
                                    "properties": {
                                        "name": {"type": "string"},
                                        "role": {"type": "string", "enum": ["admin", "member"]},
                                        "address": {
                                            "type": "object",
                                            "properties": {"city": {"type": "string"}},
                                        },
                                    },
                                }
                            }
                        }
                    },
                    "responses": {"201": {"description": "created"}},
                },
            },
            "/users/{id}": {
                "parameters": [{"name": "id", "in": "path", "required": True}],
                "delete": {"responses": {"204": {"description": "deleted"}}},
            },
        },
        "components": {
            "schemas": {
                "User": {
                    "type": "object",
                    "required": ["id"],
                    "properties": {
                        "id": {"type": "string"},
                        "email": {"type": "string"},
                        "profile": {
                            "type": "object",
                            "properties": {"nickname": {"type": "string"}},
                        },
                    },
                }
            }
        },
    }


def _kinds(report) -> list[tuple[str, str, str]]:
    return [(change.kind, change.severity, change.location) for change in report.changes]


class TestUnchanged(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        report = diff_openapi(_base(), _base())
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            report.changes,
            (Change("/users/{id}", "", "", "path_removed", BREAKING,
                    "path /users/{id} was removed"),),
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users"]["post"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(report), [("method_removed", BREAKING, "")])
        self.assertEqual(report.changes[0].method, "post")

    def test_removed_response_status_is_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["post"]["responses"] = {"200": {"description": "ok"}}
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("response_added", NON_BREAKING, "response 200"),
                ("response_removed", BREAKING, "response 201"),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_response_property_is_breaking(self) -> None:
        candidate = _base()
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [("response_property_removed", BREAKING, "response 200 application/json [].email")],
        )


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [("required_parameter_added", BREAKING, "parameter header.tenant")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [("parameter_became_required", BREAKING, "parameter query.limit")],
        )

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "offset", "in": "query"}
        )
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [("optional_parameter_added", NON_BREAKING, "parameter query.offset")],
        )
        self.assertFalse(report.has_breaking_changes)


class TestRequestFields(unittest.TestCase):
    def _request_schema(self, document: dict) -> dict:
        return document["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]

    def test_new_required_request_field_is_breaking(self) -> None:
        candidate = _base()
        schema = self._request_schema(candidate)
        schema["properties"]["team"] = {"type": "string"}
        schema["required"].append("team")
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [("required_request_field_added", BREAKING, "request application/json team")],
        )

    def test_optional_field_becoming_required_is_breaking(self) -> None:
        candidate = _base()
        self._request_schema(candidate)["required"].append("role")
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [("request_field_became_required", BREAKING, "request application/json role")],
        )

    def test_additive_optional_fields_are_not_breaking(self) -> None:
        candidate = _base()
        self._request_schema(candidate)["properties"]["bio"] = {"type": "string"}
        candidate["components"]["schemas"]["User"]["properties"]["avatar"] = {"type": "string"}
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("response_property_added", NON_BREAKING,
                 "response 200 application/json [].avatar"),
                ("optional_request_field_added", NON_BREAKING, "request application/json bio"),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_narrowed_request_enum_is_breaking(self) -> None:
        candidate = _base()
        self._request_schema(candidate)["properties"]["role"]["enum"] = ["member"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [("enum_narrowed", BREAKING, "request application/json role")],
        )
        self.assertIn("'admin'", report.changes[0].message)

    def test_widened_request_enum_is_not_breaking(self) -> None:
        candidate = _base()
        self._request_schema(candidate)["properties"]["role"]["enum"].append("guest")
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [("enum_widened", NON_BREAKING, "request application/json role")],
        )

    def test_changed_field_type_is_breaking(self) -> None:
        candidate = _base()
        self._request_schema(candidate)["properties"]["name"]["type"] = "integer"
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [("type_changed", BREAKING, "request application/json name")],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_required_request_field_is_breaking(self) -> None:
        candidate = _base()
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [("required_request_field_added", BREAKING, "request application/json address.zip")],
        )

    def test_nested_response_property_removed_through_ref_and_items(self) -> None:
        candidate = _base()
        profile = candidate["components"]["schemas"]["User"]["properties"]["profile"]
        profile["properties"] = {"displayName": {"type": "string"}}
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("response_property_added", NON_BREAKING,
                 "response 200 application/json [].profile.displayName"),
                ("response_property_removed", BREAKING,
                 "response 200 application/json [].profile.nickname"),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_recursive_schemas_terminate(self) -> None:
        base = _base()
        base["components"]["schemas"]["User"]["properties"]["manager"] = {
            "$ref": "#/components/schemas/User"
        }
        candidate = copy.deepcopy(base)
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        report = diff_openapi(base, candidate)
        self.assertEqual(
            _kinds(report),
            [("response_property_removed", BREAKING, "response 200 application/json [].email")],
        )


class TestOrderingAndInputs(unittest.TestCase):
    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/teams"] = {"get": {"responses": {"200": {}}}}
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        first = diff_openapi(_base(), candidate)
        second = diff_openapi(_base(), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual(
            [(change.path, change.kind) for change in first.changes],
            [
                ("/teams", "path_added"),
                ("/users", "required_parameter_added"),
                ("/users/{id}", "path_removed"),
            ],
        )
        self.assertEqual(len(first.breaking_changes), 2)

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], _base())

    def test_rejects_unresolvable_ref(self) -> None:
        candidate = _base()
        del candidate["components"]["schemas"]["User"]
        with self.assertRaises(ValueError):
            diff_openapi(_base(), candidate)


if __name__ == "__main__":
    unittest.main()
