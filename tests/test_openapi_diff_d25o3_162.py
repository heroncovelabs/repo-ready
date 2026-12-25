import copy
import unittest

from repo_ready.openapi_diff_d25o3_162 import OpenApiChange, diff_openapi


def _base_spec() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/pets": {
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
                                        "items": {"$ref": "#/components/schemas/Pet"},
                                    }
                                }
                            }
                        }
                    },
                },
                "post": {
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["name"],
                                    "properties": {
                                        "name": {"type": "string"},
                                        "status": {"type": "string", "enum": ["available", "sold"]},
                                        "owner": {
                                            "type": "object",
                                            "properties": {"email": {"type": "string"}},
                                        },
                                    },
                                }
                            }
                        },
                    },
                    "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
                },
            },
            "/pets/{petId}": {
                "parameters": [{"name": "petId", "in": "path", "required": True, "schema": {"type": "string"}}],
                "get": {"responses": {"200": {"description": "ok"}}},
                "delete": {"responses": {"204": {"description": "gone"}}},
            },
        },
        "components": {
            "schemas": {
                "Pet": {
                    "type": "object",
                    "required": ["id"],
                    "properties": {
                        "id": {"type": "integer"},
                        "name": {"type": "string"},
                        "tag": {"type": "object", "properties": {"label": {"type": "string"}}},
                    },
                }
            }
        },
    }


def _post_body_schema(spec: dict) -> dict:
    return spec["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]


def _kinds(report) -> list[tuple[str, str, str, bool]]:
    return [(c.endpoint, c.location, c.kind, c.breaking) for c in report.changes]


class TestOpenApiDiff(unittest.TestCase):
    def test_identical_specs_have_no_changes(self) -> None:
        report = diff_openapi(_base_spec(), _base_spec())
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_endpoint_and_path_are_breaking(self) -> None:
        candidate = _base_spec()
        del candidate["paths"]["/pets/{petId}"]["delete"]
        del candidate["paths"]["/pets"]
        report = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/pets", "", "path_removed", True),
                ("DELETE /pets/{petId}", "", "endpoint_removed", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_added_endpoint_is_not_breaking(self) -> None:
        candidate = _base_spec()
        candidate["paths"]["/pets/{petId}"]["patch"] = {"responses": {"200": {"description": "ok"}}}
        report = diff_openapi(_base_spec(), candidate)
        self.assertEqual(_kinds(report), [("PATCH /pets/{petId}", "", "endpoint_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_response_status_is_breaking_added_is_not(self) -> None:
        candidate = _base_spec()
        responses = candidate["paths"]["/pets"]["post"]["responses"]
        del responses["400"]
        responses["409"] = {"description": "conflict"}
        report = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("POST /pets", "responses/400", "response_removed", True),
                ("POST /pets", "responses/409", "response_added", False),
            ],
        )

    def test_newly_required_parameters_are_breaking(self) -> None:
        candidate = _base_spec()
        params = candidate["paths"]["/pets"]["get"]["parameters"]
        params[0]["required"] = True
        params.append({"name": "X-Tenant", "in": "header", "required": True})
        params.append({"name": "sort", "in": "query"})
        report = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("GET /pets", "parameters/header/X-Tenant", "required_parameter_added", True),
                ("GET /pets", "parameters/query/limit", "parameter_became_required", True),
                ("GET /pets", "parameters/query/sort", "optional_parameter_added", False),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_parameter_is_breaking(self) -> None:
        candidate = _base_spec()
        candidate["paths"]["/pets"]["get"]["parameters"] = []
        report = diff_openapi(_base_spec(), candidate)
        self.assertEqual(_kinds(report), [("GET /pets", "parameters/query/limit", "parameter_removed", True)])

    def test_additive_optional_request_field_is_not_breaking(self) -> None:
        candidate = _base_spec()
        _post_body_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [("POST /pets", "requestBody/application/json/properties/nickname", "property_added", False)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self) -> None:
        candidate = _base_spec()
        schema = _post_body_schema(candidate)
        schema["properties"]["age"] = {"type": "integer"}
        schema["required"] = ["name", "age", "status"]
        report = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("POST /pets", "requestBody/application/json/properties/age", "required_property_added", True),
                ("POST /pets", "requestBody/application/json/properties/status", "property_became_required", True),
            ],
        )

    def test_narrowed_enum_is_breaking_widened_request_enum_is_not(self) -> None:
        narrowed = _base_spec()
        _post_body_schema(narrowed)["properties"]["status"]["enum"] = ["available"]
        widened = _base_spec()
        _post_body_schema(widened)["properties"]["status"]["enum"] = ["available", "sold", "pending"]

        narrowed_report = diff_openapi(_base_spec(), narrowed)
        widened_report = diff_openapi(_base_spec(), widened)

        location = "requestBody/application/json/properties/status"
        self.assertEqual(_kinds(narrowed_report), [("POST /pets", location, "enum_narrowed", True)])
        self.assertIn("'sold'", narrowed_report.changes[0].message)
        self.assertEqual(_kinds(widened_report), [("POST /pets", location, "enum_widened", False)])

    def test_removed_response_property_is_breaking_added_is_not(self) -> None:
        candidate = _base_spec()
        pet = candidate["components"]["schemas"]["Pet"]
        del pet["properties"]["name"]
        pet["properties"]["age"] = {"type": "integer"}
        report = diff_openapi(_base_spec(), candidate)
        prefix = "responses/200/application/json/items/properties"
        self.assertEqual(
            _kinds(report),
            [
                ("GET /pets", f"{prefix}/age", "property_added", False),
                ("GET /pets", f"{prefix}/name", "property_removed", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_nested_schema_diffs_are_reported_with_full_location(self) -> None:
        candidate = _base_spec()
        owner = _post_body_schema(candidate)["properties"]["owner"]
        owner["properties"]["phone"] = {"type": "string"}
        owner["required"] = ["phone"]
        candidate["components"]["schemas"]["Pet"]["properties"]["tag"]["properties"] = {}
        report = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("GET /pets", "responses/200/application/json/items/properties/tag/properties/label", "property_removed", True),
                ("POST /pets", "requestBody/application/json/properties/owner/properties/phone", "required_property_added", True),
            ],
        )

    def test_type_change_is_breaking(self) -> None:
        candidate = _base_spec()
        candidate["paths"]["/pets"]["get"]["parameters"][0]["schema"] = {"type": "string"}
        report = diff_openapi(_base_spec(), candidate)
        self.assertEqual(_kinds(report), [("GET /pets", "parameters/query/limit/schema", "type_changed", True)])

    def test_recursive_refs_terminate(self) -> None:
        base = _base_spec()
        base["components"]["schemas"]["Pet"]["properties"]["parent"] = {"$ref": "#/components/schemas/Pet"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Pet"]["properties"]["color"] = {"type": "string"}
        report = diff_openapi(base, candidate)
        self.assertEqual(
            _kinds(report),
            [("GET /pets", "responses/200/application/json/items/properties/color", "property_added", False)],
        )

    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = _base_spec()
        del candidate["paths"]["/pets/{petId}"]
        _post_body_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        first = diff_openapi(_base_spec(), candidate)
        second = diff_openapi(copy.deepcopy(_base_spec()), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertTrue(all(isinstance(change, OpenApiChange) for change in first.changes))
        self.assertEqual(len(first.breaking_changes), 2)


if __name__ == "__main__":
    unittest.main()
