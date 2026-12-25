import copy
import unittest

from repo_ready.openapi_diff_d25o1_158 import (
    BREAKING,
    NON_BREAKING,
    ChangeRecord,
    diff_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [
                    {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                    {
                        "name": "sort",
                        "in": "query",
                        "schema": {"type": "string", "enum": ["asc", "desc"]},
                    },
                ],
                "responses": {
                    "200": _json(
                        {"type": "array", "items": {"$ref": "#/components/schemas/User"}}
                    ),
                    "400": {"description": "bad request"},
                },
            },
            "post": {
                "requestBody": _json(
                    {
                        "type": "object",
                        "required": ["name"],
                        "properties": {
                            "name": {"type": "string"},
                            "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                            "address": {
                                "type": "object",
                                "properties": {
                                    "city": {"type": "string"},
                                    "zip": {"type": "string"},
                                },
                            },
                        },
                    }
                ),
                "responses": {"201": _json({"$ref": "#/components/schemas/User"})},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": _json({"$ref": "#/components/schemas/User"})}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    },
    components={
        "schemas": {
            "User": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "profile": {
                        "type": "object",
                        "properties": {"bio": {"type": "string"}, "avatar": {"type": "string"}},
                    },
                },
            }
        }
    },
)


def _records(diff):
    return [(c.path, c.method, c.location, c.kind, c.severity) for c in diff.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        diff = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_missing_paths(self) -> None:
        diff = diff_openapi({}, {"openapi": "3.1.0"})
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_endpoint(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(_records(diff), [("/health", "", "", "endpoint_removed", BREAKING)])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_operation(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff), [("/users/{id}", "delete", "", "operation_removed", BREAKING)]
        )

    def test_removed_response_status(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["get"]["responses"]["400"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [("/users", "get", "response.400", "response_status_removed", BREAKING)],
        )

    def test_removed_response_property(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["get"]["responses"]["200"] = _json(
            {"type": "object", "properties": {"id": {"type": "string"}}}
        )
        diff = diff_openapi(BASE, candidate)
        location = "response.200.application/json"
        self.assertEqual(
            _records(diff),
            [
                ("/users/{id}", "get", f"{location}.name", "response_property_removed", BREAKING),
                ("/users/{id}", "get", f"{location}.profile", "response_property_removed",
                 BREAKING),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True}
        )
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [("/users", "get", "parameter.header.X-Tenant", "required_parameter_added",
              BREAKING)],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_optional_parameter_becomes_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [("/users", "get", "parameter.query.limit", "parameter_became_required", BREAKING)],
        )

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [("/users", "get", "parameter.query.q", "optional_parameter_added", NON_BREAKING)],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_parameter_ref_is_resolved(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["components"]["parameters"] = {
            "Page": {"name": "page", "in": "query", "required": True}
        }
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"$ref": "#/components/parameters/Page"}
        )
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            [c.kind for c in diff.changes], ["required_parameter_added"]
        )

    def test_narrowed_parameter_enum(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][1]["schema"]["enum"] = ["asc"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [("/users", "get", "parameter.query.sort", "enum_narrowed", BREAKING)],
        )


class TestRequestSchemaFields(unittest.TestCase):
    def _post_body(self, document):
        return document["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]

    def test_additive_optional_field_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._post_body(candidate)["properties"]["nickname"] = {"type": "string"}
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [("/users", "post", "request.application/json.nickname",
              "optional_request_field_added", NON_BREAKING)],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_new_required_field(self) -> None:
        candidate = copy.deepcopy(BASE)
        body = self._post_body(candidate)
        body["properties"]["email"] = {"type": "string"}
        body["required"].append("email")
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [("/users", "post", "request.application/json.email",
              "required_request_field_added", BREAKING)],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_existing_field_becomes_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._post_body(candidate)["required"].append("role")
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            [c.kind for c in diff.changes], ["request_field_became_required"]
        )

    def test_narrowed_and_widened_enum(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._post_body(candidate)["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        diff = diff_openapi(BASE, candidate)
        location = "request.application/json.role"
        self.assertEqual(
            _records(diff),
            [
                ("/users", "post", location, "enum_narrowed", BREAKING),
                ("/users", "post", location, "enum_widened", NON_BREAKING),
            ],
        )
        self.assertIn("'guest'", diff.breaking[0].message)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_field_becomes_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]["properties"]["address"]
        address["required"] = ["city"]
        address["properties"]["country"] = {"type": "string"}
        diff = diff_openapi(BASE, candidate)
        location = "request.application/json.address"
        self.assertEqual(
            _records(diff),
            [
                ("/users", "post", f"{location}.city", "request_field_became_required",
                 BREAKING),
                ("/users", "post", f"{location}.country", "optional_request_field_added",
                 NON_BREAKING),
            ],
        )

    def test_nested_response_property_removed_through_ref_and_items(self) -> None:
        candidate = copy.deepcopy(BASE)
        profile = candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["avatar"]
        profile["properties"]["website"] = {"type": "string"}
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [
                ("/users", "get", "response.200.application/json[].profile.avatar",
                 "response_property_removed", BREAKING),
                ("/users", "get", "response.200.application/json[].profile.website",
                 "response_property_added", NON_BREAKING),
                ("/users", "post", "response.201.application/json.profile.avatar",
                 "response_property_removed", BREAKING),
                ("/users", "post", "response.201.application/json.profile.website",
                 "response_property_added", NON_BREAKING),
                ("/users/{id}", "get", "response.200.application/json.profile.avatar",
                 "response_property_removed", BREAKING),
                ("/users/{id}", "get", "response.200.application/json.profile.website",
                 "response_property_added", NON_BREAKING),
            ],
        )

    def test_recursive_schema_terminates(self) -> None:
        base = _spec(
            {"/nodes": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/N"})}}}},
            components={
                "schemas": {
                    "N": {
                        "type": "object",
                        "properties": {"child": {"$ref": "#/components/schemas/N"}},
                    }
                }
            },
        )
        self.assertEqual(diff_openapi(base, copy.deepcopy(base)).changes, ())


class TestAdditionsAndOrdering(unittest.TestCase):
    def test_additions_are_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/teams"] = {"get": {}}
        candidate["paths"]["/health"]["head"] = {}
        candidate["paths"]["/health"]["get"]["responses"]["503"] = {"description": "down"}
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [
                ("/health", "get", "response.503", "response_status_added", NON_BREAKING),
                ("/health", "head", "", "operation_added", NON_BREAKING),
                ("/teams", "", "", "endpoint_added", NON_BREAKING),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)
        self.assertEqual(diff.breaking, ())

    def test_result_is_deterministic(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        del candidate["paths"]["/users/{id}"]["delete"]
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "page", "in": "query", "required": True}
        )
        reordered = dict(reversed(list(candidate["paths"].items())))
        first = diff_openapi(BASE, candidate)
        second = diff_openapi(BASE, {**candidate, "paths": reordered})
        self.assertEqual(first, second)
        self.assertEqual(
            [(c.path, c.method) for c in first.changes],
            [("/health", ""), ("/users", "get"), ("/users/{id}", "delete")],
        )
        self.assertIsInstance(first.changes[0], ChangeRecord)
        self.assertEqual(
            first.changes[0].to_dict(),
            {
                "path": "/health",
                "method": "",
                "location": "",
                "kind": "endpoint_removed",
                "severity": BREAKING,
                "message": "path /health was removed",
            },
        )


if __name__ == "__main__":
    unittest.main()
