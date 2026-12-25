import copy
import unittest

from repo_ready.openapi_diff_d24e1_308 import Change, DiffReport, compare_openapi


def _base() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {"type": "array", "items": {"$ref": "#/components/schemas/User"}}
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
                                        "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                                        "address": {
                                            "type": "object",
                                            "properties": {"city": {"type": "string"}},
                                        },
                                    },
                                }
                            }
                        },
                    },
                    "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
                },
            },
            "/users/{id}": {
                "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
                "get": {"responses": {"200": {"description": "ok"}}},
                "delete": {"responses": {"204": {"description": "gone"}}},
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
                            "properties": {"bio": {"type": "string"}, "avatar": {"type": "string"}},
                        },
                    },
                }
            }
        },
    }


def _kinds(report: DiffReport) -> list[tuple[str, str, str, str, bool]]:
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in report.changes]


class TestIdenticalDocuments(unittest.TestCase):
    def test_no_changes(self) -> None:
        report = compare_openapi(_base(), _base())
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        report = compare_openapi(_base(), candidate)
        self.assertEqual(_kinds(report), [("/users/{id}", "", "", "endpoint_removed", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]["delete"]
        self.assertEqual(
            _kinds(compare_openapi(_base(), candidate)),
            [("/users/{id}", "delete", "", "operation_removed", True)],
        )

    def test_removed_response_status_is_breaking(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        self.assertEqual(
            _kinds(compare_openapi(_base(), candidate)),
            [("/users", "post", "responses.400", "response_status_removed", True)],
        )

    def test_removed_response_property_is_breaking(self) -> None:
        candidate = _base()
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        self.assertEqual(
            _kinds(compare_openapi(_base(), candidate)),
            [("/users", "get", "responses.200.application/json[].email", "field_removed", True)],
        )

    def test_removed_request_field_is_not_breaking(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"][
            "properties"
        ]["role"]
        report = compare_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [("/users", "post", "requestBody.application/json.role", "field_removed", False)],
        )
        self.assertFalse(report.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        self.assertEqual(
            _kinds(compare_openapi(_base(), candidate)),
            [("/users", "get", "parameters.header.tenant", "required_parameter_added", True)],
        )

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _kinds(compare_openapi(_base(), candidate)),
            [("/users", "get", "parameters.query.limit", "parameter_became_required", True)],
        )

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        report = compare_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [("/users", "get", "parameters.query.offset", "optional_parameter_added", False)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_parameter_ref_is_resolved(self) -> None:
        base = _base()
        base["components"]["parameters"] = {"Tenant": {"name": "tenant", "in": "header"}}
        base["paths"]["/users"]["get"]["parameters"].append({"$ref": "#/components/parameters/Tenant"})
        candidate = copy.deepcopy(base)
        candidate["components"]["parameters"]["Tenant"]["required"] = True
        self.assertEqual(
            _kinds(compare_openapi(base, candidate)),
            [("/users", "get", "parameters.header.tenant", "parameter_became_required", True)],
        )


class TestRequestFields(unittest.TestCase):
    def _request_schema(self, document: dict) -> dict:
        return document["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]

    def test_new_required_request_field_is_breaking(self) -> None:
        candidate = _base()
        schema = self._request_schema(candidate)
        schema["properties"]["team"] = {"type": "string"}
        schema["required"].append("team")
        self.assertEqual(
            _kinds(compare_openapi(_base(), candidate)),
            [("/users", "post", "requestBody.application/json.team", "required_field_added", True)],
        )

    def test_existing_field_becoming_required_is_breaking(self) -> None:
        candidate = _base()
        self._request_schema(candidate)["required"].append("role")
        self.assertEqual(
            _kinds(compare_openapi(_base(), candidate)),
            [("/users", "post", "requestBody.application/json.role", "field_became_required", True)],
        )

    def test_additive_optional_fields_are_not_breaking(self) -> None:
        candidate = _base()
        self._request_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        candidate["components"]["schemas"]["User"]["properties"]["created"] = {"type": "string"}
        report = compare_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/users", "get", "responses.200.application/json[].created", "optional_field_added", False),
                ("/users", "post", "requestBody.application/json.nickname", "optional_field_added", False),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_narrowed_request_enum_is_breaking(self) -> None:
        candidate = _base()
        self._request_schema(candidate)["properties"]["role"]["enum"] = ["admin", "member"]
        report = compare_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [("/users", "post", "requestBody.application/json.role", "enum_narrowed", True)],
        )
        self.assertIn('"guest"', report.changes[0].message)

    def test_widened_request_enum_is_not_breaking(self) -> None:
        candidate = _base()
        self._request_schema(candidate)["properties"]["role"]["enum"].append("owner")
        self.assertEqual(
            _kinds(compare_openapi(_base(), candidate)),
            [("/users", "post", "requestBody.application/json.role", "enum_widened", False)],
        )

    def test_request_body_becoming_required_is_breaking(self) -> None:
        base = _base()
        base["paths"]["/users"]["post"]["requestBody"]["required"] = False
        self.assertEqual(
            _kinds(compare_openapi(base, _base())),
            [("/users", "post", "requestBody", "request_body_became_required", True)],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_field_changes(self) -> None:
        candidate = _base()
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"][
            "properties"
        ]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        address["properties"]["city"]["type"] = "integer"
        self.assertEqual(
            _kinds(compare_openapi(_base(), candidate)),
            [
                ("/users", "post", "requestBody.application/json.address.city", "type_changed", True),
                ("/users", "post", "requestBody.application/json.address.zip", "required_field_added", True),
            ],
        )

    def test_nested_response_property_removed_through_ref_and_items(self) -> None:
        candidate = _base()
        del candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"]["avatar"]
        report = compare_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [("/users", "get", "responses.200.application/json[].profile.avatar", "field_removed", True)],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_recursive_schema_terminates(self) -> None:
        base = _base()
        base["components"]["schemas"]["User"]["properties"]["manager"] = {"$ref": "#/components/schemas/User"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["phone"] = {"type": "string"}
        self.assertEqual(
            _kinds(compare_openapi(base, candidate)),
            [("/users", "get", "responses.200.application/json[].phone", "optional_field_added", False)],
        )


class TestAdditionsAndOrdering(unittest.TestCase):
    def test_added_endpoint_method_and_status_are_not_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/teams"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/users/{id}"]["patch"] = {"responses": {"200": {"description": "ok"}}}
        candidate["paths"]["/users/{id}"]["get"]["responses"]["404"] = {"description": "missing"}
        report = compare_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/teams", "", "", "endpoint_added", False),
                ("/users/{id}", "get", "responses.404", "response_status_added", False),
                ("/users/{id}", "patch", "", "operation_added", False),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query", "required": True})
        candidate["paths"]["/users"]["post"]["responses"].pop("400")
        candidate["paths"]["/accounts"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        first = compare_openapi(_base(), candidate)
        second = compare_openapi(_base(), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual([c.path for c in first.changes], ["/accounts", "/users", "/users", "/users/{id}"])
        self.assertEqual(len(first.breaking), 3)
        self.assertEqual(len(first.non_breaking), 1)
        self.assertIsInstance(first.changes[0], Change)

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], _base())  # type: ignore[arg-type]

    def test_rejects_unresolved_ref(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["responses"]["200"] = {"$ref": "#/components/responses/Missing"}
        with self.assertRaises(ValueError):
            compare_openapi(_base(), candidate)


if __name__ == "__main__":
    unittest.main()
