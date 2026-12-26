import copy
import unittest

from repo_ready.openapi_diff_d26o8b_050 import OpenApiChange, compare_openapi


def _base_spec() -> dict:
    return {
        "openapi": "3.0.3",
        "info": {"title": "Users", "version": "1.0.0"},
        "paths": {
            "/users": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                    "responses": {
                        "200": {
                            "description": "ok",
                            "content": {
                                "application/json": {
                                    "schema": {"type": "array", "items": {"$ref": "#/components/schemas/User"}}
                                }
                            },
                        }
                    },
                },
                "post": {
                    "requestBody": {
                        "required": True,
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/NewUser"}}},
                    },
                    "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
                },
            },
            "/users/{id}": {
                "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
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
                        "name": {"type": "string"},
                        "address": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
                        },
                    },
                },
                "NewUser": {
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
                },
            }
        },
    }


def _kinds(report) -> list[tuple[str, str, str, str, bool]]:
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in report.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_specs_have_no_changes(self) -> None:
        report = compare_openapi(_base_spec(), _base_spec())
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_reports_each_method(self) -> None:
        candidate = _base_spec()
        del candidate["paths"]["/users/{id}"]
        report = compare_openapi(_base_spec(), candidate)
        self.assertEqual(_kinds(report), [("/users/{id}", "DELETE", "", "endpoint_removed", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method(self) -> None:
        candidate = _base_spec()
        del candidate["paths"]["/users"]["post"]
        report = compare_openapi(_base_spec(), candidate)
        self.assertEqual(_kinds(report), [("/users", "POST", "", "endpoint_removed", True)])

    def test_removed_response_status(self) -> None:
        candidate = _base_spec()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        report = compare_openapi(_base_spec(), candidate)
        self.assertEqual(_kinds(report), [("/users", "POST", "responses/400", "response_removed", True)])

    def test_removed_response_property(self) -> None:
        candidate = _base_spec()
        del candidate["components"]["schemas"]["User"]["properties"]["name"]
        report = compare_openapi(_base_spec(), candidate)
        location = "responses/200/content/application~1json/schema/items/properties/name"
        self.assertEqual(_kinds(report), [("/users", "GET", location, "property_removed", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_parameter(self) -> None:
        candidate = _base_spec()
        candidate["paths"]["/users"]["get"]["parameters"] = []
        report = compare_openapi(_base_spec(), candidate)
        self.assertEqual(_kinds(report), [("/users", "GET", "parameters/query/limit", "parameter_removed", True)])


class TestNewlyRequired(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        candidate = _base_spec()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        report = compare_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(report), [("/users", "GET", "parameters/header/tenant", "required_parameter_added", True)]
        )

    def test_parameter_becoming_required_is_breaking(self) -> None:
        candidate = _base_spec()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = compare_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(report), [("/users", "GET", "parameters/query/limit", "parameter_became_required", True)]
        )

    def test_parameter_becoming_optional_is_not_breaking(self) -> None:
        base = _base_spec()
        base["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = compare_openapi(base, _base_spec())
        self.assertEqual(
            _kinds(report), [("/users", "GET", "parameters/query/limit", "parameter_became_optional", False)]
        )
        self.assertFalse(report.has_breaking_changes)

    def test_new_required_request_field_is_breaking(self) -> None:
        candidate = _base_spec()
        new_user = candidate["components"]["schemas"]["NewUser"]
        new_user["properties"]["email"] = {"type": "string"}
        new_user["required"].append("email")
        report = compare_openapi(_base_spec(), candidate)
        location = "requestBody/content/application~1json/schema/properties/email"
        self.assertEqual(_kinds(report), [("/users", "POST", location, "required_property_added", True)])

    def test_existing_request_field_becoming_required_is_breaking(self) -> None:
        candidate = _base_spec()
        candidate["components"]["schemas"]["NewUser"]["required"].append("role")
        report = compare_openapi(_base_spec(), candidate)
        location = "requestBody/content/application~1json/schema/properties/role"
        self.assertEqual(_kinds(report), [("/users", "POST", location, "property_became_required", True)])

    def test_request_body_becoming_required_is_breaking(self) -> None:
        base = _base_spec()
        base["paths"]["/users"]["post"]["requestBody"]["required"] = False
        report = compare_openapi(base, _base_spec())
        self.assertEqual(_kinds(report), [("/users", "POST", "requestBody", "request_body_became_required", True)])


class TestAdditiveChanges(unittest.TestCase):
    def test_additive_optional_request_field_is_not_breaking(self) -> None:
        candidate = _base_spec()
        candidate["components"]["schemas"]["NewUser"]["properties"]["nickname"] = {"type": "string"}
        report = compare_openapi(_base_spec(), candidate)
        location = "requestBody/content/application~1json/schema/properties/nickname"
        self.assertEqual(_kinds(report), [("/users", "POST", location, "property_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_additive_response_field_is_not_breaking(self) -> None:
        candidate = _base_spec()
        user = candidate["components"]["schemas"]["User"]
        user["properties"]["email"] = {"type": "string"}
        user["required"].append("email")
        report = compare_openapi(_base_spec(), candidate)
        self.assertEqual([c.kind for c in report.changes], ["property_added"])
        self.assertFalse(report.has_breaking_changes)

    def test_optional_parameter_endpoint_and_status_additions(self) -> None:
        candidate = _base_spec()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        candidate["paths"]["/users"]["get"]["responses"]["404"] = {"description": "missing"}
        candidate["paths"]["/users/{id}"]["get"] = {"responses": {"200": {"description": "ok"}}}
        report = compare_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/users", "GET", "parameters/query/q", "parameter_added", False),
                ("/users", "GET", "responses/404", "response_added", False),
                ("/users/{id}", "GET", "", "endpoint_added", False),
            ],
        )
        self.assertFalse(report.has_breaking_changes)


class TestEnumsAndTypes(unittest.TestCase):
    def test_narrowed_enum_is_breaking(self) -> None:
        candidate = _base_spec()
        candidate["components"]["schemas"]["NewUser"]["properties"]["role"]["enum"] = ["admin", "member"]
        report = compare_openapi(_base_spec(), candidate)
        self.assertEqual([(c.kind, c.breaking) for c in report.changes], [("enum_narrowed", True)])
        self.assertIn('"guest"', report.changes[0].message)

    def test_widened_enum_is_not_breaking(self) -> None:
        candidate = _base_spec()
        candidate["components"]["schemas"]["NewUser"]["properties"]["role"]["enum"].append("owner")
        report = compare_openapi(_base_spec(), candidate)
        self.assertEqual([(c.kind, c.breaking) for c in report.changes], [("enum_widened", False)])

    def test_type_change_is_breaking(self) -> None:
        candidate = _base_spec()
        candidate["paths"]["/users"]["get"]["parameters"][0]["schema"]["type"] = "string"
        report = compare_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(report), [("/users", "GET", "parameters/query/limit/schema", "type_changed", True)]
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_response_property_removed(self) -> None:
        candidate = _base_spec()
        del candidate["components"]["schemas"]["User"]["properties"]["address"]["properties"]["zip"]
        report = compare_openapi(_base_spec(), candidate)
        location = "responses/200/content/application~1json/schema/items/properties/address/properties/zip"
        self.assertEqual(_kinds(report), [("/users", "GET", location, "property_removed", True)])

    def test_nested_request_required_and_optional_fields(self) -> None:
        candidate = _base_spec()
        address = candidate["components"]["schemas"]["NewUser"]["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["properties"]["country"] = {"type": "string"}
        address["required"] = ["country"]
        report = compare_openapi(_base_spec(), candidate)
        prefix = "requestBody/content/application~1json/schema/properties/address/properties/"
        self.assertEqual(
            _kinds(report),
            [
                ("/users", "POST", prefix + "country", "required_property_added", True),
                ("/users", "POST", prefix + "zip", "property_added", False),
            ],
        )

    def test_recursive_refs_terminate(self) -> None:
        base = _base_spec()
        base["components"]["schemas"]["User"]["properties"]["manager"] = {"$ref": "#/components/schemas/User"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["nickname"] = {"type": "string"}
        report = compare_openapi(base, candidate)
        self.assertEqual([c.kind for c in report.changes], ["property_added"])


class TestReport(unittest.TestCase):
    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = _base_spec()
        del candidate["paths"]["/users/{id}"]
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        candidate["paths"]["/a"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        first = compare_openapi(_base_spec(), candidate)
        second = compare_openapi(_base_spec(), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        self.assertEqual(
            [(c.path, c.method, c.location) for c in first.changes],
            [
                ("/a", "GET", ""),
                ("/users", "GET", "parameters/query/q"),
                ("/users", "POST", "responses/400"),
                ("/users/{id}", "DELETE", ""),
            ],
        )

    def test_to_dict_includes_gate_verdict(self) -> None:
        candidate = _base_spec()
        del candidate["paths"]["/users"]["post"]
        data = compare_openapi(_base_spec(), candidate).to_dict()
        self.assertTrue(data["has_breaking_changes"])
        self.assertEqual(data["changes"][0]["kind"], "endpoint_removed")
        self.assertIsInstance(compare_openapi(_base_spec(), candidate).changes[0], OpenApiChange)

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], _base_spec())


if __name__ == "__main__":
    unittest.main()
