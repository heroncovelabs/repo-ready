import copy
import unittest

from repo_ready.openapi_diff_d26o8a_150 import ApiChange, diff_openapi


def _base_spec() -> dict:
    return {
        "openapi": "3.0.3",
        "info": {"title": "Shop", "version": "1.0.0"},
        "paths": {
            "/orders": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                    "responses": {
                        "200": {
                            "description": "ok",
                            "content": {
                                "application/json": {
                                    "schema": {"type": "array", "items": {"$ref": "#/components/schemas/Order"}}
                                }
                            },
                        }
                    },
                },
                "post": {
                    "requestBody": {
                        "required": True,
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/NewOrder"}}},
                    },
                    "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
                },
            },
            "/orders/{id}": {
                "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
                "delete": {"responses": {"204": {"description": "gone"}}},
            },
        },
        "components": {
            "schemas": {
                "Order": {
                    "type": "object",
                    "required": ["id"],
                    "properties": {
                        "id": {"type": "string"},
                        "status": {"type": "string", "enum": ["open", "paid"]},
                        "shipping": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
                        },
                    },
                },
                "NewOrder": {
                    "type": "object",
                    "required": ["sku"],
                    "properties": {
                        "sku": {"type": "string"},
                        "priority": {"type": "string", "enum": ["low", "normal", "high"]},
                        "address": {
                            "type": "object",
                            "properties": {"street": {"type": "string"}},
                        },
                    },
                },
            }
        },
    }


def _kinds(report) -> list[tuple[str, str, str, str, bool]]:
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in report.changes]


class OpenApiDiffTests(unittest.TestCase):
    def setUp(self) -> None:
        self.base = _base_spec()
        self.candidate = copy.deepcopy(self.base)

    def test_identical_specs_have_no_changes(self) -> None:
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_and_method_are_breaking(self) -> None:
        del self.candidate["paths"]["/orders/{id}"]
        del self.candidate["paths"]["/orders"]["post"]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/orders", "POST", "", "endpoint_removed", True),
                ("/orders/{id}", "DELETE", "", "endpoint_removed", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_added_endpoint_is_not_breaking(self) -> None:
        self.candidate["paths"]["/health"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(_kinds(report), [("/health", "GET", "", "endpoint_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_parameters_are_breaking(self) -> None:
        get = self.candidate["paths"]["/orders"]["get"]
        get["parameters"][0]["required"] = True
        get["parameters"].append({"name": "X-Tenant", "in": "header", "required": True})
        get["parameters"].append({"name": "cursor", "in": "query"})
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/orders", "GET", "parameters/header/X-Tenant", "required_parameter_added", True),
                ("/orders", "GET", "parameters/query/cursor", "parameter_added", False),
                ("/orders", "GET", "parameters/query/limit", "parameter_became_required", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_path_level_parameter_is_breaking(self) -> None:
        del self.candidate["paths"]["/orders/{id}"]["parameters"]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report), [("/orders/{id}", "DELETE", "parameters/path/id", "parameter_removed", True)]
        )

    def test_additive_optional_fields_are_not_breaking(self) -> None:
        schemas = self.candidate["components"]["schemas"]
        schemas["NewOrder"]["properties"]["note"] = {"type": "string"}
        schemas["Order"]["properties"]["createdAt"] = {"type": "string"}
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/orders", "GET", "responses/200/application/json/items/properties/createdAt", "property_added", False),
                ("/orders", "POST", "requestBody/application/json/properties/note", "property_added", False),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self) -> None:
        new_order = self.candidate["components"]["schemas"]["NewOrder"]
        new_order["properties"]["quantity"] = {"type": "integer"}
        new_order["required"] = ["sku", "quantity", "priority"]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/orders", "POST", "requestBody/application/json/properties/priority", "property_became_required", True),
                ("/orders", "POST", "requestBody/application/json/properties/quantity", "required_property_added", True),
            ],
        )

    def test_narrowed_request_enum_is_breaking_and_widened_is_not(self) -> None:
        priority = self.candidate["components"]["schemas"]["NewOrder"]["properties"]["priority"]
        priority["enum"] = ["low", "normal"]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            [("/orders", "POST", "requestBody/application/json/properties/priority", "enum_narrowed", True)],
        )

        priority["enum"] = ["low", "normal", "high", "urgent"]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            [("/orders", "POST", "requestBody/application/json/properties/priority", "enum_widened", False)],
        )

    def test_response_enum_widening_is_breaking(self) -> None:
        status = self.candidate["components"]["schemas"]["Order"]["properties"]["status"]
        status["enum"] = ["open", "paid", "refunded"]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            [("/orders", "GET", "responses/200/application/json/items/properties/status", "enum_widened", True)],
        )

    def test_nested_schema_diffs(self) -> None:
        schemas = self.candidate["components"]["schemas"]
        del schemas["Order"]["properties"]["shipping"]["properties"]["zip"]
        address = schemas["NewOrder"]["properties"]["address"]
        address["properties"]["postcode"] = {"type": "string"}
        address["required"] = ["postcode"]
        address["properties"]["street"] = {"type": "integer"}
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                (
                    "/orders", "GET", "responses/200/application/json/items/properties/shipping/properties/zip",
                    "property_removed", True,
                ),
                (
                    "/orders", "POST", "requestBody/application/json/properties/address/properties/postcode",
                    "required_property_added", True,
                ),
                (
                    "/orders", "POST", "requestBody/application/json/properties/address/properties/street",
                    "type_changed", True,
                ),
            ],
        )

    def test_response_status_codes(self) -> None:
        responses = self.candidate["paths"]["/orders"]["post"]["responses"]
        del responses["400"]
        responses["409"] = {"description": "conflict"}
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/orders", "POST", "responses/400", "response_removed", True),
                ("/orders", "POST", "responses/409", "response_added", False),
            ],
        )

    def test_request_body_and_media_type_changes(self) -> None:
        self.candidate["paths"]["/orders/{id}"]["delete"]["requestBody"] = {
            "content": {"application/json": {"schema": {"type": "object"}}}
        }
        content = self.candidate["paths"]["/orders"]["post"]["requestBody"]["content"]
        content["application/xml"] = content.pop("application/json")
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/orders", "POST", "requestBody/application/json", "media_type_removed", True),
                ("/orders", "POST", "requestBody/application/xml", "media_type_added", False),
                ("/orders/{id}", "DELETE", "requestBody", "request_body_added", False),
            ],
        )

    def test_recursive_schemas_terminate(self) -> None:
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        self.base["components"]["schemas"]["Node"] = node
        self.base["paths"]["/tree"] = {
            "get": {
                "responses": {
                    "200": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Node"}}}}
                }
            }
        }
        candidate = copy.deepcopy(self.base)
        candidate["components"]["schemas"]["Node"]["properties"]["name"] = {"type": "string"}
        report = diff_openapi(self.base, candidate)
        self.assertFalse(report.has_breaking_changes)
        self.assertIn(
            ("/tree", "GET", "responses/200/application/json/properties/name", "property_added", False),
            _kinds(report),
        )

    def test_report_is_sorted_and_serializable(self) -> None:
        del self.candidate["paths"]["/orders/{id}"]
        self.candidate["components"]["schemas"]["NewOrder"]["properties"]["note"] = {"type": "string"}
        self.candidate["paths"]["/orders"]["get"]["responses"]["404"] = {"description": "missing"}
        report = diff_openapi(self.base, self.candidate)
        keys = [(c.path, c.method, c.location, c.kind) for c in report.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(report, diff_openapi(self.base, copy.deepcopy(self.candidate)))
        self.assertEqual(report.breaking_changes, tuple(c for c in report.changes if c.breaking))
        payload = report.to_dict()
        self.assertTrue(payload["has_breaking_changes"])
        self.assertEqual(payload["changes"][0], report.changes[0].to_dict())
        self.assertIsInstance(report.changes[0], ApiChange)

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], self.candidate)


if __name__ == "__main__":
    unittest.main()
