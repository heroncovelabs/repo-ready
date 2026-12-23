import copy
import unittest

from repo_ready.openapi_diff_m23_a08 import compare_openapi


def make_spec():
    user = {
        "type": "object",
        "required": ["id"],
        "properties": {
            "id": {"type": "integer"},
            "role": {"type": "string", "enum": ["admin", "member"]},
            "address": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
            },
        },
    }
    body = {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/User"}}}}
    return {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                    "responses": {"200": copy.deepcopy(body), "404": {}},
                },
                "post": {"requestBody": copy.deepcopy(body), "responses": {"201": {}}},
            },
            "/health": {"get": {"responses": {"200": {}}}},
        },
        "components": {"schemas": {"User": user}},
    }


def records(report):
    return [(c.kind, c.method, c.location, c.breaking) for c in report.changes]


REQUEST = "/requestBody/content/application~1json/schema"
RESPONSE = "/responses/200/content/application~1json/schema"


class TestCompareOpenApi(unittest.TestCase):
    def setUp(self) -> None:
        self.base = make_spec()
        self.new = make_spec()
        self.user = self.new["components"]["schemas"]["User"]

    def diff(self):
        return compare_openapi(self.base, self.new)

    def test_identical_documents_have_no_changes(self) -> None:
        report = self.diff()
        self.assertEqual(report.to_dict(), {"changes": [], "has_breaking_changes": False})

    def test_removed_path_method_and_status_are_breaking(self) -> None:
        del self.new["paths"]["/health"]
        del self.new["paths"]["/users"]["post"]
        del self.new["paths"]["/users"]["get"]["responses"]["404"]
        report = self.diff()
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(
            records(report),
            [
                ("path_removed", None, "", True),
                ("response_status_removed", "get", "/responses/404", True),
                ("operation_removed", "post", "", True),
            ],
        )

    def test_additions_are_not_breaking(self) -> None:
        self.new["paths"]["/new"] = {"get": {}}
        operation = self.new["paths"]["/users"]["get"]
        operation["parameters"].append({"name": "q", "in": "query"})
        operation["responses"]["429"] = {}
        self.user["properties"]["nickname"] = {"type": "string"}
        report = self.diff()
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(
            sorted({c.kind for c in report.changes}),
            ["optional_parameter_added", "path_added", "property_added", "response_status_added"],
        )

    def test_newly_required_parameters_are_breaking(self) -> None:
        parameters = self.new["paths"]["/users"]["get"]["parameters"]
        parameters[0]["required"] = True
        parameters.append({"name": "tenant", "in": "header", "required": True})
        self.assertEqual(
            records(self.diff()),
            [
                ("required_parameter_added", "get", "/parameters/header/tenant", True),
                ("parameter_became_required", "get", "/parameters/query/limit", True),
            ],
        )

    def test_newly_required_request_field_is_breaking_only_for_requests(self) -> None:
        self.user["required"].append("role")
        self.assertEqual(
            records(self.diff()),
            [
                ("property_became_required", "get", RESPONSE + "/properties/role", False),
                ("property_became_required", "post", REQUEST + "/properties/role", True),
            ],
        )

    def test_nested_removed_property_is_breaking(self) -> None:
        del self.user["properties"]["address"]["properties"]["zip"]
        self.assertEqual(
            records(self.diff()),
            [
                ("property_removed", "get", RESPONSE + "/properties/address/properties/zip", True),
                ("property_removed", "post", REQUEST + "/properties/address/properties/zip", True),
            ],
        )

    def test_enum_narrowing_is_breaking_in_both_directions(self) -> None:
        self.user["properties"]["role"]["enum"] = ["member"]
        report = self.diff()
        self.assertEqual([(c.kind, c.breaking) for c in report.changes], [("enum_narrowed", True)] * 2)

    def test_enum_widening_is_breaking_only_in_responses(self) -> None:
        self.user["properties"]["role"]["enum"].append("guest")
        self.assertEqual([c.breaking for c in self.diff().changes], [True, False])

    def test_type_change_in_array_items_through_all_of(self) -> None:
        for spec, kind in ((self.base, "number"), (self.new, "integer")):
            spec["components"]["schemas"]["User"]["properties"]["scores"] = {
                "allOf": [{"type": "array", "items": {"type": kind}}]
            }
        self.assertEqual(
            records(self.diff()),
            [
                ("type_narrowed", "get", RESPONSE + "/properties/scores/items", False),
                ("type_narrowed", "post", REQUEST + "/properties/scores/items", True),
            ],
        )

    def test_read_only_required_field_does_not_affect_requests(self) -> None:
        self.user["properties"]["created"] = {"type": "string", "readOnly": True}
        self.user["required"].append("created")
        report = self.diff()
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual({c.method for c in report.changes}, {"get"})

    def test_change_behind_one_of_ref_is_breaking(self) -> None:
        for spec in (self.base, self.new):
            spec["components"]["schemas"]["Pet"] = {"oneOf": [{"$ref": "#/components/schemas/User"}]}
            spec["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"] = {
                "schema": {"$ref": "#/components/schemas/Pet"}
            }
        self.user["properties"]["id"]["type"] = "string"
        kinds = [c.kind for c in self.diff().changes if c.method == "post"]
        self.assertEqual(kinds, ["composition_changed"])

    def test_recursive_schema_terminates(self) -> None:
        for spec in (self.base, self.new):
            spec["components"]["schemas"]["User"]["properties"]["friend"] = {
                "$ref": "#/components/schemas/User"
            }
        self.assertEqual(self.diff().changes, ())

    def test_order_does_not_depend_on_declaration_order(self) -> None:
        del self.new["paths"]["/health"]
        self.user["properties"] = {"id": {"type": "string"}}
        first = self.diff()
        self.new["paths"] = dict(reversed(list(self.new["paths"].items())))
        self.base["paths"] = dict(reversed(list(self.base["paths"].items())))
        self.assertEqual(first, self.diff())

    def test_invalid_documents_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], {})
        with self.assertRaises(ValueError):
            compare_openapi({"swagger": "2.0"}, {})
        self.new["paths"]["/users"]["post"]["requestBody"] = {"$ref": "#/missing"}
        with self.assertRaises(ValueError):
            self.diff()


if __name__ == "__main__":
    unittest.main()
