import copy
import unittest

from repo_ready.openapi_diff_d25o2_102 import BREAKING_KINDS, ApiChange, OpenApiDiffReport, diff_openapi

BASE = {
    "openapi": "3.0.3",
    "info": {"title": "Pets", "version": "1.0.0"},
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
                                "schema": {"type": "array", "items": {"$ref": "#/components/schemas/Pet"}}
                            }
                        }
                    }
                },
            },
            "post": {
                "requestBody": {
                    "required": True,
                    "content": {"application/json": {"schema": {"$ref": "#/components/schemas/NewPet"}}},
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
                "required": ["id", "name"],
                "properties": {
                    "id": {"type": "integer"},
                    "name": {"type": "string"},
                    "status": {"type": "string", "enum": ["available", "sold"]},
                    "owner": {
                        "type": "object",
                        "properties": {"email": {"type": "string"}, "phone": {"type": "string"}},
                    },
                },
            },
            "NewPet": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": {"type": "string"},
                    "status": {"type": "string", "enum": ["available", "sold"]},
                    "address": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                },
            },
        }
    },
}


def _candidate():
    return copy.deepcopy(BASE)


def _kinds(report):
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in report.changes]


class TestOpenApiDiff(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        report = diff_openapi(BASE, _candidate())
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_is_breaking_for_every_method(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/pets/{petId}", "DELETE", "", "endpoint_removed", True),
                ("/pets/{petId}", "GET", "", "endpoint_removed", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_and_added_method(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]["delete"]
        candidate["paths"]["/pets/{petId}"]["patch"] = {"responses": {"200": {"description": "ok"}}}
        self.assertEqual(
            _kinds(diff_openapi(BASE, candidate)),
            [
                ("/pets/{petId}", "DELETE", "", "endpoint_removed", True),
                ("/pets/{petId}", "PATCH", "", "endpoint_added", False),
            ],
        )

    def test_added_endpoint_is_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("/owners", "GET", "", "endpoint_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_response_status_is_breaking(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets"]["post"]["responses"]["400"]
        candidate["paths"]["/pets"]["post"]["responses"]["409"] = {"description": "conflict"}
        self.assertEqual(
            _kinds(diff_openapi(BASE, candidate)),
            [
                ("/pets", "POST", "responses.400", "response_removed", True),
                ("/pets", "POST", "responses.409", "response_added", False),
            ],
        )

    def test_integer_status_keys_match_string_keys(self) -> None:
        candidate = _candidate()
        responses = candidate["paths"]["/pets"]["post"]["responses"]
        candidate["paths"]["/pets"]["post"]["responses"] = {int(code): body for code, body in responses.items()}
        self.assertEqual(diff_openapi(BASE, candidate).changes, ())

    def test_newly_required_parameter_is_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/pets", "GET", "parameters.header.X-Tenant", "parameter_added_required", True),
                ("/pets", "GET", "parameters.query.limit", "parameter_became_required", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_added_optional_parameter_is_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "offset", "in": "query", "schema": {"type": "integer"}}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("/pets", "GET", "parameters.query.offset", "parameter_added_optional", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_level_parameter_is_breaking_for_each_operation(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]["parameters"]
        self.assertEqual(
            _kinds(diff_openapi(BASE, candidate)),
            [
                ("/pets/{petId}", "DELETE", "parameters.path.petId", "parameter_removed", True),
                ("/pets/{petId}", "GET", "parameters.path.petId", "parameter_removed", True),
            ],
        )

    def test_newly_required_request_field_is_breaking(self) -> None:
        candidate = _candidate()
        new_pet = candidate["components"]["schemas"]["NewPet"]
        new_pet["required"] = ["name", "status"]
        new_pet["properties"]["species"] = {"type": "string"}
        new_pet["required"].append("species")
        self.assertEqual(
            _kinds(diff_openapi(BASE, candidate)),
            [
                ("/pets", "POST", "requestBody.application/json.properties.species", "request_property_added_required", True),
                ("/pets", "POST", "requestBody.application/json.properties.status", "request_property_became_required", True),
            ],
        )

    def test_additive_optional_request_field_is_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [("/pets", "POST", "requestBody.application/json.properties.nickname", "request_property_added_optional", False)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_additive_response_field_is_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["components"]["schemas"]["Pet"]["properties"]["tag"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [("/pets", "GET", "responses.200.application/json.items.properties.tag", "response_property_added", False)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_request_body_becoming_required_is_breaking(self) -> None:
        base = copy.deepcopy(BASE)
        base["paths"]["/pets"]["post"]["requestBody"]["required"] = False
        report = diff_openapi(base, _candidate())
        self.assertEqual(_kinds(report), [("/pets", "POST", "requestBody", "request_body_became_required", True)])

    def test_narrowed_enum_is_breaking_and_widened_enum_is_not(self) -> None:
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["properties"]["status"]["enum"] = ["available", "pending"]
        report = diff_openapi(BASE, candidate)
        location = "requestBody.application/json.properties.status"
        self.assertEqual(
            _kinds(report),
            [
                ("/pets", "POST", location, "enum_narrowed", True),
                ("/pets", "POST", location, "enum_widened", False),
            ],
        )
        self.assertIn("'sold'", report.changes[0].message)

    def test_removed_response_property_is_breaking(self) -> None:
        candidate = _candidate()
        del candidate["components"]["schemas"]["Pet"]["properties"]["status"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [("/pets", "GET", "responses.200.application/json.items.properties.status", "response_property_removed", True)],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_nested_schema_diffs_are_reported_with_full_location(self) -> None:
        candidate = _candidate()
        schemas = candidate["components"]["schemas"]
        del schemas["Pet"]["properties"]["owner"]["properties"]["phone"]
        schemas["Pet"]["properties"]["owner"]["properties"]["email"]["type"] = "integer"
        schemas["NewPet"]["properties"]["address"]["properties"]["zip"] = {"type": "string"}
        schemas["NewPet"]["properties"]["address"]["required"] = ["zip"]
        owner = "responses.200.application/json.items.properties.owner.properties"
        self.assertEqual(
            _kinds(diff_openapi(BASE, candidate)),
            [
                ("/pets", "GET", f"{owner}.email", "type_changed", True),
                ("/pets", "GET", f"{owner}.phone", "response_property_removed", True),
                (
                    "/pets", "POST", "requestBody.application/json.properties.address.properties.zip",
                    "request_property_added_required", True,
                ),
            ],
        )

    def test_recursive_schemas_terminate(self) -> None:
        base = copy.deepcopy(BASE)
        base["components"]["schemas"]["Pet"]["properties"]["parent"] = {"$ref": "#/components/schemas/Pet"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Pet"]["properties"]["tag"] = {"type": "string"}
        kinds = [c.kind for c in diff_openapi(base, candidate).changes]
        self.assertEqual(kinds, ["response_property_added"])

    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]["delete"]
        candidate["paths"]["/a"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        del candidate["paths"]["/pets"]["post"]["responses"]["400"]
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        first = diff_openapi(BASE, candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual([c.path for c in first.changes], ["/a", "/pets", "/pets", "/pets/{petId}"])

    def test_breaking_flag_matches_kind_table(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets"]
        candidate["paths"]["/b"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        report = diff_openapi(BASE, candidate)
        for change in report.changes:
            self.assertIsInstance(change, ApiChange)
            self.assertEqual(change.breaking, change.kind in BREAKING_KINDS)
        self.assertEqual(len(report.breaking_changes), 2)

    def test_to_dict_includes_gate_verdict(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets"]["get"]
        data = diff_openapi(BASE, candidate).to_dict()
        self.assertTrue(data["has_breaking_changes"])
        self.assertEqual(data["changes"][0]["kind"], "endpoint_removed")
        self.assertEqual(data["changes"][0]["message"], "GET /pets: endpoint was removed")

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)

    def test_rejects_unresolvable_ref(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"] = {
            "$ref": "#/components/schemas/Missing"
        }
        with self.assertRaises(ValueError):
            diff_openapi(BASE, candidate)


if __name__ == "__main__":
    unittest.main()
