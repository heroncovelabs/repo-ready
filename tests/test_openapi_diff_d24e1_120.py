import copy
import unittest

from repo_ready.openapi_diff_d24e1_120 import (
    BREAKING_KINDS,
    CHANGE_KINDS,
    ApiChange,
    OpenApiDiffReport,
    diff_openapi,
)

BASE = {
    "openapi": "3.0.3",
    "info": {"title": "Pets", "version": "1.0.0"},
    "paths": {
        "/pets": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {
                    "200": {
                        "description": "ok",
                        "content": {
                            "application/json": {
                                "schema": {"type": "array", "items": {"$ref": "#/components/schemas/Pet"}}
                            }
                        },
                    }
                },
            },
            "post": {
                "requestBody": {
                    "required": True,
                    "content": {"application/json": {"schema": {"$ref": "#/components/schemas/NewPet"}}},
                },
                "responses": {"201": {"description": "created"}},
            },
        },
        "/pets/{petId}": {
            "parameters": [{"name": "petId", "in": "path", "schema": {"type": "string"}}],
            "get": {"responses": {"200": {"description": "ok"}, "404": {"description": "missing"}}},
            "delete": {"responses": {"204": {"description": "deleted"}}},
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
                    "status": {"type": "string", "enum": ["available", "pending", "sold"]},
                    "address": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
                    },
                },
            },
        }
    },
}


def _candidate():
    return copy.deepcopy(BASE)


def _kinds(report):
    return [(c.kind, c.path, c.method, c.location) for c in report.changes]


class IdenticalSpecTests(unittest.TestCase):
    def test_identical_specs_have_no_changes(self):
        report = diff_openapi(BASE, _candidate())
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_kind_tables_are_consistent(self):
        self.assertTrue(BREAKING_KINDS <= set(CHANGE_KINDS))


class BreakingRemovalTests(unittest.TestCase):
    def test_removed_method_is_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]["delete"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("endpoint_removed", "/pets/{petId}", "DELETE", "")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_path_reports_every_method(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("endpoint_removed", "/pets/{petId}", "DELETE", ""),
                ("endpoint_removed", "/pets/{petId}", "GET", ""),
            ],
        )

    def test_removed_response_status_is_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]["get"]["responses"]["404"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("response_status_removed", "/pets/{petId}", "GET", "responses.404")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_response_property_is_breaking(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["Pet"]["properties"]["name"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [("response_property_removed", "/pets", "GET", "responses.200.application/json[].name")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_narrowed_request_enum_is_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["properties"]["status"]["enum"] = ["available", "sold"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("enum_narrowed", "/pets", "POST", "requestBody.application/json.status")])
        self.assertIn('"pending"', report.changes[0].message)
        self.assertTrue(report.has_breaking_changes)

    def test_widened_enum_is_not_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["properties"]["status"]["enum"].append("adopted")
        report = diff_openapi(BASE, candidate)
        self.assertEqual([c.kind for c in report.changes], ["enum_widened"])
        self.assertFalse(report.has_breaking_changes)

    def test_changed_type_is_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["Pet"]["properties"]["id"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report), [("type_changed", "/pets", "GET", "responses.200.application/json[].id")]
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_request_media_type_is_breaking(self):
        candidate = _candidate()
        content = candidate["paths"]["/pets"]["post"]["requestBody"]["content"]
        content["application/xml"] = content.pop("application/json")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            [(c.kind, c.location, c.breaking) for c in report.changes],
            [
                ("media_type_removed", "requestBody.application/json", True),
                ("media_type_added", "requestBody.application/xml", False),
            ],
        )


class RequiredParameterTests(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "species", "in": "query", "required": True, "schema": {"type": "string"}}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("required_parameter_added", "/pets", "GET", "parameters.query.species")])
        self.assertTrue(report.has_breaking_changes)

    def test_parameter_becoming_required_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("parameter_became_required", "/pets", "GET", "parameters.query.limit")])
        self.assertTrue(report.has_breaking_changes)

    def test_new_optional_parameter_is_not_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "offset", "in": "query", "schema": {"type": "integer"}}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual([c.kind for c in report.changes], ["optional_parameter_added"])
        self.assertFalse(report.has_breaking_changes)

    def test_operation_parameter_overrides_path_item_parameter(self):
        candidate = _candidate()
        candidate["paths"]["/pets/{petId}"]["get"]["parameters"] = [
            {"name": "petId", "in": "path", "required": True, "schema": {"type": "integer"}}
        ]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("type_changed", "/pets/{petId}", "GET", "parameters.path.petId")])

    def test_newly_required_request_field_is_breaking(self):
        candidate = _candidate()
        schema = candidate["components"]["schemas"]["NewPet"]
        schema["required"].append("status")
        schema["properties"]["tag"] = {"type": "string"}
        schema["required"].append("tag")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            [(c.kind, c.location, c.breaking) for c in report.changes],
            [
                ("request_field_became_required", "requestBody.application/json.status", True),
                ("required_request_field_added", "requestBody.application/json.tag", True),
            ],
        )

    def test_request_body_becoming_required_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["post"]["requestBody"]["required"] = False
        self.assertFalse(diff_openapi(BASE, candidate).has_breaking_changes)
        self.assertTrue(diff_openapi(candidate, BASE).has_breaking_changes)
        self.assertEqual([c.kind for c in diff_openapi(candidate, BASE).changes], ["request_body_became_required"])


class AdditiveChangeTests(unittest.TestCase):
    def test_additive_optional_request_field_is_not_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [("optional_request_field_added", "/pets", "POST", "requestBody.application/json.nickname")],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_additive_response_property_endpoint_and_status_are_not_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["Pet"]["properties"]["age"] = {"type": "integer"}
        candidate["paths"]["/pets"]["get"]["responses"]["400"] = {"description": "bad"}
        candidate["paths"]["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("endpoint_added", "/owners", "GET", ""),
                ("response_property_added", "/pets", "GET", "responses.200.application/json[].age"),
                ("response_status_added", "/pets", "GET", "responses.400"),
            ],
        )
        self.assertFalse(report.has_breaking_changes)


class NestedSchemaTests(unittest.TestCase):
    def test_nested_request_field_changes(self):
        candidate = _candidate()
        address = candidate["components"]["schemas"]["NewPet"]["properties"]["address"]
        address["required"] = ["zip"]
        address["properties"]["country"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            [(c.kind, c.location, c.breaking) for c in report.changes],
            [
                ("optional_request_field_added", "requestBody.application/json.address.country", False),
                ("request_field_became_required", "requestBody.application/json.address.zip", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_nested_response_property_removed_through_array_items(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["Pet"]["properties"]["owner"]["properties"]["phone"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [("response_property_removed", "/pets", "GET", "responses.200.application/json[].owner.phone")],
        )

    def test_inlined_ref_is_equivalent(self):
        candidate = _candidate()
        body = candidate["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]
        body["schema"] = copy.deepcopy(BASE["components"]["schemas"]["NewPet"])
        self.assertEqual(diff_openapi(BASE, candidate).changes, ())

    def test_recursive_ref_terminates(self):
        spec = _candidate()
        spec["components"]["schemas"]["Pet"]["properties"]["parent"] = {"$ref": "#/components/schemas/Pet"}
        candidate = copy.deepcopy(spec)
        candidate["components"]["schemas"]["Pet"]["properties"]["age"] = {"type": "integer"}
        report = diff_openapi(spec, candidate)
        self.assertEqual([c.location for c in report.changes], ["responses.200.application/json[].age"])


class ReportTests(unittest.TestCase):
    def _mixed_candidate(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]["delete"]
        candidate["components"]["schemas"]["NewPet"]["properties"]["nickname"] = {"type": "string"}
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        return candidate

    def test_changes_are_sorted_and_deterministic(self):
        report = diff_openapi(BASE, self._mixed_candidate())
        keys = [(c.path, c.method, c.location) for c in report.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(report, diff_openapi(BASE, self._mixed_candidate()))

    def test_report_to_dict_and_breaking_subset(self):
        report = diff_openapi(BASE, self._mixed_candidate())
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertTrue(all(isinstance(c, ApiChange) for c in report.changes))
        self.assertEqual(
            [c.kind for c in report.breaking_changes], ["parameter_became_required", "endpoint_removed"]
        )
        data = report.to_dict()
        self.assertIs(data["has_breaking_changes"], True)
        self.assertEqual(len(data["changes"]), 3)
        self.assertEqual(
            set(data["changes"][0]), {"kind", "path", "method", "location", "breaking", "message"}
        )

    def test_rejects_invalid_input(self):
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)
        with self.assertRaises(ValueError):
            diff_openapi({"swagger": "2.0", "openapi": "2.0"}, BASE)


if __name__ == "__main__":
    unittest.main()
