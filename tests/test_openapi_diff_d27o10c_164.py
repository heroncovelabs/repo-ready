import copy
import unittest

from repo_ready.openapi_diff_d27o10c_164 import ApiChange, OpenApiDiffReport, diff_openapi

BASE = {
    "openapi": "3.0.3",
    "info": {"title": "Pets", "version": "1.0.0"},
    "paths": {
        "/pets": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {
                    "200": {
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "required": ["id"],
                                        "properties": {
                                            "id": {"type": "integer"},
                                            "owner": {
                                                "type": "object",
                                                "properties": {"name": {"type": "string"}},
                                            },
                                        },
                                    },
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
                                },
                            }
                        }
                    },
                },
                "responses": {"201": {"description": "created"}, "400": {"description": "invalid"}},
            },
        },
        "/pets/{petId}": {
            "parameters": [{"name": "petId", "in": "path", "required": True, "schema": {"type": "string"}}],
            "delete": {"responses": {"204": {"description": "deleted"}}},
        },
    },
}

LIST_ITEM = ("paths", "/pets", "get", "responses", "200", "content", "application/json", "schema", "items")
CREATE_BODY = ("paths", "/pets", "post", "requestBody", "content", "application/json", "schema")


def _at(document, keys):
    for key in keys:
        document = document[key]
    return document


def _summary(report):
    return [(c.method, c.path, c.location, c.kind, c.breaking) for c in report.changes]


class DiffOpenApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.candidate = copy.deepcopy(BASE)

    def test_identical_documents_have_no_changes(self) -> None:
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_endpoint_is_breaking(self) -> None:
        del self.candidate["paths"]["/pets/{petId}"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(_summary(report), [("DELETE", "/pets/{petId}", "", "endpoint_removed", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking_and_added_method_is_not(self) -> None:
        item = self.candidate["paths"]["/pets"]
        item["put"] = item.pop("post")
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report),
            [
                ("POST", "/pets", "", "endpoint_removed", True),
                ("PUT", "/pets", "", "endpoint_added", False),
            ],
        )

    def test_removed_response_status_is_breaking(self) -> None:
        del self.candidate["paths"]["/pets"]["post"]["responses"]["400"]
        self.candidate["paths"]["/pets"]["post"]["responses"]["409"] = {"description": "conflict"}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report),
            [
                ("POST", "/pets", "responses/400", "response_status_removed", True),
                ("POST", "/pets", "responses/409", "response_status_added", False),
            ],
        )

    def test_integer_status_codes_match_string_codes(self) -> None:
        responses = self.candidate["paths"]["/pets"]["post"]["responses"]
        responses[201] = responses.pop("201")
        self.assertEqual(diff_openapi(BASE, self.candidate).changes, ())

    def test_new_required_parameter_is_breaking(self) -> None:
        self.candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "species", "in": "query", "required": True, "schema": {"type": "string"}}
        )
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report),
            [("GET", "/pets", "parameters/query/species", "required_parameter_added", True)],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_parameter_becoming_required_is_breaking(self) -> None:
        self.candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report),
            [("GET", "/pets", "parameters/query/limit", "parameter_became_required", True)],
        )

    def test_operation_parameter_overrides_path_level_parameter(self) -> None:
        self.candidate["paths"]["/pets/{petId}"]["delete"]["parameters"] = [
            {"name": "petId", "in": "path", "required": True, "schema": {"type": "integer"}}
        ]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report),
            [("DELETE", "/pets/{petId}", "parameters/path/petId", "type_changed", True)],
        )

    def test_additive_optional_fields_are_not_breaking(self) -> None:
        self.candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "offset", "in": "query", "schema": {"type": "integer"}}
        )
        _at(self.candidate, CREATE_BODY)["properties"]["nickname"] = {"type": "string"}
        _at(self.candidate, LIST_ITEM)["properties"]["age"] = {"type": "integer"}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report),
            [
                ("GET", "/pets", "parameters/query/offset", "optional_parameter_added", False),
                (
                    "GET", "/pets", "responses/200/application/json/items/properties/age",
                    "property_added", False,
                ),
                ("POST", "/pets", "requestBody/application/json/properties/nickname", "property_added", False),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self) -> None:
        body = _at(self.candidate, CREATE_BODY)
        body["required"] = ["name", "status"]
        body["properties"]["tag"] = {"type": "string"}
        body["required"].append("tag")
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report),
            [
                ("POST", "/pets", "requestBody/application/json/properties/status", "property_became_required", True),
                ("POST", "/pets", "requestBody/application/json/properties/tag", "required_property_added", True),
            ],
        )

    def test_request_body_becoming_required_is_breaking(self) -> None:
        self.candidate["paths"]["/pets/{petId}"]["delete"]["requestBody"] = {
            "required": True,
            "content": {"application/json": {"schema": {"type": "object"}}},
        }
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report),
            [
                ("DELETE", "/pets/{petId}", "requestBody", "request_body_became_required", True),
                ("DELETE", "/pets/{petId}", "requestBody/application/json", "media_type_added", False),
            ],
        )

    def test_narrowed_enum_is_breaking_and_widened_enum_is_not(self) -> None:
        _at(self.candidate, CREATE_BODY)["properties"]["status"]["enum"] = ["available", "pending"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report),
            [
                ("POST", "/pets", "requestBody/application/json/properties/status", "enum_narrowed", True),
                ("POST", "/pets", "requestBody/application/json/properties/status", "enum_widened", False),
            ],
        )
        self.assertIn("'sold'", report.changes[0].message)

    def test_removed_response_property_is_breaking(self) -> None:
        del _at(self.candidate, LIST_ITEM)["properties"]["id"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report),
            [("GET", "/pets", "responses/200/application/json/items/properties/id", "property_removed", True)],
        )

    def test_removed_request_property_is_not_breaking(self) -> None:
        del _at(self.candidate, CREATE_BODY)["properties"]["status"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report),
            [("POST", "/pets", "requestBody/application/json/properties/status", "property_removed", False)],
        )

    def test_nested_schema_diffs_are_located(self) -> None:
        owner = _at(self.candidate, LIST_ITEM)["properties"]["owner"]
        owner["properties"] = {"email": {"type": "string"}}
        report = diff_openapi(BASE, self.candidate)
        prefix = "responses/200/application/json/items/properties/owner/properties/"
        self.assertEqual(
            _summary(report),
            [
                ("GET", "/pets", prefix + "email", "property_added", False),
                ("GET", "/pets", prefix + "name", "property_removed", True),
            ],
        )

    def test_response_property_becoming_optional_is_breaking(self) -> None:
        _at(self.candidate, LIST_ITEM)["required"] = []
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report),
            [
                (
                    "GET", "/pets", "responses/200/application/json/items/properties/id",
                    "property_became_optional", True,
                )
            ],
        )

    def test_removed_media_type_is_breaking(self) -> None:
        content = self.candidate["paths"]["/pets"]["post"]["requestBody"]["content"]
        content["application/xml"] = content.pop("application/json")
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report),
            [
                ("POST", "/pets", "requestBody/application/json", "media_type_removed", True),
                ("POST", "/pets", "requestBody/application/xml", "media_type_added", False),
            ],
        )

    def test_changes_are_sorted_and_deterministic(self) -> None:
        del self.candidate["paths"]["/pets/{petId}"]
        del _at(self.candidate, LIST_ITEM)["properties"]["id"]
        self.candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        self.candidate["paths"]["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        report = diff_openapi(BASE, self.candidate)
        keys = [(c.path, c.method, c.location, c.kind) for c in report.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(report, diff_openapi(copy.deepcopy(BASE), copy.deepcopy(self.candidate)))
        self.assertEqual(len(report.breaking_changes), 3)

    def test_to_dict_includes_gate_verdict(self) -> None:
        del self.candidate["paths"]["/pets/{petId}"]
        payload = diff_openapi(BASE, self.candidate).to_dict()
        self.assertTrue(payload["has_breaking_changes"])
        self.assertEqual(payload["changes"][0]["kind"], "endpoint_removed")

    def test_missing_paths_are_treated_as_empty(self) -> None:
        report = diff_openapi({"openapi": "3.1.0"}, {"openapi": "3.1.0"})
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(report.changes, ())

    def test_non_mapping_document_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi(BASE, ["not", "a", "spec"])

    def test_change_record_fields(self) -> None:
        change = ApiChange("/pets", "GET", "", "endpoint_removed", True, "GET /pets was removed")
        self.assertEqual(change.to_dict()["method"], "GET")


if __name__ == "__main__":
    unittest.main()
