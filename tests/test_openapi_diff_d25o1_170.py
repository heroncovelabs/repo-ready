import copy
import unittest

from repo_ready.openapi_diff_d25o1_170 import ApiChange, OpenApiDiffReport, diff_openapi

BASE = {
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
                                "schema": {"type": "array", "items": {"$ref": "#/components/schemas/Pet"}},
                            },
                        },
                    },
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
                            },
                        },
                    },
                },
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/pets/{petId}": {
            "parameters": [{"name": "petId", "in": "path", "schema": {"type": "string"}}],
            "delete": {"responses": {"204": {"description": "deleted"}}},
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
                    "tag": {"type": "string"},
                },
            },
        },
    },
}


def _candidate():
    return copy.deepcopy(BASE)


def _post_schema(document):
    return document["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]


def _records(report):
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in report.changes]


class TestOpenApiDiff(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        report = diff_openapi(BASE, _candidate())
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_is_breaking(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/pets/{petId}", "", "", "path_removed", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking_and_added_method_is_not(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets"]["post"]
        candidate["paths"]["/pets/{petId}"]["get"] = {"responses": {"200": {"description": "ok"}}}
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("/pets", "POST", "", "operation_removed", True),
                ("/pets/{petId}", "GET", "", "operation_added", False),
            ],
        )

    def test_added_path_is_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/owners", "", "", "path_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_response_status_is_breaking(self) -> None:
        candidate = _candidate()
        responses = candidate["paths"]["/pets"]["post"]["responses"]
        del responses["400"]
        responses["409"] = {"description": "conflict"}
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("/pets", "POST", "response 400", "response_removed", True),
                ("/pets", "POST", "response 409", "response_added", False),
            ],
        )

    def test_newly_required_parameter_is_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("/pets", "GET", "parameter header:X-Tenant", "parameter_added", True),
                ("/pets", "GET", "parameter query:limit", "parameter_required", True),
            ],
        )

    def test_optional_parameter_added_and_parameter_removed(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"] = [
            {"name": "offset", "in": "query", "schema": {"type": "integer"}},
        ]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("/pets", "GET", "parameter query:limit", "parameter_removed", True),
                ("/pets", "GET", "parameter query:offset", "parameter_added", False),
            ],
        )

    def test_path_level_parameters_are_merged(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets/{petId}"]["delete"]["parameters"] = [
            {"name": "petId", "in": "path", "required": True, "schema": {"type": "integer"}},
        ]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/pets/{petId}", "DELETE", "parameter path:petId#", "type_changed", True)],
        )

    def test_newly_required_request_field_is_breaking(self) -> None:
        candidate = _candidate()
        schema = _post_schema(candidate)
        schema["required"].append("status")
        schema["properties"]["age"] = {"type": "integer"}
        schema["required"].append("age")
        location = "request application/json#/properties/"
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("/pets", "POST", location + "age", "property_added", True),
                ("/pets", "POST", location + "status", "required_added", True),
            ],
        )

    def test_additive_optional_fields_are_not_breaking(self) -> None:
        candidate = _candidate()
        _post_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        candidate["components"]["schemas"]["Pet"]["properties"]["color"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("/pets", "GET", "response 200 application/json#/items/properties/color", "property_added", False),
                ("/pets", "POST", "request application/json#/properties/nickname", "property_added", False),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        candidate = _candidate()
        _post_schema(candidate)["properties"]["status"]["enum"] = ["available", "pending"]
        changes = diff_openapi(BASE, candidate).changes
        self.assertEqual(
            [(c.kind, c.breaking) for c in changes],
            [("enum_narrowed", True), ("enum_widened", False)],
        )
        self.assertIn('"sold"', changes[0].message)

    def test_removed_response_property_via_ref_is_breaking(self) -> None:
        candidate = _candidate()
        del candidate["components"]["schemas"]["Pet"]["properties"]["tag"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "GET", "response 200 application/json#/items/properties/tag", "property_removed", True)],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_response_required_direction(self) -> None:
        candidate = _candidate()
        pet = candidate["components"]["schemas"]["Pet"]
        pet["required"] = ["name"]
        location = "response 200 application/json#/items/properties/"
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("/pets", "GET", location + "id", "required_removed", True),
                ("/pets", "GET", location + "name", "required_added", False),
            ],
        )

    def test_nested_schema_diffs(self) -> None:
        candidate = _candidate()
        owner = _post_schema(candidate)["properties"]["owner"]
        owner["required"] = ["email"]
        owner["properties"]["phone"] = {"type": "string"}
        owner["properties"]["email"]["type"] = "integer"
        location = "request application/json#/properties/owner/properties/"
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("/pets", "POST", location + "email", "required_added", True),
                ("/pets", "POST", location + "email", "type_changed", True),
                ("/pets", "POST", location + "phone", "property_added", False),
            ],
        )

    def test_request_body_and_media_type_changes(self) -> None:
        candidate = _candidate()
        content = candidate["paths"]["/pets"]["post"]["requestBody"]["content"]
        content["application/xml"] = content.pop("application/json")
        candidate["paths"]["/pets/{petId}"]["delete"]["requestBody"] = {
            "content": {"application/json": {"schema": {"type": "object"}}},
        }
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("/pets", "POST", "request application/json", "media_type_removed", True),
                ("/pets", "POST", "request application/xml", "media_type_added", False),
                ("/pets/{petId}", "DELETE", "request", "request_body_added", False),
            ],
        )

    def test_recursive_refs_terminate(self) -> None:
        base = {
            "paths": {"/nodes": {"get": {"responses": {"200": {"content": {"application/json": {
                "schema": {"$ref": "#/components/schemas/Node"},
            }}}}}}},
            "components": {"schemas": {"Node": {
                "type": "object",
                "properties": {"child": {"$ref": "#/components/schemas/Node"}, "label": {"type": "string"}},
            }}},
        }
        candidate = copy.deepcopy(base)
        del candidate["components"]["schemas"]["Node"]["properties"]["label"]
        self.assertEqual(
            _records(diff_openapi(base, candidate)),
            [("/nodes", "GET", "response 200 application/json#/properties/label", "property_removed", True)],
        )

    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]
        del candidate["components"]["schemas"]["Pet"]["properties"]["tag"]
        _post_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        first = diff_openapi(BASE, candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertTrue(all(isinstance(change, ApiChange) for change in first.changes))
        self.assertEqual(first.to_dict()["has_breaking_changes"], True)
        self.assertEqual(len(first.breaking_changes), 2)

    def test_invalid_input(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)
        broken = _candidate()
        _post_schema(broken)["properties"]["owner"] = {"$ref": "#/components/schemas/Missing"}
        with self.assertRaises(ValueError):
            diff_openapi(BASE, broken)


if __name__ == "__main__":
    unittest.main()
