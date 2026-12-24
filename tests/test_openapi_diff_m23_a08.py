import copy
import unittest

from repo_ready.openapi_diff_m23_a08 import (
    BREAKING_KINDS,
    ApiChange,
    OpenApiDiffReport,
    diff_openapi,
)

BASE = {
    "openapi": "3.0.3",
    "info": {"title": "Pets", "version": "1.0.0"},
    "paths": {
        "/pets": {
            "parameters": [{"name": "X-Tenant", "in": "header", "required": True, "schema": {"type": "string"}}],
            "get": {
                "parameters": [
                    {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                    {"$ref": "#/components/parameters/Status"},
                ],
                "responses": {
                    "200": {
                        "description": "ok",
                        "content": {
                            "application/json": {
                                "schema": {"type": "array", "items": {"$ref": "#/components/schemas/Pet"}}
                            }
                        },
                    },
                },
            },
            "post": {
                "requestBody": {
                    "content": {"application/json": {"schema": {"$ref": "#/components/schemas/NewPet"}}}
                },
                "responses": {
                    "201": {
                        "description": "created",
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/Pet"}}},
                    },
                    "400": {"description": "bad request"},
                },
            },
        },
        "/pets/{id}": {
            "get": {
                "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
                "responses": {"200": {"description": "ok"}},
            },
            "delete": {
                "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
                "responses": {"204": {"description": "deleted"}},
            },
        },
    },
    "components": {
        "parameters": {
            "Status": {
                "name": "status",
                "in": "query",
                "schema": {"type": "string", "enum": ["available", "pending", "sold"]},
            }
        },
        "schemas": {
            "Pet": {
                "type": "object",
                "required": ["id", "name"],
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "owner": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "email": {"type": "string"},
                        },
                    },
                },
            },
            "NewPet": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": {"type": "string"},
                    "kind": {"type": "string", "enum": ["cat", "dog", "bird"]},
                    "owner": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}, "phone": {"type": "string"}},
                    },
                },
            },
        },
    },
}


def _candidate():
    return copy.deepcopy(BASE)


def _records(report):
    return [(c.kind, c.path, c.method, c.location, c.breaking) for c in report.changes]


class TestOpenApiDiff(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        report = diff_openapi(BASE, _candidate())
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_is_breaking_for_every_method(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets/{id}"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("endpoint_removed", "/pets/{id}", "DELETE", "", True),
                ("endpoint_removed", "/pets/{id}", "GET", "", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking_and_added_method_is_not(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets/{id}"]["delete"]
        candidate["paths"]["/pets/{id}"]["patch"] = {"responses": {"200": {"description": "ok"}}}
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("endpoint_removed", "/pets/{id}", "DELETE", "", True),
                ("endpoint_added", "/pets/{id}", "PATCH", "", False),
            ],
        )

    def test_added_path_is_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("endpoint_added", "/owners", "GET", "", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_parameter_is_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "sort", "in": "query", "required": True, "schema": {"type": "string"}}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("parameter_required_added", "/pets", "GET", "parameters.query.limit", True),
                ("parameter_required_added", "/pets", "GET", "parameters.query.sort", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_optional_parameter_added_and_requirement_relaxed_are_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets"]["parameters"][0]["required"] = False
        candidate["paths"]["/pets"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("parameter_required_removed", "/pets", "GET", "parameters.header.X-Tenant", False),
                ("parameter_added", "/pets", "GET", "parameters.query.offset", False),
                ("parameter_required_removed", "/pets", "POST", "parameters.header.X-Tenant", False),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_removed_parameter_is_breaking(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets"]["get"]["parameters"][0]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("parameter_removed", "/pets", "GET", "parameters.query.limit", True)],
        )

    def test_narrowed_parameter_enum_via_ref_is_breaking(self) -> None:
        candidate = _candidate()
        candidate["components"]["parameters"]["Status"]["schema"]["enum"] = ["available", "sold"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("enum_narrowed", "/pets", "GET", "parameters.query.status", True)],
        )

    def test_newly_required_request_field_is_breaking(self) -> None:
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["required"] = ["name", "kind"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                (
                    "request_required_added", "/pets", "POST",
                    "requestBody.application/json.properties.kind", True,
                )
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_additive_optional_request_field_is_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["properties"]["age"] = {"type": "integer"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("request_property_added", "/pets", "POST", "requestBody.application/json.properties.age", False)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_additive_required_request_field_is_breaking(self) -> None:
        candidate = _candidate()
        schema = candidate["components"]["schemas"]["NewPet"]
        schema["properties"]["age"] = {"type": "integer"}
        schema["required"] = ["name", "age"]
        location = "requestBody.application/json.properties.age"
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("request_property_added", "/pets", "POST", location, False),
                ("request_required_added", "/pets", "POST", location, True),
            ],
        )

    def test_narrowed_and_widened_request_enum(self) -> None:
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["properties"]["kind"]["enum"] = ["cat", "dog", "fish"]
        location = "requestBody.application/json.properties.kind"
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("enum_narrowed", "/pets", "POST", location, True),
                ("enum_widened", "/pets", "POST", location, False),
            ],
        )
        self.assertIn('"bird"', report.changes[0].message)

    def test_request_body_becoming_required_is_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets"]["post"]["requestBody"]["required"] = True
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("request_body_required_added", "/pets", "POST", "requestBody", True)],
        )

    def test_nested_request_schema_diff(self) -> None:
        candidate = _candidate()
        owner = candidate["components"]["schemas"]["NewPet"]["properties"]["owner"]
        owner["properties"]["email"] = {"type": "string"}
        owner["required"] = ["phone"]
        prefix = "requestBody.application/json.properties.owner.properties."
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("request_property_added", "/pets", "POST", prefix + "email", False),
                ("request_required_added", "/pets", "POST", prefix + "phone", True),
            ],
        )

    def test_removed_nested_response_property_is_breaking(self) -> None:
        candidate = _candidate()
        del candidate["components"]["schemas"]["Pet"]["properties"]["owner"]["properties"]["email"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                (
                    "response_property_removed", "/pets", "GET",
                    "responses.200.application/json.items.properties.owner.properties.email", True,
                ),
                (
                    "response_property_removed", "/pets", "POST",
                    "responses.201.application/json.properties.owner.properties.email", True,
                ),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_added_response_property_is_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["components"]["schemas"]["Pet"]["properties"]["age"] = {"type": "integer"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            [change.kind for change in report.changes],
            ["response_property_added", "response_property_added"],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_response_status_codes(self) -> None:
        candidate = _candidate()
        responses = candidate["paths"]["/pets"]["post"]["responses"]
        del responses["400"]
        responses["409"] = {"description": "conflict"}
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("response_removed", "/pets", "POST", "responses.400", True),
                ("response_added", "/pets", "POST", "responses.409", False),
            ],
        )

    def test_integer_status_codes_match_string_codes(self) -> None:
        candidate = _candidate()
        responses = candidate["paths"]["/pets/{id}"]["delete"]["responses"]
        responses[204] = responses.pop("204")
        self.assertEqual(diff_openapi(BASE, candidate).changes, ())

    def test_type_change_is_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"][0]["schema"]["type"] = "string"
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("type_changed", "/pets", "GET", "parameters.query.limit", True)],
        )

    def test_removed_media_type_is_breaking(self) -> None:
        candidate = _candidate()
        content = candidate["paths"]["/pets"]["post"]["requestBody"]["content"]
        content["application/xml"] = content.pop("application/json")
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("request_media_type_removed", "/pets", "POST", "requestBody.application/json", True),
                ("request_media_type_added", "/pets", "POST", "requestBody.application/xml", False),
            ],
        )

    def test_recursive_refs_terminate(self) -> None:
        base = _candidate()
        base["components"]["schemas"]["Pet"]["properties"]["parent"] = {"$ref": "#/components/schemas/Pet"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Pet"]["properties"]["age"] = {"type": "integer"}
        report = diff_openapi(base, candidate)
        self.assertEqual(
            sorted({change.location for change in report.changes}),
            [
                "responses.200.application/json.items.properties.age",
                "responses.201.application/json.properties.age",
            ],
        )

    def test_output_is_deterministic_and_sorted(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets/{id}"]
        candidate["components"]["schemas"]["NewPet"]["required"] = ["name", "kind"]
        candidate["paths"]["/pets"]["get"]["parameters"].append({"name": "q", "in": "query"})
        reordered = copy.deepcopy(candidate)
        reordered["paths"] = dict(reversed(list(reordered["paths"].items())))
        first = diff_openapi(BASE, candidate)
        second = diff_openapi(BASE, reordered)
        self.assertEqual(first, second)
        keys = [(c.path, c.method, c.location, c.kind) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertTrue(first.has_breaking_changes)
        self.assertEqual(len(first.breaking_changes), 3)

    def test_to_dict_and_breaking_flags(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets/{id}"]["delete"]
        payload = diff_openapi(BASE, candidate).to_dict()
        self.assertEqual(
            payload,
            {
                "changes": [
                    {
                        "kind": "endpoint_removed",
                        "path": "/pets/{id}",
                        "method": "DELETE",
                        "location": "",
                        "breaking": True,
                        "message": "DELETE /pets/{id} was removed",
                    }
                ],
                "has_breaking_changes": True,
            },
        )
        change = ApiChange("endpoint_added", "/x", "GET", "", False, "")
        self.assertNotIn(change.kind, BREAKING_KINDS)

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)


if __name__ == "__main__":
    unittest.main()
