import copy
import unittest

from repo_ready.openapi_diff_d26o8b_138 import (
    BREAKING_KINDS,
    CHANGE_KINDS,
    ApiChange,
    OpenApiDiffReport,
    diff_openapi,
)

BASE = {
    "openapi": "3.0.3",
    "paths": {
        "/pets": {
            "parameters": [{"name": "X-Trace", "in": "header", "schema": {"type": "string"}}],
            "get": {
                "parameters": [
                    {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                    {"name": "status", "in": "query", "schema": {"type": "string", "enum": ["a", "b", "c"]}},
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
                    "404": {"description": "missing"},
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
                                    "owner": {
                                        "type": "object",
                                        "properties": {
                                            "email": {"type": "string"},
                                            "address": {
                                                "type": "object",
                                                "properties": {"city": {"type": "string"}},
                                            },
                                        },
                                    },
                                },
                            }
                        }
                    },
                },
                "responses": {"201": {"description": "created"}},
            },
        },
        "/pets/{id}": {
            "delete": {
                "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
                "responses": {"204": {"description": "deleted"}},
            }
        },
    },
    "components": {
        "schemas": {
            "Pet": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "kind": {"type": "string", "enum": ["cat", "dog"]},
                },
            }
        }
    },
}


def _candidate():
    return copy.deepcopy(BASE)


def _kinds(report):
    return [(c.path, c.method, c.location, c.kind) for c in report.changes]


def _post_schema(spec):
    return spec["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]


class TestOpenApiDiff(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        report = diff_openapi(BASE, _candidate())
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_is_breaking(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets/{id}"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("/pets/{id}", "", "", "path_removed")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_operation_is_breaking_and_added_is_not(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets"]["post"]
        candidate["paths"]["/pets/{id}"]["get"] = {"responses": {"200": {"description": "ok"}}}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/pets", "POST", "", "operation_removed"),
                ("/pets/{id}", "GET", "", "operation_added"),
            ],
        )
        self.assertEqual([c.breaking for c in report.changes], [True, False])

    def test_removed_response_status_is_breaking(self) -> None:
        candidate = _candidate()
        responses = candidate["paths"]["/pets"]["get"]["responses"]
        del responses["404"]
        responses["500"] = {"description": "error"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/pets", "GET", "responses[404]", "response_removed"),
                ("/pets", "GET", "responses[500]", "response_added"),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_new_required_parameter_is_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "tenant", "in": "query", "required": True, "schema": {"type": "string"}}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("/pets", "GET", "parameters[query:tenant]", "parameter_required")])
        self.assertTrue(report.has_breaking_changes)

    def test_existing_parameter_made_required_is_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("/pets", "GET", "parameters[query:limit]", "parameter_required")])
        self.assertIn("is now required", report.changes[0].message)

    def test_path_level_parameter_applies_to_operations(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets"]["parameters"][0]["required"] = True
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/pets", "GET", "parameters[header:X-Trace]", "parameter_required"),
                ("/pets", "POST", "parameters[header:X-Trace]", "parameter_required"),
            ],
        )

    def test_optional_parameter_added_is_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("/pets", "GET", "parameters[query:offset]", "parameter_added")])
        self.assertFalse(report.has_breaking_changes)

    def test_narrowed_parameter_enum_is_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"][1]["schema"]["enum"] = ["a", "b"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("/pets", "GET", "parameters[query:status]", "enum_narrowed")])
        self.assertIn('"c"', report.changes[0].message)
        self.assertTrue(report.has_breaking_changes)

    def test_widened_enum_is_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"][1]["schema"]["enum"] = ["a", "b", "c", "d"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("/pets", "GET", "parameters[query:status]", "enum_widened")])
        self.assertFalse(report.has_breaking_changes)

    def test_additive_optional_request_field_is_not_breaking(self) -> None:
        candidate = _candidate()
        _post_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [("/pets", "POST", "requestBody[application/json].nickname", "request_property_added")],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_new_required_request_field_is_breaking(self) -> None:
        candidate = _candidate()
        schema = _post_schema(candidate)
        schema["properties"]["species"] = {"type": "string"}
        schema["required"].append("species")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [("/pets", "POST", "requestBody[application/json].species", "request_property_required")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_existing_request_field_made_required_is_breaking(self) -> None:
        candidate = _candidate()
        _post_schema(candidate)["required"] = ["name", "owner"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [("/pets", "POST", "requestBody[application/json].owner", "request_property_required")],
        )

    def test_nested_request_schema_diffs(self) -> None:
        candidate = _candidate()
        owner = _post_schema(candidate)["properties"]["owner"]
        owner["properties"]["address"]["properties"]["zip"] = {"type": "string"}
        owner["properties"]["address"]["required"] = ["zip"]
        owner["properties"]["email"]["type"] = "integer"
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/pets", "POST", "requestBody[application/json].owner.address.zip", "request_property_required"),
                ("/pets", "POST", "requestBody[application/json].owner.email", "type_changed"),
            ],
        )
        self.assertTrue(all(c.breaking for c in report.changes))

    def test_nested_optional_field_added_is_not_breaking(self) -> None:
        candidate = _candidate()
        owner = _post_schema(candidate)["properties"]["owner"]
        owner["properties"]["address"]["properties"]["zip"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [("/pets", "POST", "requestBody[application/json].owner.address.zip", "request_property_added")],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_removed_response_property_through_ref_and_items_is_breaking(self) -> None:
        candidate = _candidate()
        pet = candidate["components"]["schemas"]["Pet"]
        del pet["properties"]["name"]
        pet["properties"]["age"] = {"type": "integer"}
        pet["properties"]["kind"]["enum"] = ["cat"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/pets", "GET", "responses[200][application/json][].age", "response_property_added"),
                ("/pets", "GET", "responses[200][application/json][].kind", "enum_narrowed"),
                ("/pets", "GET", "responses[200][application/json][].name", "response_property_removed"),
            ],
        )
        self.assertEqual([c.breaking for c in report.changes], [False, True, True])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_request_media_type_is_breaking(self) -> None:
        candidate = _candidate()
        content = candidate["paths"]["/pets"]["post"]["requestBody"]["content"]
        content["application/xml"] = content.pop("application/json")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/pets", "POST", "requestBody[application/json]", "media_type_removed"),
                ("/pets", "POST", "requestBody[application/xml]", "media_type_added"),
            ],
        )

    def test_recursive_schema_terminates(self) -> None:
        base = {
            "paths": {"/tree": {"get": {"responses": {"200": {"content": {"application/json": {
                "schema": {"$ref": "#/components/schemas/Node"}}}}}}}},
            "components": {"schemas": {"Node": {
                "type": "object",
                "properties": {"children": {"type": "array", "items": {"$ref": "#/components/schemas/Node"}}},
            }}},
        }
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        report = diff_openapi(base, candidate)
        self.assertEqual(
            _kinds(report),
            [("/tree", "GET", "responses[200][application/json].label", "response_property_added")],
        )

    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets/{id}"]
        candidate["paths"]["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        _post_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        first = diff_openapi(BASE, candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        keys = [(c.path, c.method, c.location, c.kind, c.message) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(first.breaking_changes), 2)
        payload = first.to_dict()
        self.assertTrue(payload["has_breaking_changes"])
        self.assertEqual(payload["changes"][0]["path"], "/owners")

    def test_every_kind_is_classified(self) -> None:
        self.assertTrue(BREAKING_KINDS < CHANGE_KINDS)
        change = ApiChange("/a", "GET", "", "operation_added", False, "GET /a was added")
        self.assertEqual(change.to_dict()["kind"], "operation_added")

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)


if __name__ == "__main__":
    unittest.main()
