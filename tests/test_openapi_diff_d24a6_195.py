import copy
import unittest

from repo_ready.openapi_diff_d24a6_195 import (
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
                "parameters": [
                    {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                ],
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
                    "content": {"application/json": {"schema": {"$ref": "#/components/schemas/NewPet"}}}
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
                "required": ["id"],
                "properties": {
                    "id": {"type": "string"},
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
                    "owner": {
                        "type": "object",
                        "properties": {"email": {"type": "string"}},
                    },
                },
            },
        }
    },
}


def _candidate():
    return copy.deepcopy(BASE)


def _records(report):
    return [(c.kind, c.path, c.method, c.location) for c in report.changes]


class TestIdenticalDocuments(unittest.TestCase):
    def test_no_changes(self):
        report = diff_openapi(BASE, _candidate())
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_kind_tables_are_consistent(self):
        self.assertTrue(BREAKING_KINDS <= set(CHANGE_KINDS))
        self.assertEqual(len(CHANGE_KINDS), len(set(CHANGE_KINDS)))

    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("path_removed", "/pets/{petId}", "", "")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]["delete"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("operation_removed", "/pets/{petId}", "DELETE", "")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_response_status(self):
        candidate = _candidate()
        del candidate["paths"]["/pets"]["post"]["responses"]["400"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("response_removed", "/pets", "POST", "response 400")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_response_property(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["Pet"]["properties"]["name"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("response_field_removed", "/pets", "GET", "response 200 application/json $[].name")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_parameter(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"] = []
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("parameter_removed", "/pets", "GET", "parameter query:limit")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_request_media_type(self):
        candidate = _candidate()
        content = candidate["paths"]["/pets"]["post"]["requestBody"]["content"]
        content["application/xml"] = content.pop("application/json")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("request_media_type_removed", "/pets", "POST", "request application/json"),
                ("request_media_type_added", "/pets", "POST", "request application/xml"),
            ],
        )
        self.assertTrue(report.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report), [("required_parameter_added", "/pets", "GET", "parameter header:X-Tenant")]
        )
        self.assertTrue(report.has_breaking_changes)

    def test_parameter_becoming_required_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("parameter_became_required", "/pets", "GET", "parameter query:limit")])
        self.assertTrue(report.has_breaking_changes)

    def test_new_optional_parameter_is_not_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "offset", "in": "query", "schema": {"type": "integer"}}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("optional_parameter_added", "/pets", "GET", "parameter query:offset")])
        self.assertFalse(report.has_breaking_changes)

    def test_path_level_parameters_apply_to_operations(self):
        candidate = _candidate()
        candidate["paths"]["/pets/{petId}"]["parameters"][0]["schema"] = {"type": "integer"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("type_changed", "/pets/{petId}", "GET", "parameter path:petId $"),
                ("type_changed", "/pets/{petId}", "DELETE", "parameter path:petId $"),
            ],
        )


class TestRequestSchemaFields(unittest.TestCase):
    def test_additive_optional_field_is_not_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("optional_field_added", "/pets", "POST", "request application/json $.nickname")],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_field_is_breaking(self):
        candidate = _candidate()
        schema = candidate["components"]["schemas"]["NewPet"]
        schema["properties"]["tag"] = {"type": "string"}
        schema["required"] = ["name", "tag", "status"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("field_became_required", "/pets", "POST", "request application/json $.status"),
                ("required_field_added", "/pets", "POST", "request application/json $.tag"),
            ],
        )
        self.assertTrue(all(change.breaking for change in report.changes))

    def test_narrowed_enum_is_breaking_and_widened_is_not(self):
        candidate = _candidate()
        status = candidate["components"]["schemas"]["NewPet"]["properties"]["status"]
        status["enum"] = ["available", "pending"]
        narrowed = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(narrowed), [("enum_narrowed", "/pets", "POST", "request application/json $.status")]
        )
        self.assertTrue(narrowed.has_breaking_changes)

        status["enum"] = ["available", "pending", "sold", "reserved"]
        widened = diff_openapi(BASE, candidate)
        self.assertEqual(_records(widened), [("enum_widened", "/pets", "POST", "request application/json $.status")])
        self.assertFalse(widened.has_breaking_changes)

    def test_request_body_becoming_required_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["post"]["requestBody"]["required"] = True
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("request_body_became_required", "/pets", "POST", "request")])
        self.assertTrue(report.has_breaking_changes)


class TestNestedSchemaDiffs(unittest.TestCase):
    def test_nested_request_field_changes(self):
        candidate = _candidate()
        owner = candidate["components"]["schemas"]["NewPet"]["properties"]["owner"]
        owner["properties"]["phone"] = {"type": "string"}
        owner["properties"]["email"] = {"type": "integer"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("type_changed", "/pets", "POST", "request application/json $.owner.email"),
                ("optional_field_added", "/pets", "POST", "request application/json $.owner.phone"),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_nested_response_field_removed_through_array_items(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["Pet"]["properties"]["owner"]["properties"]["phone"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("response_field_removed", "/pets", "GET", "response 200 application/json $[].owner.phone")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_additive_response_field_is_not_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["Pet"]["properties"]["owner"]["properties"]["city"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("response_field_added", "/pets", "GET", "response 200 application/json $[].owner.city")],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_recursive_references_terminate(self):
        base = _candidate()
        base["components"]["schemas"]["Pet"]["properties"]["parent"] = {"$ref": "#/components/schemas/Pet"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Pet"]["properties"]["age"] = {"type": "integer"}
        report = diff_openapi(base, candidate)
        self.assertEqual(
            _records(report),
            [("response_field_added", "/pets", "GET", "response 200 application/json $[].age")],
        )


class TestDeterminism(unittest.TestCase):
    def _mixed_candidate(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]["delete"]
        candidate["paths"]["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/pets"]["post"]["responses"]["409"] = {"description": "conflict"}
        candidate["components"]["schemas"]["NewPet"]["properties"]["nickname"] = {"type": "string"}
        return candidate

    def test_changes_are_sorted_and_stable(self):
        first = diff_openapi(BASE, self._mixed_candidate())
        reordered = self._mixed_candidate()
        reordered["paths"] = dict(reversed(list(reordered["paths"].items())))
        second = diff_openapi(BASE, reordered)
        self.assertEqual(first, second)
        self.assertEqual(
            _records(first),
            [
                ("path_added", "/owners", "", ""),
                ("optional_field_added", "/pets", "POST", "request application/json $.nickname"),
                ("response_added", "/pets", "POST", "response 409"),
                ("operation_removed", "/pets/{petId}", "DELETE", ""),
            ],
        )
        self.assertTrue(first.has_breaking_changes)
        self.assertEqual([c.kind for c in first.breaking_changes], ["operation_removed"])

    def test_to_dict(self):
        report = diff_openapi(BASE, self._mixed_candidate())
        data = report.to_dict()
        self.assertTrue(data["has_breaking_changes"])
        self.assertEqual(len(data["changes"]), 4)
        self.assertEqual(
            ApiChange(**data["changes"][-1]),
            report.changes[-1],
        )


if __name__ == "__main__":
    unittest.main()
