import copy
import unittest

from repo_ready.openapi_diff_d25o6b_077 import ApiChange, OpenApiDiffReport, diff_openapi

JSON = "application/json"

BASE = {
    "openapi": "3.0.3",
    "info": {"title": "Pets", "version": "1.0.0"},
    "paths": {
        "/pets": {
            "get": {
                "parameters": [
                    {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                    {"name": "status", "in": "query", "schema": {"type": "string", "enum": ["available", "sold"]}},
                ],
                "responses": {
                    "200": {
                        "description": "ok",
                        "content": {
                            JSON: {
                                "schema": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "required": ["id"],
                                        "properties": {
                                            "id": {"type": "integer"},
                                            "name": {"type": "string"},
                                        },
                                    },
                                }
                            }
                        },
                    }
                },
            },
            "post": {
                "requestBody": {
                    "required": True,
                    "content": {
                        JSON: {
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
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/pets/{petId}": {
            "parameters": [{"name": "petId", "in": "path", "required": True, "schema": {"type": "string"}}],
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
    },
}

LIST_ITEM = ("paths", "/pets", "get", "responses", "200", "content", JSON, "schema", "items")
CREATE_BODY = ("paths", "/pets", "post", "requestBody", "content", JSON, "schema")
REQUEST_PREFIX = "requestBody/content/application~1json/schema"
RESPONSE_PREFIX = "responses/200/content/application~1json/schema/items"


def _candidate():
    return copy.deepcopy(BASE)


def _at(spec, keys):
    for key in keys:
        spec = spec[key]
    return spec


def _records(report):
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in report.changes]


class TestIdentical(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        report = diff_openapi(BASE, _candidate())
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(report.to_dict(), {"changes": [], "has_breaking_changes": False})

    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            diff_openapi(BASE, ["not", "a", "spec"])


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_reports_each_operation(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("/pets/{petId}", "delete", "", "endpoint_removed", True),
                ("/pets/{petId}", "get", "", "endpoint_removed", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]["delete"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/pets/{petId}", "delete", "", "endpoint_removed", True)])
        self.assertIn("DELETE /pets/{petId}", report.changes[0].message)

    def test_removed_response_status_code(self):
        candidate = _candidate()
        del candidate["paths"]["/pets"]["post"]["responses"]["400"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/pets", "post", "responses/400", "response_removed", True)])

    def test_removed_response_property(self):
        candidate = _candidate()
        del _at(candidate, LIST_ITEM)["properties"]["name"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "get", f"{RESPONSE_PREFIX}/properties/name", "property_removed", True)],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_parameter(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"].pop(0)
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/pets", "get", "parameters/query/limit", "parameter_removed", True)])

    def test_removed_media_type(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["post"]["requestBody"]["content"] = {"application/xml": {}}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("/pets", "post", "requestBody/content/application~1json", "media_type_removed", True),
                ("/pets", "post", "requestBody/content/application~1xml", "media_type_added", False),
            ],
        )


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "get", "parameters/header/X-Tenant", "required_parameter_added", True)],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_new_optional_parameter_is_not_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "get", "parameters/query/offset", "optional_parameter_added", False)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_parameter_becoming_required_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "get", "parameters/query/limit", "parameter_became_required", True)],
        )

    def test_operation_parameter_overrides_path_parameter(self):
        candidate = _candidate()
        candidate["paths"]["/pets/{petId}"]["get"]["parameters"] = [
            {"name": "petId", "in": "path", "required": True, "schema": {"type": "integer"}}
        ]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/pets/{petId}", "get", "parameters/path/petId/schema", "type_changed", True)],
        )

    def test_narrowed_parameter_enum_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"][1]["schema"]["enum"] = ["available"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "get", "parameters/query/status/schema", "enum_narrowed", True)],
        )

    def test_request_body_becoming_required_is_breaking(self):
        base = _candidate()
        base["paths"]["/pets"]["post"]["requestBody"]["required"] = False
        report = diff_openapi(base, BASE)
        self.assertEqual(
            _records(report),
            [("/pets", "post", "requestBody", "request_body_became_required", True)],
        )


class TestAdditiveChanges(unittest.TestCase):
    def test_additive_optional_request_field_is_not_breaking(self):
        candidate = _candidate()
        _at(candidate, CREATE_BODY)["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "post", f"{REQUEST_PREFIX}/properties/nickname", "property_added", False)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_additive_response_field_endpoint_and_status_are_not_breaking(self):
        candidate = _candidate()
        _at(candidate, LIST_ITEM)["properties"]["tag"] = {"type": "string"}
        candidate["paths"]["/pets"]["post"]["responses"]["409"] = {"description": "conflict"}
        candidate["paths"]["/stores"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("/pets", "get", f"{RESPONSE_PREFIX}/properties/tag", "property_added", False),
                ("/pets", "post", "responses/409", "response_added", False),
                ("/stores", "get", "", "endpoint_added", False),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_new_required_request_field_is_breaking(self):
        candidate = _candidate()
        body = _at(candidate, CREATE_BODY)
        body["properties"]["species"] = {"type": "string"}
        body["required"].append("species")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "post", f"{REQUEST_PREFIX}/properties/species", "required_property_added", True)],
        )

    def test_existing_request_field_becoming_required_is_breaking(self):
        candidate = _candidate()
        _at(candidate, CREATE_BODY)["required"].append("owner")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "post", f"{REQUEST_PREFIX}/properties/owner", "property_became_required", True)],
        )

    def test_widened_request_enum_is_not_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"][1]["schema"]["enum"].append("pending")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "get", "parameters/query/status/schema", "enum_widened", False)],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_property_changes(self):
        candidate = _candidate()
        owner = _at(candidate, CREATE_BODY)["properties"]["owner"]
        owner["properties"]["address"]["properties"]["zip"] = {"type": "string"}
        owner["properties"]["address"]["required"] = ["zip"]
        del owner["properties"]["email"]
        report = diff_openapi(BASE, candidate)
        owner_location = f"{REQUEST_PREFIX}/properties/owner/properties"
        self.assertEqual(
            _records(report),
            [
                ("/pets", "post", f"{owner_location}/address/properties/zip", "required_property_added", True),
                ("/pets", "post", f"{owner_location}/email", "property_removed", True),
            ],
        )

    def test_nested_response_array_item_changes(self):
        candidate = _candidate()
        item = _at(candidate, LIST_ITEM)
        item["properties"]["name"]["enum"] = ["rex"]
        item["required"] = []
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("/pets", "get", f"{RESPONSE_PREFIX}/properties/id", "property_became_optional", True),
                ("/pets", "get", f"{RESPONSE_PREFIX}/properties/name", "enum_narrowed", True),
            ],
        )

    def test_widened_response_enum_is_breaking(self):
        base = _candidate()
        _at(base, LIST_ITEM)["properties"]["name"]["enum"] = ["rex"]
        candidate = _candidate()
        _at(candidate, LIST_ITEM)["properties"]["name"]["enum"] = ["rex", "fido"]
        report = diff_openapi(base, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "get", f"{RESPONSE_PREFIX}/properties/name", "enum_widened", True)],
        )


class TestDeterminism(unittest.TestCase):
    def test_order_independent_of_insertion_order(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]["delete"]
        del _at(candidate, LIST_ITEM)["properties"]["name"]
        candidate["paths"]["/pets"]["get"]["parameters"].reverse()
        candidate["paths"]["/a"] = {"get": {"responses": {}}}
        reordered = copy.deepcopy(candidate)
        reordered["paths"] = dict(reversed(list(reordered["paths"].items())))

        first = diff_openapi(BASE, candidate)
        second = diff_openapi(BASE, reordered)
        self.assertEqual(first, second)
        keys = [(c.path, c.method, c.location, c.kind) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertTrue(first.has_breaking_changes)
        self.assertEqual(len(first.breaking_changes), 2)
        self.assertTrue(all(isinstance(change, ApiChange) for change in first.changes))
        self.assertEqual(first.to_dict()["changes"][0]["path"], "/a")


if __name__ == "__main__":
    unittest.main()
