import copy
import unittest

from repo_ready.openapi_diff_d26o7c_162 import ApiChange, OpenApiDiffReport, diff_openapi

JSON = "application/json"
BODY = f"#/requestBody/content/{JSON.replace('/', '~1')}/schema"
OK = f"#/responses/200/content/{JSON.replace('/', '~1')}/schema"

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
                            JSON: {
                                "schema": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "required": ["id"],
                                        "properties": {
                                            "id": {"type": "integer"},
                                            "name": {"type": "string"},
                                            "owner": {
                                                "type": "object",
                                                "properties": {
                                                    "email": {"type": "string"},
                                                    "phone": {"type": "string"},
                                                },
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
                        JSON: {
                            "schema": {
                                "type": "object",
                                "required": ["name"],
                                "properties": {
                                    "name": {"type": "string"},
                                    "status": {"type": "string", "enum": ["available", "pending", "sold"]},
                                    "tag": {"type": "string"},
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


def _candidate():
    return copy.deepcopy(BASE)


def _summary(report):
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in report.changes]


class TestIdentical(unittest.TestCase):
    def test_no_changes(self):
        report = diff_openapi(BASE, _candidate())
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            diff_openapi(BASE, ["not", "a", "spec"])


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self):
        cand = _candidate()
        del cand["paths"]["/pets/{petId}"]
        report = diff_openapi(BASE, cand)
        self.assertEqual(_summary(report), [("/pets/{petId}", "", "#", "path_removed", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_and_added_operation(self):
        cand = _candidate()
        del cand["paths"]["/pets/{petId}"]["delete"]
        cand["paths"]["/pets/{petId}"]["put"] = {"responses": {"200": {"description": "ok"}}}
        self.assertEqual(
            _summary(diff_openapi(BASE, cand)),
            [
                ("/pets/{petId}", "DELETE", "#", "operation_removed", True),
                ("/pets/{petId}", "PUT", "#", "operation_added", False),
            ],
        )

    def test_removed_response_status_code(self):
        cand = _candidate()
        del cand["paths"]["/pets"]["post"]["responses"]["400"]
        cand["paths"]["/pets"]["post"]["responses"]["422"] = {"description": "invalid"}
        self.assertEqual(
            _summary(diff_openapi(BASE, cand)),
            [
                ("/pets", "POST", "#/responses/400", "response_removed", True),
                ("/pets", "POST", "#/responses/422", "response_added", False),
            ],
        )

    def test_removed_parameter(self):
        cand = _candidate()
        cand["paths"]["/pets"]["get"]["parameters"] = []
        self.assertEqual(
            _summary(diff_openapi(BASE, cand)),
            [("/pets", "GET", "#/parameters/query:limit", "parameter_removed", True)],
        )

    def test_removed_response_property(self):
        cand = _candidate()
        del cand["paths"]["/pets"]["get"]["responses"]["200"]["content"][JSON]["schema"]["items"]["properties"]["name"]
        self.assertEqual(
            _summary(diff_openapi(BASE, cand)),
            [("/pets", "GET", f"{OK}/items/properties/name", "property_removed", True)],
        )

    def test_removed_request_property_is_not_breaking(self):
        cand = _candidate()
        del cand["paths"]["/pets"]["post"]["requestBody"]["content"][JSON]["schema"]["properties"]["tag"]
        report = diff_openapi(BASE, cand)
        self.assertEqual(_summary(report), [("/pets", "POST", f"{BODY}/properties/tag", "property_removed", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_media_type(self):
        cand = _candidate()
        del cand["paths"]["/pets"]["post"]["requestBody"]["content"][JSON]
        self.assertEqual(
            _summary(diff_openapi(BASE, cand)),
            [("/pets", "POST", "#/requestBody/content/application~1json", "media_type_removed", True)],
        )


class TestNewlyRequired(unittest.TestCase):
    def test_parameter_became_required(self):
        cand = _candidate()
        cand["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _summary(diff_openapi(BASE, cand)),
            [("/pets", "GET", "#/parameters/query:limit", "parameter_became_required", True)],
        )

    def test_required_parameter_added(self):
        cand = _candidate()
        cand["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        report = diff_openapi(BASE, cand)
        self.assertEqual(
            _summary(report),
            [("/pets", "GET", "#/parameters/header:X-Tenant", "required_parameter_added", True)],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_path_level_parameters_are_merged(self):
        cand = _candidate()
        cand["paths"]["/pets/{petId}"]["get"]["parameters"] = [
            {"name": "petId", "in": "path", "required": True, "schema": {"type": "integer"}}
        ]
        self.assertEqual(
            _summary(diff_openapi(BASE, cand)),
            [("/pets/{petId}", "GET", "#/parameters/path:petId/schema", "type_changed", True)],
        )

    def test_required_request_field_added(self):
        cand = _candidate()
        schema = cand["paths"]["/pets"]["post"]["requestBody"]["content"][JSON]["schema"]
        schema["properties"]["age"] = {"type": "integer"}
        schema["required"].append("age")
        self.assertEqual(
            _summary(diff_openapi(BASE, cand)),
            [("/pets", "POST", f"{BODY}/properties/age", "required_property_added", True)],
        )

    def test_existing_request_field_became_required(self):
        cand = _candidate()
        cand["paths"]["/pets"]["post"]["requestBody"]["content"][JSON]["schema"]["required"].append("tag")
        self.assertEqual(
            _summary(diff_openapi(BASE, cand)),
            [("/pets", "POST", f"{BODY}/properties/tag", "property_became_required", True)],
        )

    def test_request_body_became_required(self):
        base = _candidate()
        base["paths"]["/pets"]["post"]["requestBody"]["required"] = False
        self.assertEqual(
            _summary(diff_openapi(base, BASE)),
            [("/pets", "POST", "#/requestBody", "request_body_became_required", True)],
        )


class TestAdditive(unittest.TestCase):
    def test_optional_additions_are_not_breaking(self):
        cand = _candidate()
        get = cand["paths"]["/pets"]["get"]
        get["parameters"].append({"name": "offset", "in": "query", "schema": {"type": "integer"}})
        get["responses"]["200"]["content"][JSON]["schema"]["items"]["properties"]["age"] = {"type": "integer"}
        body = cand["paths"]["/pets"]["post"]["requestBody"]["content"][JSON]["schema"]
        body["properties"]["nickname"] = {"type": "string"}
        cand["paths"]["/stores"] = {"get": {"responses": {"200": {"description": "ok"}}}}

        report = diff_openapi(BASE, cand)
        self.assertEqual(
            _summary(report),
            [
                ("/pets", "GET", "#/parameters/query:offset", "optional_parameter_added", False),
                ("/pets", "GET", f"{OK}/items/properties/age", "optional_property_added", False),
                ("/pets", "POST", f"{BODY}/properties/nickname", "optional_property_added", False),
                ("/stores", "", "#", "path_added", False),
            ],
        )
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(report.breaking_changes, ())

    def test_enum_widened_is_not_breaking(self):
        cand = _candidate()
        status = cand["paths"]["/pets"]["post"]["requestBody"]["content"][JSON]["schema"]["properties"]["status"]
        status["enum"].append("reserved")
        report = diff_openapi(BASE, cand)
        self.assertEqual(_summary(report), [("/pets", "POST", f"{BODY}/properties/status", "enum_widened", False)])


class TestEnums(unittest.TestCase):
    def test_enum_narrowed_is_breaking(self):
        cand = _candidate()
        status = cand["paths"]["/pets"]["post"]["requestBody"]["content"][JSON]["schema"]["properties"]["status"]
        status["enum"] = ["available", "sold"]
        report = diff_openapi(BASE, cand)
        self.assertEqual(_summary(report), [("/pets", "POST", f"{BODY}/properties/status", "enum_narrowed", True)])
        self.assertIn("'pending'", report.changes[0].detail)
        self.assertTrue(report.has_breaking_changes)

    def test_enum_introduced_is_narrowing(self):
        cand = _candidate()
        tag = cand["paths"]["/pets"]["post"]["requestBody"]["content"][JSON]["schema"]["properties"]["tag"]
        tag["enum"] = ["cat", "dog"]
        self.assertEqual(
            _summary(diff_openapi(BASE, cand)),
            [("/pets", "POST", f"{BODY}/properties/tag", "enum_narrowed", True)],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_response_property_removed(self):
        cand = _candidate()
        items = cand["paths"]["/pets"]["get"]["responses"]["200"]["content"][JSON]["schema"]["items"]
        del items["properties"]["owner"]["properties"]["phone"]
        items["properties"]["owner"]["properties"]["address"] = {"type": "string"}
        report = diff_openapi(BASE, cand)
        self.assertEqual(
            _summary(report),
            [
                ("/pets", "GET", f"{OK}/items/properties/owner/properties/address", "optional_property_added", False),
                ("/pets", "GET", f"{OK}/items/properties/owner/properties/phone", "property_removed", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_nested_request_required_field_and_type_change(self):
        base = _candidate()
        body = base["paths"]["/pets"]["post"]["requestBody"]["content"][JSON]["schema"]
        body["properties"]["owner"] = {"type": "object", "properties": {"email": {"type": "string"}}}
        cand = copy.deepcopy(base)
        owner = cand["paths"]["/pets"]["post"]["requestBody"]["content"][JSON]["schema"]["properties"]["owner"]
        owner["properties"]["email"]["type"] = "integer"
        owner["properties"]["phone"] = {"type": "string"}
        owner["required"] = ["phone"]
        self.assertEqual(
            _summary(diff_openapi(base, cand)),
            [
                ("/pets", "POST", f"{BODY}/properties/owner/properties/email", "type_changed", True),
                ("/pets", "POST", f"{BODY}/properties/owner/properties/phone", "required_property_added", True),
            ],
        )

    def test_response_property_became_optional_is_breaking(self):
        cand = _candidate()
        cand["paths"]["/pets"]["get"]["responses"]["200"]["content"][JSON]["schema"]["items"]["required"] = []
        self.assertEqual(
            _summary(diff_openapi(BASE, cand)),
            [("/pets", "GET", f"{OK}/items/properties/id", "property_became_optional", True)],
        )


class TestDeterminism(unittest.TestCase):
    def test_sorted_and_independent_of_key_order(self):
        cand = _candidate()
        del cand["paths"]["/pets/{petId}"]["delete"]
        del cand["paths"]["/pets"]["post"]["responses"]["400"]
        cand["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        cand["paths"]["/a"] = {"get": {"responses": {}}}

        reordered = copy.deepcopy(cand)
        reordered["paths"] = dict(reversed(list(reordered["paths"].items())))

        first = diff_openapi(BASE, cand)
        second = diff_openapi(BASE, reordered)
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertTrue(all(isinstance(c, ApiChange) for c in first.changes))
        self.assertEqual([c.path for c in first.changes], ["/a", "/pets", "/pets", "/pets/{petId}"])


if __name__ == "__main__":
    unittest.main()
