import copy
import unittest

from repo_ready.openapi_diff_d26o8b_177 import ApiChange, OpenApiDiffReport, diff_openapi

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
                                    "kind": {"type": "string", "enum": ["cat", "dog", "bird"]},
                                    "owner": {
                                        "type": "object",
                                        "properties": {
                                            "email": {"type": "string"},
                                        },
                                    },
                                },
                            },
                        },
                    },
                },
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/pets/{id}": {
            "delete": {"responses": {"204": {"description": "deleted"}}},
        },
    },
    "components": {
        "schemas": {
            "Pet": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "name": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    },
}


def _candidate():
    return copy.deepcopy(BASE)


def _request_schema(document):
    return document["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]


def _records(report):
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in report.changes]


class TestIdentical(unittest.TestCase):
    def test_no_changes(self):
        report = diff_openapi(BASE, _candidate())
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            diff_openapi(BASE, ["not", "a", "dict"])


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{id}"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/pets/{id}", "", "", "path_removed", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_operation(self):
        candidate = _candidate()
        del candidate["paths"]["/pets"]["post"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/pets", "post", "", "operation_removed", True)])

    def test_removed_response_status(self):
        candidate = _candidate()
        del candidate["paths"]["/pets"]["post"]["responses"]["400"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/pets", "post", "responses/400", "response_removed", True)])

    def test_removed_response_property_through_ref(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["Pet"]["properties"]["name"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [(
                "/pets", "get", "responses/200/application/json/items/properties/name",
                "response_property_removed", True,
            )],
        )

    def test_removed_parameter(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"] = []
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/pets", "get", "parameters/query/limit", "parameter_removed", True)])


class TestRequiredParams(unittest.TestCase):
    def test_parameter_became_required(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report), [("/pets", "get", "parameters/query/limit", "parameter_became_required", True)]
        )
        self.assertTrue(report.has_breaking_changes)

    def test_new_required_parameter(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report), [("/pets", "get", "parameters/header/X-Tenant", "parameter_required_added", True)]
        )

    def test_new_optional_parameter_is_not_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/pets", "get", "parameters/query/offset", "parameter_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_existing_request_field_became_required(self):
        candidate = _candidate()
        _request_schema(candidate)["required"].append("kind")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [(
                "/pets", "post", "requestBody/application/json/properties/kind",
                "request_property_became_required", True,
            )],
        )

    def test_new_required_request_field(self):
        candidate = _candidate()
        schema = _request_schema(candidate)
        schema["properties"]["age"] = {"type": "integer"}
        schema["required"].append("age")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "post", "requestBody/application/json/properties/age", "request_property_required_added", True)],
        )


class TestAdditiveChanges(unittest.TestCase):
    def test_optional_request_field_is_not_breaking(self):
        candidate = _candidate()
        _request_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "post", "requestBody/application/json/properties/nickname", "request_property_added", False)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_new_response_property_path_and_status_are_not_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["Pet"]["properties"]["born"] = {"type": "string"}
        candidate["paths"]["/pets"]["post"]["responses"]["409"] = {"description": "conflict"}
        candidate["paths"]["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("/owners", "", "", "path_added", False),
                ("/pets", "get", "responses/200/application/json/items/properties/born", "response_property_added", False),
                ("/pets", "post", "responses/409", "response_added", False),
            ],
        )
        self.assertFalse(report.has_breaking_changes)


class TestEnumsAndTypes(unittest.TestCase):
    def test_narrowed_request_enum_is_breaking(self):
        candidate = _candidate()
        _request_schema(candidate)["properties"]["kind"]["enum"] = ["cat", "dog"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "post", "requestBody/application/json/properties/kind", "enum_narrowed", True)],
        )
        self.assertIn('"bird"', report.changes[0].message)

    def test_widened_request_enum_is_not_breaking(self):
        candidate = _candidate()
        _request_schema(candidate)["properties"]["kind"]["enum"].append("fish")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "post", "requestBody/application/json/properties/kind", "enum_widened", False)],
        )

    def test_type_change_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"][0]["schema"]["type"] = "string"
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report), [("/pets", "get", "parameters/query/limit/schema", "type_changed", True)]
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_object_changes(self):
        candidate = _candidate()
        owner = _request_schema(candidate)["properties"]["owner"]
        owner["properties"]["phone"] = {"type": "string"}
        owner["properties"]["email"]["enum"] = ["a@example.com"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("/pets", "post", "requestBody/application/json/properties/owner/properties/email", "enum_narrowed", True),
                (
                    "/pets", "post", "requestBody/application/json/properties/owner/properties/phone",
                    "request_property_added", False,
                ),
            ],
        )

    def test_nested_array_items_type_change(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["Pet"]["properties"]["tags"]["items"]["type"] = "integer"
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "get", "responses/200/application/json/items/properties/tags/items", "type_changed", True)],
        )

    def test_cyclic_refs_terminate(self):
        base = _candidate()
        base["components"]["schemas"]["Pet"]["properties"]["parent"] = {"$ref": "#/components/schemas/Pet"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Pet"]["properties"]["nick"] = {"type": "string"}
        report = diff_openapi(base, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "get", "responses/200/application/json/items/properties/nick", "response_property_added", False)],
        )


class TestDeterminism(unittest.TestCase):
    def test_sorted_and_independent_of_key_order(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{id}"]
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        _request_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        del candidate["paths"]["/pets"]["post"]["responses"]["400"]
        reordered = {"paths": dict(reversed(list(candidate["paths"].items()))), "components": candidate["components"]}

        report = diff_openapi(BASE, candidate)
        self.assertEqual(report, diff_openapi(BASE, reordered))
        self.assertEqual(
            _records(report),
            [
                ("/pets", "get", "parameters/query/limit", "parameter_became_required", True),
                ("/pets", "post", "requestBody/application/json/properties/nickname", "request_property_added", False),
                ("/pets", "post", "responses/400", "response_removed", True),
                ("/pets/{id}", "", "", "path_removed", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(len(report.breaking_changes), 3)
        self.assertIsInstance(report.changes[0], ApiChange)
        self.assertTrue(report.to_dict()["has_breaking_changes"])

    def test_integer_status_codes_match_strings(self):
        candidate = _candidate()
        responses = candidate["paths"]["/pets/{id}"]["delete"]["responses"]
        responses[204] = responses.pop("204")
        self.assertEqual(diff_openapi(BASE, candidate).changes, ())


if __name__ == "__main__":
    unittest.main()
