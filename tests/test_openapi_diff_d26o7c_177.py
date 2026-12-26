import copy
import unittest

from repo_ready.openapi_diff_d26o7c_177 import ChangeRecord, OpenApiDiffReport, diff_openapi

BASE = {
    "openapi": "3.0.3",
    "paths": {
        "/pets": {
            "get": {
                "parameters": [
                    {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                    {"name": "status", "in": "query", "schema": {"type": "string", "enum": ["available", "sold"]}},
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
                    "kind": {"type": "string", "enum": ["cat", "dog", "bird"]},
                    "owner": {"type": "object", "properties": {"email": {"type": "string"}}},
                },
            },
        }
    },
}


def _candidate():
    return copy.deepcopy(BASE)


def _records(report):
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in report.changes]


class TestIdentical(unittest.TestCase):
    def test_same_document_has_no_changes(self) -> None:
        report = diff_openapi(BASE, _candidate())
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi(BASE, ["not", "a", "dict"])


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_reports_every_method(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("/pets/{petId}", "GET", "", "endpoint_removed", True),
                ("/pets/{petId}", "DELETE", "", "endpoint_removed", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]["delete"]
        self.assertEqual(_records(diff_openapi(BASE, candidate)), [("/pets/{petId}", "DELETE", "", "endpoint_removed", True)])

    def test_added_endpoint_is_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets/{petId}"]["patch"] = {"responses": {"200": {"description": "ok"}}}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/pets/{petId}", "PATCH", "", "endpoint_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_response_status_code(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets"]["post"]["responses"]["400"]
        candidate["paths"]["/pets"]["post"]["responses"]["409"] = {"description": "conflict"}
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("/pets", "POST", "responses/400", "response_removed", True),
                ("/pets", "POST", "responses/409", "response_added", False),
            ],
        )

    def test_integer_status_keys_match_string_keys(self) -> None:
        candidate = _candidate()
        responses = candidate["paths"]["/pets"]["post"]["responses"]
        candidate["paths"]["/pets"]["post"]["responses"] = {int(code): body for code, body in responses.items()}
        self.assertEqual(diff_openapi(BASE, candidate).changes, ())

    def test_removed_response_property(self) -> None:
        candidate = _candidate()
        del candidate["components"]["schemas"]["Pet"]["properties"]["name"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/pets", "GET", "responses/200/application/json/items/properties/name", "property_removed", True)],
        )

    def test_removed_request_property_is_not_breaking(self) -> None:
        candidate = _candidate()
        del candidate["components"]["schemas"]["NewPet"]["properties"]["kind"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "POST", "requestBody/application/json/properties/kind", "property_removed", False)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_removed_media_type(self) -> None:
        candidate = _candidate()
        content = candidate["paths"]["/pets"]["post"]["requestBody"]["content"]
        content["application/xml"] = content.pop("application/json")
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("/pets", "POST", "requestBody/application/json", "media_type_removed", True),
                ("/pets", "POST", "requestBody/application/xml", "media_type_added", False),
            ],
        )


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/pets", "GET", "parameters/header/X-Tenant", "parameter_added", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/pets", "GET", "parameters/query/offset", "parameter_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_existing_parameter_becoming_required(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/pets", "GET", "parameters/query/limit", "parameter_became_required", True)],
        )

    def test_path_level_parameter_applies_to_each_operation(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets/{petId}"]["parameters"][0]["schema"]["type"] = "integer"
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("/pets/{petId}", "GET", "parameters/path/petId", "type_changed", True),
                ("/pets/{petId}", "DELETE", "parameters/path/petId", "type_changed", True),
            ],
        )

    def test_narrowed_parameter_enum_is_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"][1]["schema"]["enum"] = ["available"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/pets", "GET", "parameters/query/status", "enum_narrowed", True)],
        )


class TestRequestSchema(unittest.TestCase):
    def test_additive_optional_field_is_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "POST", "requestBody/application/json/properties/nickname", "property_added", False)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_new_required_field_is_breaking(self) -> None:
        candidate = _candidate()
        schema = candidate["components"]["schemas"]["NewPet"]
        schema["properties"]["age"] = {"type": "integer"}
        schema["required"].append("age")
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/pets", "POST", "requestBody/application/json/properties/age", "property_added", True)],
        )

    def test_existing_field_becoming_required_is_breaking(self) -> None:
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["required"].append("kind")
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/pets", "POST", "requestBody/application/json/properties/kind", "property_became_required", True)],
        )

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        narrowed = _candidate()
        narrowed["components"]["schemas"]["NewPet"]["properties"]["kind"]["enum"] = ["cat", "dog"]
        widened = _candidate()
        widened["components"]["schemas"]["NewPet"]["properties"]["kind"]["enum"].append("fish")
        location = "requestBody/application/json/properties/kind"
        self.assertEqual(_records(diff_openapi(BASE, narrowed)), [("/pets", "POST", location, "enum_narrowed", True)])
        self.assertEqual(_records(diff_openapi(BASE, widened)), [("/pets", "POST", location, "enum_widened", False)])

    def test_new_required_request_body_is_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets/{petId}"]["get"]["requestBody"] = {"required": True, "content": {}}
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/pets/{petId}", "GET", "requestBody", "request_body_added", True)],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_response_property_removed(self) -> None:
        candidate = _candidate()
        del candidate["components"]["schemas"]["Pet"]["properties"]["owner"]["properties"]["phone"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                (
                    "/pets", "GET",
                    "responses/200/application/json/items/properties/owner/properties/phone",
                    "property_removed", True,
                )
            ],
        )

    def test_nested_request_fields(self) -> None:
        candidate = _candidate()
        owner = candidate["components"]["schemas"]["NewPet"]["properties"]["owner"]
        owner["properties"]["name"] = {"type": "string"}
        owner["properties"]["phone"] = {"type": "string"}
        owner["required"] = ["phone"]
        prefix = "requestBody/application/json/properties/owner/properties/"
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("/pets", "POST", prefix + "name", "property_added", False),
                ("/pets", "POST", prefix + "phone", "property_added", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_response_enum_widening_is_breaking(self) -> None:
        base = _candidate()
        base["components"]["schemas"]["Pet"]["properties"]["name"]["enum"] = ["a"]
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Pet"]["properties"]["name"]["enum"] = ["a", "b"]
        self.assertEqual(
            _records(diff_openapi(base, candidate)),
            [("/pets", "GET", "responses/200/application/json/items/properties/name", "enum_widened", True)],
        )

    def test_recursive_ref_terminates(self) -> None:
        base = _candidate()
        base["components"]["schemas"]["Pet"]["properties"]["parent"] = {"$ref": "#/components/schemas/Pet"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Pet"]["properties"]["tag"] = {"type": "string"}
        report = diff_openapi(base, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "GET", "responses/200/application/json/items/properties/tag", "property_added", False)],
        )


class TestDeterminism(unittest.TestCase):
    def test_records_are_sorted_and_stable(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]["delete"]
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        del candidate["components"]["schemas"]["Pet"]["properties"]["name"]
        candidate["components"]["schemas"]["NewPet"]["properties"]["nickname"] = {"type": "string"}
        reordered = copy.deepcopy(candidate)
        reordered["paths"] = dict(reversed(list(reordered["paths"].items())))
        reordered["paths"]["/pets"]["get"]["parameters"].reverse()

        first = diff_openapi(BASE, candidate)
        second = diff_openapi(BASE, reordered)
        self.assertEqual(first, second)
        self.assertEqual(
            [(c.path, c.method) for c in first.changes],
            [("/pets", "GET"), ("/pets", "GET"), ("/pets", "POST"), ("/pets/{petId}", "DELETE")],
        )
        self.assertTrue(all(isinstance(c, ChangeRecord) for c in first.changes))
        self.assertEqual([c.breaking for c in first.changes], [True, True, False, True])
        self.assertEqual(len(first.breaking_changes), 3)
        self.assertTrue(first.to_dict()["has_breaking_changes"])


if __name__ == "__main__":
    unittest.main()
