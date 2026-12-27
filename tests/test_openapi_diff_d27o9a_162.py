import copy
import unittest

from repo_ready.openapi_diff_d27o9a_162 import Change, DiffResult, diff_openapi


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


BASE = _spec(
    {
        "/pets": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {
                    "200": {
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "array",
                                    "items": {"$ref": "#/components/schemas/Pet"},
                                }
                            }
                        }
                    }
                },
            },
            "post": {
                "requestBody": {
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
                            }
                        }
                    }
                },
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/pets/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
    },
    components={
        "schemas": {
            "Pet": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": {"type": "integer"},
                    "name": {"type": "string"},
                    "tag": {
                        "type": "object",
                        "properties": {"label": {"type": "string"}, "color": {"type": "string"}},
                    },
                },
            }
        }
    },
)


def _kinds(result):
    return [(change.location, change.kind, change.breaking) for change in result.changes]


class TestDiffOpenApi(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)

    def _post_body(self):
        return self.candidate["paths"]["/pets"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]

    def test_identical_documents_have_no_changes(self):
        result = diff_openapi(BASE, self.candidate)
        self.assertIsInstance(result, DiffResult)
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        del self.candidate["paths"]["/pets/{id}"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            result.changes,
            (Change("/pets/{id}", "", "", "path_removed", True, "path /pets/{id} was removed"),),
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_operation_is_breaking_and_added_one_is_not(self):
        del self.candidate["paths"]["/pets"]["post"]
        self.candidate["paths"]["/pets/{id}"]["get"] = {"responses": {"200": {}}}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.path, c.method, c.kind, c.breaking) for c in result.changes],
            [
                ("/pets", "post", "operation_removed", True),
                ("/pets/{id}", "get", "operation_added", False),
            ],
        )

    def test_removed_response_status_is_breaking(self):
        del self.candidate["paths"]["/pets"]["post"]["responses"]["400"]
        self.candidate["paths"]["/pets"]["post"]["responses"]["409"] = {"description": "dup"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("responses.400", "response_status_removed", True),
                ("responses.409", "response_status_added", False),
            ],
        )

    def test_new_required_parameter_is_breaking(self):
        self.candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True}
        )
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result), [("parameters.header.X-Tenant", "required_parameter_added", True)]
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self):
        self.candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result), [("parameters.query.limit", "parameter_became_required", True)]
        )

    def test_new_optional_parameter_is_not_breaking(self):
        self.candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "offset", "in": "query"}
        )
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result), [("parameters.query.offset", "optional_parameter_added", False)]
        )
        self.assertFalse(result.has_breaking_changes)

    def test_additive_optional_request_field_is_not_breaking(self):
        self._post_body()["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("requestBody.application/json.nickname", "request_property_added", False)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_request_field_is_breaking(self):
        body = self._post_body()
        body["properties"]["age"] = {"type": "integer"}
        body["required"].append("age")
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("requestBody.application/json.age", "request_required_property_added", True)],
        )

    def test_nested_request_field_becoming_required_is_breaking(self):
        self._post_body()["properties"]["owner"]["required"] = ["email"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "requestBody.application/json.owner.email",
                    "request_property_became_required",
                    True,
                )
            ],
        )

    def test_narrowed_enum_is_breaking_and_widened_enum_is_not(self):
        self._post_body()["properties"]["status"]["enum"] = ["available", "pending"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("requestBody.application/json.status", "enum_narrowed", True),
                ("requestBody.application/json.status", "enum_widened", False),
            ],
        )

    def test_type_change_is_breaking(self):
        self._post_body()["properties"]["name"] = {"type": "integer"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result), [("requestBody.application/json.name", "type_changed", True)]
        )

    def test_removed_nested_response_property_through_ref_is_breaking(self):
        pet = self.candidate["components"]["schemas"]["Pet"]
        del pet["properties"]["tag"]["properties"]["color"]
        pet["properties"]["birthday"] = {"type": "string"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "responses.200.application/json[].birthday",
                    "response_property_added",
                    False,
                ),
                (
                    "responses.200.application/json[].tag.color",
                    "response_property_removed",
                    True,
                ),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_recursive_schema_terminates(self):
        base = copy.deepcopy(BASE)
        for spec in (base, self.candidate):
            spec["components"]["schemas"]["Pet"]["properties"]["parent"] = {
                "$ref": "#/components/schemas/Pet"
            }
        self.assertEqual(diff_openapi(base, self.candidate).changes, ())

    def test_changes_are_sorted_and_deterministic(self):
        self.candidate["paths"]["/zoo"] = {"get": {}}
        del self.candidate["paths"]["/pets/{id}"]
        self._post_body()["properties"]["nickname"] = {"type": "string"}
        self.candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "sort", "in": "query", "required": True}
        )
        first = diff_openapi(BASE, self.candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in first.changes],
            [
                ("/pets", "get", "required_parameter_added"),
                ("/pets", "post", "request_property_added"),
                ("/pets/{id}", "", "path_removed"),
                ("/zoo", "", "path_added"),
            ],
        )
        self.assertEqual(len(first.breaking_changes), 2)
        self.assertTrue(first.to_dict()["has_breaking_changes"])

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            diff_openapi("not a dict", BASE)


if __name__ == "__main__":
    unittest.main()
