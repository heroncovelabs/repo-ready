import copy
import unittest

from repo_ready.openapi_diff_m23_d08 import ChangeRecord, OpenApiDiffReport, diff_openapi


def _base():
    return {
        "openapi": "3.0.3",
        "paths": {
            "/pets": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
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
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/NewPet"}}}
                    },
                    "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
                },
            },
            "/pets/{id}": {
                "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
                "delete": {"responses": {"204": {"description": "deleted"}}},
            },
        },
        "components": {
            "schemas": {
                "Pet": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "name": {"type": "string"},
                        "owner": {"type": "object", "properties": {"email": {"type": "string"}}},
                    },
                },
                "NewPet": {
                    "type": "object",
                    "required": ["name"],
                    "properties": {
                        "name": {"type": "string"},
                        "status": {"type": "string", "enum": ["available", "pending", "sold"]},
                        "tag": {"type": "object", "properties": {"label": {"type": "string"}}},
                    },
                },
            }
        },
    }


def _kinds(report):
    return [(change.kind, change.location) for change in report.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self):
        report = diff_openapi(_base(), _base())
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            diff_openapi([], _base())


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self):
        candidate = _base()
        del candidate["paths"]["/pets/{id}"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(report), [("path_removed", "")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_operation(self):
        candidate = _base()
        del candidate["paths"]["/pets"]["post"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual([(c.kind, c.method) for c in report.changes], [("operation_removed", "post")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_response_status(self):
        candidate = _base()
        del candidate["paths"]["/pets"]["post"]["responses"]["400"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(report), [("response_status_removed", "responses.400")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_response_property(self):
        candidate = _base()
        del candidate["components"]["schemas"]["Pet"]["properties"]["name"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report), [("response_property_removed", "responses.200.application/json[].name")]
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_parameter(self):
        candidate = _base()
        del candidate["paths"]["/pets"]["get"]["parameters"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(report), [("parameter_removed", "parameters.query.limit")])
        self.assertTrue(report.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self):
        candidate = _base()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "owner", "in": "query", "required": True, "schema": {"type": "string"}}
        )
        report = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(report), [("required_parameter_added", "parameters.query.owner")])
        self.assertTrue(report.has_breaking_changes)

    def test_parameter_became_required(self):
        candidate = _base()
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(report), [("parameter_became_required", "parameters.query.limit")])
        self.assertTrue(report.has_breaking_changes)

    def test_parameter_became_optional_is_non_breaking(self):
        base = _base()
        base["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(base, _base())
        self.assertEqual(_kinds(report), [("parameter_became_optional", "parameters.query.limit")])
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_request_field(self):
        candidate = _base()
        candidate["components"]["schemas"]["NewPet"]["required"].append("status")
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report), [("request_property_became_required", "request.application/json.status")]
        )
        self.assertTrue(report.has_breaking_changes)

    def test_added_required_request_field(self):
        candidate = _base()
        schema = candidate["components"]["schemas"]["NewPet"]
        schema["properties"]["age"] = {"type": "integer"}
        schema["required"].append("age")
        report = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(report), [("required_request_property_added", "request.application/json.age")])
        self.assertTrue(report.has_breaking_changes)


class TestAdditiveChanges(unittest.TestCase):
    def test_optional_request_field(self):
        candidate = _base()
        candidate["components"]["schemas"]["NewPet"]["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(report), [("request_property_added", "request.application/json.nickname")])
        self.assertFalse(report.changes[0].breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_optional_parameter_response_field_path_and_status(self):
        candidate = _base()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "sort", "in": "query", "schema": {"type": "string"}}
        )
        candidate["components"]["schemas"]["Pet"]["properties"]["age"] = {"type": "integer"}
        candidate["paths"]["/pets"]["post"]["responses"]["409"] = {"description": "conflict"}
        candidate["paths"]["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("path_added", ""),
                ("optional_parameter_added", "parameters.query.sort"),
                ("response_property_added", "responses.200.application/json[].age"),
                ("response_status_added", "responses.409"),
            ],
        )
        self.assertFalse(report.has_breaking_changes)


class TestEnumsAndTypes(unittest.TestCase):
    def test_narrowed_enum_is_breaking(self):
        candidate = _base()
        candidate["components"]["schemas"]["NewPet"]["properties"]["status"]["enum"] = ["available", "sold"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(report), [("enum_narrowed", "request.application/json.status")])
        self.assertIn('"pending"', report.changes[0].message)
        self.assertTrue(report.has_breaking_changes)

    def test_widened_enum_is_non_breaking(self):
        candidate = _base()
        candidate["components"]["schemas"]["NewPet"]["properties"]["status"]["enum"].append("lost")
        report = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(report), [("enum_widened", "request.application/json.status")])
        self.assertFalse(report.has_breaking_changes)

    def test_type_change_is_breaking(self):
        candidate = _base()
        candidate["paths"]["/pets"]["get"]["parameters"][0]["schema"]["type"] = "string"
        report = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(report), [("type_changed", "parameters.query.limit")])
        self.assertTrue(report.has_breaking_changes)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_response_property_removed(self):
        candidate = _base()
        del candidate["components"]["schemas"]["Pet"]["properties"]["owner"]["properties"]["email"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report), [("response_property_removed", "responses.200.application/json[].owner.email")]
        )
        self.assertTrue(report.has_breaking_changes)

    def test_nested_request_fields(self):
        candidate = _base()
        tag = candidate["components"]["schemas"]["NewPet"]["properties"]["tag"]
        tag["properties"]["color"] = {"type": "string"}
        tag["properties"]["code"] = {"type": "string"}
        tag["required"] = ["code"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("required_request_property_added", "request.application/json.tag.code"),
                ("request_property_added", "request.application/json.tag.color"),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_recursive_ref_terminates(self):
        base = _base()
        base["components"]["schemas"]["Pet"]["properties"]["parent"] = {"$ref": "#/components/schemas/Pet"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Pet"]["properties"]["age"] = {"type": "integer"}
        report = diff_openapi(base, candidate)
        # The cyclic ``parent`` reference is not followed a second time.
        self.assertEqual(_kinds(report), [("response_property_added", "responses.200.application/json[].age")])


class TestReportShape(unittest.TestCase):
    def test_sorted_and_deterministic(self):
        candidate = _base()
        del candidate["paths"]["/pets/{id}"]
        del candidate["paths"]["/pets"]["get"]["parameters"]
        candidate["paths"]["/pets"]["post"]["responses"]["409"] = {"description": "conflict"}
        candidate["paths"]["/a"] = {"get": {"responses": {}}}
        first = diff_openapi(_base(), candidate)
        second = diff_openapi(copy.deepcopy(_base()), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in first.changes],
            [
                ("/a", "", "path_added"),
                ("/pets", "get", "parameter_removed"),
                ("/pets", "post", "response_status_added"),
                ("/pets/{id}", "", "path_removed"),
            ],
        )

    def test_to_dict(self):
        candidate = _base()
        del candidate["paths"]["/pets/{id}"]
        report = diff_openapi(_base(), candidate)
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertIsInstance(report.changes[0], ChangeRecord)
        self.assertEqual(report.breaking_changes, report.changes)
        self.assertEqual(
            report.to_dict(),
            {
                "changes": [
                    {
                        "kind": "path_removed",
                        "path": "/pets/{id}",
                        "method": "",
                        "location": "",
                        "breaking": True,
                        "message": "path /pets/{id} was removed",
                    }
                ],
                "has_breaking_changes": True,
            },
        )


if __name__ == "__main__":
    unittest.main()
