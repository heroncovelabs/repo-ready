import copy
import unittest

from repo_ready.openapi_diff_d26o7b_162 import OpenApiChange, diff_openapi

BASE = {
    "openapi": "3.0.3",
    "paths": {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {
                    "200": {
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "required": ["id"],
                                        "properties": {
                                            "id": {"type": "integer"},
                                            "email": {"type": "string"},
                                            "address": {
                                                "type": "object",
                                                "properties": {"city": {"type": "string"}},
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
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "required": ["name"],
                                "properties": {
                                    "name": {"type": "string"},
                                    "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                                    "profile": {
                                        "type": "object",
                                        "properties": {"bio": {"type": "string"}},
                                    },
                                },
                            }
                        }
                    }
                },
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "integer"}}],
            "delete": {"responses": {"204": {"description": "deleted"}}},
        },
    },
}


def _candidate():
    return copy.deepcopy(BASE)


def _post_schema(spec):
    return spec["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]


def _get_item_schema(spec):
    return spec["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["items"]


def _kinds(report):
    return [(c.method, c.location, c.kind, c.breaking) for c in report.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        report = diff_openapi(BASE, _candidate())
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            diff_openapi(BASE, ["not", "a", "dict"])


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(report.changes, (OpenApiChange("/users/{id}", "", "", "path_removed", True, "path /users/{id} was removed"),))
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/users"]["post"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("POST", "", "operation_removed", True)])

    def test_removed_response_status_is_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("POST", "responses.400", "response_status_removed", True)])

    def test_removed_response_property_is_breaking(self):
        candidate = _candidate()
        del _get_item_schema(candidate)["properties"]["email"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report), [("GET", "responses.200.application/json[].email", "property_removed", True)]
        )

    def test_removed_parameter_is_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/users"]["get"]["parameters"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("GET", "parameters.query.limit", "parameter_removed", True)])


class TestNewlyRequired(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("GET", "parameters.header.X-Tenant", "required_parameter_added", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_parameter_becoming_required_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("GET", "parameters.query.limit", "parameter_became_required", True)])

    def test_new_required_request_field_is_breaking(self):
        candidate = _candidate()
        schema = _post_schema(candidate)
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report), [("POST", "requestBody.application/json.email", "required_property_added", True)]
        )

    def test_existing_request_field_becoming_required_is_breaking(self):
        candidate = _candidate()
        _post_schema(candidate)["required"].append("role")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report), [("POST", "requestBody.application/json.role", "property_became_required", True)]
        )

    def test_request_body_becoming_required_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("POST", "requestBody", "request_body_became_required", True)])


class TestEnums(unittest.TestCase):
    def test_narrowed_enum_is_breaking(self):
        candidate = _candidate()
        _post_schema(candidate)["properties"]["role"]["enum"] = ["admin", "member"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("POST", "requestBody.application/json.role", "enum_narrowed", True)])
        self.assertIn("'guest'", report.changes[0].message)

    def test_widened_enum_is_not_breaking(self):
        candidate = _candidate()
        _post_schema(candidate)["properties"]["role"]["enum"].append("owner")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("POST", "requestBody.application/json.role", "enum_widened", False)])
        self.assertFalse(report.has_breaking_changes)


class TestAdditiveChanges(unittest.TestCase):
    def test_additive_optional_changes_are_not_breaking(self):
        candidate = _candidate()
        _post_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        _get_item_schema(candidate)["properties"]["created_at"] = {"type": "string"}
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "offset", "in": "query", "schema": {"type": "integer"}}
        )
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        candidate["paths"]["/users/{id}"]["get"] = {"responses": {"200": {"description": "ok"}}}
        candidate["paths"]["/health"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        report = diff_openapi(BASE, candidate)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(
            [(c.path, c.method, c.location, c.kind) for c in report.changes],
            [
                ("/health", "", "", "path_added"),
                ("/users", "GET", "parameters.query.offset", "optional_parameter_added"),
                ("/users", "GET", "responses.200.application/json[].created_at", "optional_property_added"),
                ("/users", "POST", "requestBody.application/json.nickname", "optional_property_added"),
                ("/users", "POST", "responses.409", "response_status_added"),
                ("/users/{id}", "GET", "", "operation_added"),
            ],
        )

    def test_relaxed_request_requirements_are_not_breaking(self):
        candidate = _candidate()
        _post_schema(candidate)["required"] = []
        del _post_schema(candidate)["properties"]["profile"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("POST", "requestBody.application/json.name", "property_became_optional", False),
                ("POST", "requestBody.application/json.profile", "property_removed", False),
            ],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_field_added_as_required_is_breaking(self):
        candidate = _candidate()
        profile = _post_schema(candidate)["properties"]["profile"]
        profile["properties"]["avatar"] = {"type": "string"}
        profile["required"] = ["avatar"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [("POST", "requestBody.application/json.profile.avatar", "required_property_added", True)],
        )

    def test_nested_response_property_removed_inside_array_items(self):
        candidate = _candidate()
        _get_item_schema(candidate)["properties"]["address"]["properties"] = {"zip": {"type": "string"}}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("GET", "responses.200.application/json[].address.city", "property_removed", True),
                ("GET", "responses.200.application/json[].address.zip", "optional_property_added", False),
            ],
        )

    def test_nested_type_change_is_breaking(self):
        candidate = _candidate()
        _get_item_schema(candidate)["properties"]["id"]["type"] = "string"
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("GET", "responses.200.application/json[].id", "type_changed", True)])

    def test_response_property_becoming_optional_is_breaking(self):
        candidate = _candidate()
        _get_item_schema(candidate)["required"] = []
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report), [("GET", "responses.200.application/json[].id", "property_became_optional", True)]
        )


class TestDeterminism(unittest.TestCase):
    def test_changes_are_sorted_regardless_of_key_order(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]
        del _get_item_schema(candidate)["properties"]["email"]
        _post_schema(candidate)["properties"]["role"]["enum"] = ["admin"]
        reordered = {"paths": dict(reversed(list(candidate["paths"].items())))}
        first = diff_openapi(BASE, candidate)
        second = diff_openapi(BASE, reordered)
        self.assertEqual(first, second)
        keys = [(c.path, c.method, c.location, c.kind) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertTrue(first.to_dict()["has_breaking_changes"])
        self.assertEqual(len(first.breaking_changes), 3)


if __name__ == "__main__":
    unittest.main()
