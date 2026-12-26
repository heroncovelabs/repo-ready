import copy
import unittest

from repo_ready.openapi_diff_d26o7b_114 import ApiChange, OpenApiDiff, compare_openapi


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {
                    "200": _json(
                        {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "required": ["id"],
                                "properties": {
                                    "id": {"type": "string"},
                                    "name": {"type": "string"},
                                },
                            },
                        }
                    )
                },
            },
            "post": {
                "requestBody": _json({"$ref": "#/components/schemas/NewUser"}),
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    },
    components={
        "schemas": {
            "NewUser": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": {"type": "string"},
                    "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                    "address": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                },
            }
        }
    },
)


def _kinds(diff):
    return [(c.path, c.method, c.target, c.kind, c.breaking) for c in diff.changes]


class TestIdentical(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        diff = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(diff, OpenApiDiff(changes=(), has_breaking_changes=False))


class TestPathsAndMethods(unittest.TestCase):
    def test_removed_path_and_method_are_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        del candidate["paths"]["/users"]["post"]
        diff = compare_openapi(BASE, candidate)
        self.assertTrue(diff.has_breaking_changes)
        self.assertEqual(
            _kinds(diff),
            [
                ("/health", "", "", "path_removed", True),
                ("/users", "post", "", "method_removed", True),
            ],
        )

    def test_added_path_and_method_are_not_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/teams"] = {"get": {}}
        candidate["paths"]["/health"]["head"] = {}
        diff = compare_openapi(BASE, candidate)
        self.assertFalse(diff.has_breaking_changes)
        self.assertEqual(
            _kinds(diff),
            [
                ("/health", "head", "", "method_added", False),
                ("/teams", "", "", "path_added", False),
            ],
        )


class TestParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        diff = compare_openapi(BASE, candidate)
        self.assertTrue(diff.has_breaking_changes)
        self.assertEqual(
            _kinds(diff), [("/users", "get", "parameter:header:tenant", "parameter_added", True)]
        )

    def test_optional_parameter_becoming_required_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [("/users", "get", "parameter:query:limit", "parameter_became_required", True)],
        )

    def test_new_optional_and_removed_parameters_are_not_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"] = [{"name": "cursor", "in": "query"}]
        diff = compare_openapi(BASE, candidate)
        self.assertFalse(diff.has_breaking_changes)
        self.assertEqual(
            _kinds(diff),
            [
                ("/users", "get", "parameter:query:cursor", "parameter_added", False),
                ("/users", "get", "parameter:query:limit", "parameter_removed", False),
            ],
        )

    def test_path_level_parameter_is_always_required(self):
        base = _spec({"/users/{id}": {"get": {}}})
        candidate = _spec(
            {"/users/{id}": {"parameters": [{"name": "id", "in": "path"}], "get": {}}}
        )
        diff = compare_openapi(base, candidate)
        self.assertEqual(
            _kinds(diff), [("/users/{id}", "get", "parameter:path:id", "parameter_added", True)]
        )


class TestRequestSchema(unittest.TestCase):
    def test_additive_optional_field_is_not_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["components"]["schemas"]["NewUser"]["properties"]["email"] = {"type": "string"}
        diff = compare_openapi(BASE, candidate)
        self.assertFalse(diff.has_breaking_changes)
        self.assertEqual(
            _kinds(diff),
            [("/users", "post", "request:application/json.email", "property_added", False)],
        )

    def test_newly_required_request_fields_are_breaking(self):
        candidate = copy.deepcopy(BASE)
        schema = candidate["components"]["schemas"]["NewUser"]
        schema["properties"]["email"] = {"type": "string"}
        schema["required"] = ["name", "email", "role"]
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/users", "post", "request:application/json.email", "property_added", True),
                (
                    "/users",
                    "post",
                    "request:application/json.role",
                    "property_became_required",
                    True,
                ),
            ],
        )

    def test_narrowed_request_enum_is_breaking_and_widened_is_not(self):
        narrowed = copy.deepcopy(BASE)
        narrowed["components"]["schemas"]["NewUser"]["properties"]["role"]["enum"] = ["admin"]
        diff = compare_openapi(BASE, narrowed)
        self.assertTrue(diff.has_breaking_changes)
        self.assertEqual(
            _kinds(diff),
            [("/users", "post", "request:application/json.role", "enum_narrowed", True)],
        )
        self.assertIn("'member', 'guest'", diff.changes[0].detail)

        widened = copy.deepcopy(BASE)
        widened["components"]["schemas"]["NewUser"]["properties"]["role"]["enum"].append("bot")
        self.assertEqual(
            _kinds(compare_openapi(BASE, widened)),
            [("/users", "post", "request:application/json.role", "enum_widened", False)],
        )

    def test_nested_schema_diffs(self):
        candidate = copy.deepcopy(BASE)
        address = candidate["components"]["schemas"]["NewUser"]["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["properties"]["city"] = {"type": "integer"}
        address["required"] = ["zip"]
        diff = compare_openapi(BASE, candidate)
        self.assertTrue(diff.has_breaking_changes)
        self.assertEqual(
            _kinds(diff),
            [
                (
                    "/users",
                    "post",
                    "request:application/json.address.city",
                    "type_changed",
                    True,
                ),
                (
                    "/users",
                    "post",
                    "request:application/json.address.zip",
                    "property_added",
                    True,
                ),
            ],
        )

    def test_request_body_becoming_required_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        self.assertEqual(
            _kinds(compare_openapi(BASE, candidate)),
            [("/users", "post", "request", "request_body_became_required", True)],
        )

    def test_recursive_schema_terminates(self):
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = _spec(
            {"/tree": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}},
            components={"schemas": {"Node": node}},
        )
        self.assertEqual(compare_openapi(base, copy.deepcopy(base)).changes, ())


class TestResponses(unittest.TestCase):
    def test_removed_status_code_is_breaking_and_added_is_not(self):
        candidate = copy.deepcopy(BASE)
        responses = candidate["paths"]["/users"]["post"]["responses"]
        del responses["400"]
        responses["409"] = {"description": "conflict"}
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/users", "post", "response:400", "response_removed", True),
                ("/users", "post", "response:409", "response_added", False),
            ],
        )

    def test_removed_nested_response_property_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        items = candidate["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]["items"]
        del items["properties"]["name"]
        items["properties"]["email"] = {"type": "string"}
        diff = compare_openapi(BASE, candidate)
        self.assertTrue(diff.has_breaking_changes)
        self.assertEqual(
            _kinds(diff),
            [
                (
                    "/users",
                    "get",
                    "response:200:application/json[].email",
                    "property_added",
                    False,
                ),
                (
                    "/users",
                    "get",
                    "response:200:application/json[].name",
                    "property_removed",
                    True,
                ),
            ],
        )
        self.assertEqual(diff.breaking_changes, (diff.changes[1],))


class TestDeterminism(unittest.TestCase):
    def test_changes_are_sorted_regardless_of_key_order(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        candidate["paths"]["/users"]["delete"] = {}
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        reordered = {"paths": dict(reversed(list(candidate["paths"].items())))}
        reordered.update({k: v for k, v in candidate.items() if k != "paths"})

        diff = compare_openapi(BASE, candidate)
        self.assertEqual(diff, compare_openapi(BASE, reordered))
        self.assertEqual(
            _kinds(diff),
            [
                ("/health", "", "", "path_removed", True),
                ("/users", "get", "parameter:query:limit", "parameter_became_required", True),
                ("/users", "delete", "", "method_added", False),
            ],
        )
        self.assertIsInstance(diff.changes[0], ApiChange)


if __name__ == "__main__":
    unittest.main()
