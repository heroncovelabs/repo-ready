import copy
import json
import unittest

from repo_ready.openapi_diff_d25o6b_102 import ApiChange, OpenApiDiff, compare_openapi


def _doc(paths, components=None):
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}
    if components is not None:
        doc["components"] = components
    return doc


def _body(schema, required=True):
    return {"required": required, "content": {"application/json": {"schema": schema}}}


def _post(schema, required=True, extra_responses=None):
    responses = {"201": {"description": "ok", "content": {"application/json": {"schema": {"type": "object"}}}}}
    responses.update(extra_responses or {})
    return {"requestBody": _body(schema, required), "responses": responses}


def _one(result, kind):
    matches = [c for c in result.changes if c.kind == kind]
    assert len(matches) == 1, [c.kind for c in result.changes]
    return matches[0]


BASE = _doc(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "required": False, "schema": {"type": "integer"}}],
                "responses": {"200": {"description": "ok"}},
            },
            "post": _post({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}),
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    }
)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        cand = copy.deepcopy(BASE)
        del cand["paths"]["/health"]
        result = compare_openapi(BASE, cand)
        change = _one(result, "removed")
        self.assertEqual((change.location, change.path, change.breaking), ("path", "/health", True))
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        cand = copy.deepcopy(BASE)
        del cand["paths"]["/users"]["get"]
        change = _one(compare_openapi(BASE, cand), "removed")
        self.assertEqual((change.location, change.method, change.breaking), ("operation", "get", True))

    def test_removed_status_code_is_breaking(self):
        base = _doc({"/a": {"get": {"responses": {"200": {"description": "ok"}, "404": {"description": "nf"}}}}})
        cand = _doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        change = _one(compare_openapi(base, cand), "removed")
        self.assertEqual((change.location, change.subject, change.breaking), ("response", "404", True))

    def test_removed_response_property_is_breaking(self):
        def resp(props):
            return _doc({"/a": {"get": {"responses": {"200": {"description": "ok", "content": {
                "application/json": {"schema": {"type": "object", "properties": props}}}}}}}})
        base = resp({"id": {"type": "string"}, "name": {"type": "string"}})
        cand = resp({"id": {"type": "string"}})
        change = _one(compare_openapi(base, cand), "removed")
        self.assertEqual((change.location, change.subject, change.breaking), ("response_field", "200 (application/json).name", True))

    def test_removed_request_field_is_not_breaking(self):
        cand = copy.deepcopy(BASE)
        del cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["name"]
        cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["required"] = []
        result = compare_openapi(BASE, cand)
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(_one(result, "removed").breaking, False)


class TestNewlyRequired(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["get"]["parameters"].append({"name": "page", "in": "query", "required": True, "schema": {"type": "integer"}})
        result = compare_openapi(BASE, cand)
        change = _one(result, "required_added")
        self.assertEqual((change.location, change.subject, change.breaking), ("parameter", "query:page", True))

    def test_optional_parameter_became_required_is_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        change = _one(compare_openapi(BASE, cand), "became_required")
        self.assertEqual((change.subject, change.breaking), ("query:limit", True))

    def test_newly_required_request_field_is_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["email"] = {"type": "string"}
        cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["required"].append("email")
        result = compare_openapi(BASE, cand)
        self.assertEqual(_one(result, "required_added").subject, "body (application/json).email")
        self.assertTrue(_one(result, "required_added").breaking)

    def test_optional_request_field_became_required_is_breaking(self):
        base = _doc({"/a": {"post": _post({"type": "object", "properties": {"x": {"type": "string"}}})}})
        cand = _doc({"/a": {"post": _post({"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]})}})
        change = _one(compare_openapi(base, cand), "became_required")
        self.assertTrue(change.breaking)

    def test_newly_required_request_body_is_breaking(self):
        base = _doc({"/a": {"post": {"responses": {"200": {"description": "ok"}}}}})
        cand = _doc({"/a": {"post": _post({"type": "object"})}})
        change = _one(compare_openapi(base, cand), "required_added")
        self.assertEqual((change.location, change.breaking), ("request_body", True))


class TestAdditiveNonBreaking(unittest.TestCase):
    def test_added_optional_request_field_is_non_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["nick"] = {"type": "string"}
        result = compare_openapi(BASE, cand)
        change = _one(result, "added")
        self.assertEqual((change.location, change.subject, change.breaking), ("request_field", "body (application/json).nick", False))
        self.assertFalse(result.has_breaking_changes)

    def test_added_path_is_non_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/new"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        change = _one(compare_openapi(BASE, cand), "added")
        self.assertEqual((change.location, change.path, change.breaking), ("path", "/new", False))

    def test_added_method_is_non_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/health"]["put"] = {"responses": {"200": {"description": "ok"}}}
        change = _one(compare_openapi(BASE, cand), "added")
        self.assertEqual((change.location, change.method, change.breaking), ("operation", "put", False))

    def test_added_status_code_is_non_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/health"]["get"]["responses"]["503"] = {"description": "down"}
        change = _one(compare_openapi(BASE, cand), "added")
        self.assertEqual((change.location, change.subject, change.breaking), ("response", "503", False))

    def test_added_response_property_is_non_breaking(self):
        def resp(props):
            return _doc({"/a": {"get": {"responses": {"200": {"description": "ok", "content": {
                "application/json": {"schema": {"type": "object", "properties": props}}}}}}}})
        change = _one(compare_openapi(resp({"id": {"type": "string"}}), resp({"id": {"type": "string"}, "extra": {"type": "string"}})), "added")
        self.assertEqual((change.location, change.breaking), ("response_field", False))

    def test_added_optional_parameter_is_non_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query", "schema": {"type": "string"}})
        result = compare_openapi(BASE, cand)
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(_one(result, "added").subject, "query:q")

    def test_parameter_became_optional_is_non_breaking(self):
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        change = _one(compare_openapi(base, BASE), "became_optional")
        self.assertEqual((change.subject, change.breaking), ("query:limit", False))

    def test_request_field_became_optional_is_non_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["required"] = []
        change = _one(compare_openapi(BASE, cand), "became_optional")
        self.assertEqual((change.location, change.breaking), ("request_field", False))

    def test_request_enum_gained_value_is_non_breaking(self):
        base = _doc({"/a": {"get": {"parameters": [{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc"]}}], "responses": {"200": {"description": "ok"}}}}})
        cand = copy.deepcopy(base)
        cand["paths"]["/a"]["get"]["parameters"][0]["schema"]["enum"].append("desc")
        change = _one(compare_openapi(base, cand), "enum_widened")
        self.assertFalse(change.breaking)

    def test_response_enum_gained_value_is_non_breaking(self):
        base = _doc({"/a": {"get": {"responses": {"200": {"description": "ok", "content": {"application/json": {"schema": {"type": "string", "enum": ["a"]}}}}}}}})
        cand = copy.deepcopy(base)
        cand["paths"]["/a"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["enum"].append("b")
        self.assertFalse(_one(compare_openapi(base, cand), "enum_widened").breaking)

    def test_response_property_became_required_is_non_breaking(self):
        def resp(required):
            schema = {"type": "object", "properties": {"id": {"type": "string"}}}
            if required:
                schema["required"] = ["id"]
            return _doc({"/a": {"get": {"responses": {"200": {"description": "ok", "content": {"application/json": {"schema": schema}}}}}}})
        self.assertFalse(_one(compare_openapi(resp(False), resp(True)), "became_required").breaking)


class TestTypesAndEnums(unittest.TestCase):
    def test_changed_parameter_type_is_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["get"]["parameters"][0]["schema"]["type"] = "string"
        change = _one(compare_openapi(BASE, cand), "type_changed")
        self.assertEqual((change.location, change.breaking), ("parameter", True))

    def test_changed_request_field_type_is_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["name"]["type"] = "integer"
        change = _one(compare_openapi(BASE, cand), "type_changed")
        self.assertEqual((change.location, change.breaking), ("request_field", True))

    def test_changed_response_type_is_breaking(self):
        def resp(t):
            return _doc({"/a": {"get": {"responses": {"200": {"description": "ok", "content": {"application/json": {"schema": {"type": t}}}}}}}})
        self.assertTrue(_one(compare_openapi(resp("string"), resp("integer")), "type_changed").breaking)

    def test_enum_added_on_parameter_without_enum_is_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["get"]["parameters"][0]["schema"]["enum"] = [1, 2]
        change = _one(compare_openapi(BASE, cand), "enum_added")
        self.assertEqual((change.location, change.breaking), ("parameter", True))

    def test_enum_added_on_request_field_without_enum_is_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["name"]["enum"] = ["a"]
        change = _one(compare_openapi(BASE, cand), "enum_added")
        self.assertEqual((change.location, change.breaking), ("request_field", True))

    def test_narrowed_request_enum_is_breaking(self):
        base = _doc({"/a": {"get": {"parameters": [{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}}], "responses": {"200": {"description": "ok"}}}}})
        cand = copy.deepcopy(base)
        cand["paths"]["/a"]["get"]["parameters"][0]["schema"]["enum"] = ["asc"]
        change = _one(compare_openapi(base, cand), "enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertIn("desc", change.detail)

    def test_narrowed_response_enum_is_breaking(self):
        base = _doc({"/a": {"get": {"responses": {"200": {"description": "ok", "content": {"application/json": {"schema": {"type": "string", "enum": ["a", "b"]}}}}}}}})
        cand = copy.deepcopy(base)
        cand["paths"]["/a"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["enum"] = ["a"]
        self.assertTrue(_one(compare_openapi(base, cand), "enum_narrowed").breaking)

    def test_type_constraint_added_is_breaking_and_removed_is_not(self):
        base = _doc({"/a": {"post": _post({"type": "object", "properties": {"x": {}}})}})
        cand = _doc({"/a": {"post": _post({"type": "object", "properties": {"x": {"type": "string"}}})}})
        self.assertTrue(_one(compare_openapi(base, cand), "type_narrowed").breaking)
        self.assertFalse(_one(compare_openapi(cand, base), "type_widened").breaking)

    def test_enum_constraint_removed_is_non_breaking(self):
        base = _doc({"/a": {"post": _post({"type": "object", "properties": {"x": {"type": "string", "enum": ["a"]}}})}})
        cand = _doc({"/a": {"post": _post({"type": "object", "properties": {"x": {"type": "string"}}})}})
        self.assertFalse(_one(compare_openapi(base, cand), "enum_removed").breaking)


class TestNestedAndRefs(unittest.TestCase):
    def _nested(self, zip_type="string", extra_required=()):
        address = {"type": "object", "properties": {"zip": {"type": zip_type}, "city": {"type": "string"}}, "required": list(extra_required)}
        return _doc({"/people": {"post": _post({"type": "object", "properties": {"address": address}})}})

    def test_nested_field_type_change_reports_dotted_path(self):
        change = _one(compare_openapi(self._nested(), self._nested("integer")), "type_changed")
        self.assertEqual(change.subject, "body (application/json).address.zip")
        self.assertTrue(change.breaking)

    def test_nested_newly_required_field_is_breaking(self):
        change = _one(compare_openapi(self._nested(), self._nested(extra_required=["zip"])), "became_required")
        self.assertEqual(change.subject, "body (application/json).address.zip")
        self.assertTrue(change.breaking)

    def test_nested_added_optional_field_is_non_breaking(self):
        base = self._nested()
        cand = self._nested()
        cand["paths"]["/people"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["address"]["properties"]["state"] = {"type": "string"}
        result = compare_openapi(base, cand)
        self.assertEqual(_one(result, "added").subject, "body (application/json).address.state")
        self.assertFalse(result.has_breaking_changes)

    def test_array_items_are_compared(self):
        def arr(t):
            return _doc({"/a": {"post": _post({"type": "array", "items": {"type": t}})}})
        change = _one(compare_openapi(arr("string"), arr("integer")), "type_changed")
        self.assertEqual(change.subject, "body (application/json)[]")

    def test_refs_are_resolved_in_each_document(self):
        def make(t):
            return _doc(
                {"/a": {"post": {"requestBody": {"$ref": "#/components/requestBodies/B"}, "responses": {"200": {"description": "ok"}}}}},
                components={
                    "requestBodies": {"B": _body({"$ref": "#/components/schemas/S"})},
                    "schemas": {"S": {"type": t}},
                },
            )
        self.assertTrue(_one(compare_openapi(make("string"), make("integer")), "type_changed").breaking)
        self.assertEqual(compare_openapi(make("string"), make("string")).changes, ())

    def test_recursive_schema_terminates(self):
        def make(t):
            return _doc(
                {"/n": {"post": _post({"$ref": "#/components/schemas/Node"})}},
                components={"schemas": {"Node": {"type": "object", "properties": {
                    "value": {"type": t}, "next": {"$ref": "#/components/schemas/Node"}}}}},
            )
        change = _one(compare_openapi(make("string"), make("integer")), "type_changed")
        self.assertEqual(change.subject, "body (application/json).value")


class TestOutputContract(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        result = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertIsInstance(result, OpenApiDiff)
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_changes_are_sorted_and_independent_of_key_order(self):
        cand = copy.deepcopy(BASE)
        del cand["paths"]["/health"]
        cand["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        cand["paths"]["/aaa"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        result = compare_openapi(BASE, cand)
        keys = [c.sort_key() for c in result.changes]
        self.assertEqual(keys, sorted(keys))
        reordered = json.loads(json.dumps(cand, sort_keys=True))
        self.assertEqual(compare_openapi(json.dumps(BASE), json.dumps(reordered)), result)

    def test_breaking_verdict_follows_changes(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/aaa"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        result = compare_openapi(BASE, cand)
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(result.breaking_changes, ())
        del cand["paths"]["/health"]
        self.assertTrue(compare_openapi(BASE, cand).has_breaking_changes)

    def test_to_dict_is_plain_data(self):
        cand = copy.deepcopy(BASE)
        del cand["paths"]["/health"]
        data = compare_openapi(BASE, cand).to_dict()
        self.assertEqual(data["has_breaking_changes"], True)
        self.assertEqual(data["changes"][0]["path"], "/health")
        self.assertIsInstance(compare_openapi(BASE, BASE).changes, tuple)
        self.assertIsInstance(ApiChange("removed", "path", "/x", None, None, True, "").to_dict(), dict)

    def test_accepts_json_text(self):
        cand = copy.deepcopy(BASE)
        del cand["paths"]["/health"]
        self.assertTrue(compare_openapi(json.dumps(BASE), json.dumps(cand)).has_breaking_changes)

    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            compare_openapi([], BASE)
        with self.assertRaises(ValueError):
            compare_openapi("{not json", BASE)


if __name__ == "__main__":
    unittest.main()
