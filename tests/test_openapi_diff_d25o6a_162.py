import copy
import unittest

from repo_ready.openapi_diff_d25o6a_162 import ChangeRecord, DiffResult, diff_openapi


def _doc(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json_body(schema, required=False):
    return {"required": required, "content": {"application/json": {"schema": schema}}}


def _response(schema):
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


def _kinds(result: DiffResult):
    return [(c.kind, c.breaking) for c in result.changes]


def _one(result: DiffResult) -> ChangeRecord:
    assert len(result.changes) == 1, result.changes
    return result.changes[0]


BASE = _doc(
    {
        "/pets": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {"200": _response({"type": "array"})},
            },
            "post": {
                "requestBody": _json_body({"type": "object", "properties": {"name": {"type": "string"}}}),
                "responses": {"201": _response({"type": "object"})},
            },
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    }
)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        result = diff_openapi(BASE, candidate)
        change = _one(result)
        self.assertEqual((change.kind, change.path, change.breaking), ("path_removed", "/health", True))
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/pets"]["post"]
        change = _one(diff_openapi(BASE, candidate))
        self.assertEqual((change.kind, change.method, change.breaking), ("method_removed", "post", True))

    def test_removed_status_code_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/pets"]["get"]["responses"]["200"]
        change = _one(diff_openapi(BASE, candidate))
        self.assertEqual((change.kind, change.breaking), ("status_removed", True))
        self.assertEqual(change.location, "responses/200")

    def test_removed_response_property_is_breaking(self):
        base = _doc({"/u": {"get": {"responses": {"200": _response(
            {"type": "object", "properties": {"id": {"type": "integer"}, "name": {"type": "string"}}})}}}})
        cand = copy.deepcopy(base)
        del cand["paths"]["/u"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["name"]
        change = _one(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("field_removed", True))
        self.assertEqual(change.location, "responses/200/application/json/name")

    def test_removed_response_media_type_is_breaking(self):
        base = _doc({"/u": {"get": {"responses": {"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "object"}},
            "application/xml": {"schema": {"type": "object"}}}}}}}})
        cand = copy.deepcopy(base)
        del cand["paths"]["/u"]["get"]["responses"]["200"]["content"]["application/xml"]
        change = _one(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("media_type_removed", True))


class TestNewlyRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/pets"]["get"]["parameters"].append({"name": "tenant", "in": "header", "required": True})
        change = _one(diff_openapi(BASE, cand))
        self.assertEqual((change.kind, change.breaking), ("parameter_added", True))
        self.assertEqual(change.location, "parameters/header/tenant")

    def test_optional_parameter_became_required_is_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        change = _one(diff_openapi(BASE, cand))
        self.assertEqual((change.kind, change.breaking), ("parameter_required", True))

    def test_new_optional_parameter_is_non_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/pets"]["get"]["parameters"].append({"name": "q", "in": "query"})
        change = _one(diff_openapi(BASE, cand))
        self.assertEqual((change.kind, change.breaking), ("parameter_added", False))

    def test_parameter_became_optional_is_non_breaking(self):
        base = copy.deepcopy(BASE)
        base["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        change = _one(diff_openapi(base, BASE))
        self.assertEqual((change.kind, change.breaking), ("parameter_optional", False))

    def test_path_level_parameter_is_required_and_inherited(self):
        base = _doc({"/u/{id}": {"parameters": [{"name": "id", "in": "path"}],
                                 "get": {"responses": {"200": {"description": "ok"}}}}})
        cand = copy.deepcopy(base)
        cand["paths"]["/u/{id}"]["parameters"][0]["required"] = False
        # Path parameters are always required, so declaring required: false changes nothing.
        self.assertEqual(diff_openapi(base, cand).changes, ())

    def test_parameter_ref_is_resolved(self):
        base = _doc({"/u": {"get": {"parameters": [{"$ref": "#/components/parameters/Limit"}]}}},
                    components={"parameters": {"Limit": {"name": "limit", "in": "query"}}})
        cand = copy.deepcopy(base)
        cand["components"]["parameters"]["Limit"]["required"] = True
        change = _one(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("parameter_required", True))


class TestNewRequestParameterType(unittest.TestCase):
    def test_parameter_type_change_is_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/pets"]["get"]["parameters"][0]["schema"]["type"] = "string"
        change = _one(diff_openapi(BASE, cand))
        self.assertEqual((change.kind, change.breaking), ("type_changed", True))

    def test_enum_added_to_parameter_without_enum_is_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/pets"]["get"]["parameters"][0]["schema"]["enum"] = [1, 2]
        change = _one(diff_openapi(BASE, cand))
        self.assertEqual((change.kind, change.breaking), ("enum_added", True))
        self.assertEqual(change.location, "parameters/query/limit")

    def test_parameter_enum_gained_value_is_non_breaking(self):
        base = copy.deepcopy(BASE)
        base["paths"]["/pets"]["get"]["parameters"][0]["schema"]["enum"] = [1, 2]
        cand = copy.deepcopy(base)
        cand["paths"]["/pets"]["get"]["parameters"][0]["schema"]["enum"] = [1, 2, 3]
        change = _one(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("enum_widened", False))

    def test_request_enum_gained_value_is_non_breaking(self):
        base = _doc({"/p": {"post": {"requestBody": _json_body({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red"]}}})}}})
        cand = copy.deepcopy(base)
        cand["paths"]["/p"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"][
            "color"]["enum"] = ["red", "blue"]
        change = _one(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("enum_widened", False))

    def test_enum_added_to_request_field_without_enum_is_breaking(self):
        base = _doc({"/p": {"post": {"requestBody": _json_body({"type": "object", "properties": {
            "color": {"type": "string"}}})}}})
        cand = copy.deepcopy(base)
        cand["paths"]["/p"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"][
            "color"]["enum"] = ["red"]
        change = _one(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("enum_added", True))

    def test_request_enum_narrowed_is_breaking(self):
        base = _doc({"/p": {"post": {"requestBody": _json_body({"type": "string", "enum": ["a", "b"]})}}})
        cand = _doc({"/p": {"post": {"requestBody": _json_body({"type": "string", "enum": ["a"]})}}})
        change = _one(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("enum_narrowed", True))

    def test_response_enum_narrowed_is_breaking(self):
        base = _doc({"/p": {"get": {"responses": {"200": _response({"type": "string", "enum": ["a", "b"]})}}}})
        cand = _doc({"/p": {"get": {"responses": {"200": _response({"type": "string", "enum": ["a"]})}}}})
        change = _one(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("enum_narrowed", True))


class TestAdditiveChanges(unittest.TestCase):
    def test_added_path_is_non_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        result = diff_openapi(BASE, cand)
        self.assertEqual(_kinds(result), [("path_added", False)])
        self.assertFalse(result.has_breaking_changes)

    def test_added_method_is_non_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/pets"]["delete"] = {"responses": {"204": {"description": "gone"}}}
        change = _one(diff_openapi(BASE, cand))
        self.assertEqual((change.kind, change.method, change.breaking), ("method_added", "delete", False))

    def test_added_status_code_is_non_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/pets"]["get"]["responses"]["404"] = {"description": "none"}
        change = _one(diff_openapi(BASE, cand))
        self.assertEqual((change.kind, change.breaking), ("status_added", False))

    def test_added_response_property_is_non_breaking(self):
        base = _doc({"/u": {"get": {"responses": {"200": _response({"type": "object", "properties": {
            "id": {"type": "integer"}}})}}}})
        cand = copy.deepcopy(base)
        cand["paths"]["/u"]["get"]["responses"]["200"]["content"]["application/json"]["schema"][
            "properties"]["email"] = {"type": "string"}
        change = _one(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("field_added", False))

    def test_added_optional_request_field_is_non_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"][
            "properties"]["tag"] = {"type": "string"}
        result = diff_openapi(BASE, cand)
        self.assertEqual(_kinds(result), [("field_added", False)])
        self.assertFalse(result.has_breaking_changes)

    def test_request_field_became_optional_is_non_breaking(self):
        base = copy.deepcopy(BASE)
        base["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]["required"] = ["name"]
        change = _one(diff_openapi(base, BASE))
        self.assertEqual((change.kind, change.breaking), ("field_optional", False))

    def test_request_body_became_optional_is_non_breaking(self):
        base = copy.deepcopy(BASE)
        base["paths"]["/pets"]["post"]["requestBody"]["required"] = True
        change = _one(diff_openapi(base, BASE))
        self.assertEqual((change.kind, change.breaking), ("request_body_optional", False))

    def test_response_property_became_required_is_non_breaking(self):
        base = _doc({"/u": {"get": {"responses": {"200": _response({"type": "object", "properties": {
            "id": {"type": "integer"}}})}}}})
        cand = copy.deepcopy(base)
        cand["paths"]["/u"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["required"] = ["id"]
        change = _one(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("field_required", False))

    def test_added_optional_parameter_and_media_type_are_non_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/pets"]["post"]["requestBody"]["content"]["application/xml"] = {"schema": {"type": "object"}}
        change = _one(diff_openapi(BASE, cand))
        self.assertEqual((change.kind, change.breaking), ("media_type_added", False))


class TestRequestFieldRules(unittest.TestCase):
    def test_newly_required_request_field_is_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]["required"] = ["name"]
        change = _one(diff_openapi(BASE, cand))
        self.assertEqual((change.kind, change.breaking), ("field_required", True))
        self.assertEqual(change.location, "requestBody/application/json/name")

    def test_new_required_request_field_is_breaking(self):
        cand = copy.deepcopy(BASE)
        schema = cand["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["tag"] = {"type": "string"}
        schema["required"] = ["tag"]
        change = _one(diff_openapi(BASE, cand))
        self.assertEqual((change.kind, change.breaking), ("field_added", True))

    def test_request_field_removed_is_non_breaking(self):
        cand = copy.deepcopy(BASE)
        del cand["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["name"]
        change = _one(diff_openapi(BASE, cand))
        self.assertEqual((change.kind, change.breaking), ("field_removed", False))

    def test_request_field_type_change_is_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"][
            "name"]["type"] = "integer"
        change = _one(diff_openapi(BASE, cand))
        self.assertEqual((change.kind, change.breaking), ("type_changed", True))

    def test_request_body_added_as_required_is_breaking(self):
        base = _doc({"/p": {"post": {"responses": {"200": {"description": "ok"}}}}})
        cand = _doc({"/p": {"post": {"requestBody": _json_body({"type": "object"}, required=True),
                                     "responses": {"200": {"description": "ok"}}}}})
        change = _one(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("request_body_added", True))

    def test_request_body_required_is_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/pets"]["post"]["requestBody"]["required"] = True
        change = _one(diff_openapi(BASE, cand))
        self.assertEqual((change.kind, change.breaking), ("request_body_required", True))


class TestNestedSchemas(unittest.TestCase):
    def test_nested_object_field_changes_are_located_and_classified(self):
        base = _doc({"/p": {"post": {"requestBody": _json_body({"type": "object", "properties": {
            "address": {"type": "object", "properties": {
                "zip": {"type": "string"}, "city": {"type": "string"}}}}})}}})
        cand = copy.deepcopy(base)
        address = cand["paths"]["/p"]["post"]["requestBody"]["content"]["application/json"]["schema"][
            "properties"]["address"]
        del address["properties"]["city"]
        address["properties"]["zip"]["type"] = "integer"
        address["required"] = ["zip"]
        result = diff_openapi(base, cand)
        self.assertEqual(
            [(c.kind, c.location, c.breaking) for c in result.changes],
            [
                ("field_removed", "requestBody/application/json/address/city", False),
                ("field_required", "requestBody/application/json/address/zip", True),
                ("type_changed", "requestBody/application/json/address/zip", True),
            ],
        )

    def test_array_items_are_compared(self):
        base = _doc({"/p": {"get": {"responses": {"200": _response({"type": "array", "items": {
            "type": "object", "properties": {"id": {"type": "integer"}, "tag": {"type": "string"}}}})}}}})
        cand = copy.deepcopy(base)
        cand["paths"]["/p"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["items"][
            "properties"].pop("tag")
        change = _one(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("field_removed", True))
        self.assertEqual(change.location, "responses/200/application/json/[]/tag")

    def test_component_schema_ref_is_resolved_in_each_document(self):
        base = _doc({"/p": {"post": {"requestBody": _json_body({"$ref": "#/components/schemas/Pet"})}}},
                    components={"schemas": {"Pet": {"type": "object", "properties": {
                        "name": {"type": "string"}}}}})
        cand = copy.deepcopy(base)
        cand["components"]["schemas"]["Pet"]["properties"]["tag"] = {"type": "string"}
        cand["components"]["schemas"]["Pet"]["required"] = ["tag"]
        change = _one(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.location, change.breaking),
                         ("field_added", "requestBody/application/json/tag", True))

    def test_recursive_schema_terminates(self):
        schema = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = _doc({"/n": {"post": {"requestBody": _json_body({"$ref": "#/components/schemas/Node"})}}},
                    components={"schemas": {"Node": schema}})
        cand = copy.deepcopy(base)
        cand["components"]["schemas"]["Node"]["properties"]["value"] = {"type": "integer"}
        result = diff_openapi(base, cand)
        self.assertEqual(_kinds(result), [("field_added", False)])


class TestGateAndOrdering(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        result = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_only_non_breaking_changes_pass_the_gate(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        result = diff_openapi(BASE, cand)
        self.assertTrue(result.changes)
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(result.breaking_changes, ())

    def test_any_breaking_change_fails_the_gate(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        del cand["paths"]["/health"]
        result = diff_openapi(BASE, cand)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual([c.path for c in result.breaking_changes], ["/health"])

    def test_changes_are_sorted_and_independent_of_key_order(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        del cand["paths"]["/health"]
        cand["paths"]["/zz"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        cand["paths"]["/aa"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        result = diff_openapi(BASE, cand)
        self.assertEqual([c.path for c in result.changes], ["/aa", "/health", "/pets", "/zz"])

        reversed_cand = {"openapi": cand["openapi"], "info": cand["info"],
                         "paths": dict(reversed(list(cand["paths"].items())))}
        self.assertEqual(diff_openapi(BASE, reversed_cand).changes, result.changes)

    def test_change_records_serialise(self):
        cand = copy.deepcopy(BASE)
        del cand["paths"]["/health"]
        data = _one(diff_openapi(BASE, cand)).to_dict()
        self.assertEqual(data["kind"], "path_removed")
        self.assertIs(data["breaking"], True)

    def test_non_mapping_document_is_rejected(self):
        with self.assertRaises(TypeError):
            diff_openapi("{}", BASE)

    def test_external_ref_is_rejected(self):
        base = _doc({"/p": {"get": {"parameters": [{"$ref": "other.yaml#/Limit"}]}}})
        with self.assertRaises(ValueError):
            diff_openapi(base, base)


if __name__ == "__main__":
    unittest.main()
