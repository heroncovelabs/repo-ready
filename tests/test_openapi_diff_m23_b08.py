from repo_ready.openapi_diff_m23_b08 import compare_specs

def test_removed_endpoint_is_breaking():
    result = compare_specs(
        {"paths": {"/users": {"get": {}}}},
        {"paths": {}},
    )

    assert result["has_breaking_changes"]
    assert result["changes"][0]["kind"] == "removed_endpoint"

def test_newly_required_parameter_is_breaking():
    base = {
        "paths": {
            "/users": {
                "get": {
                    "parameters": [
                        {"name": "limit", "required": False},
                    ]
                }
            }
        }
    }
    candidate = {
        "paths": {
            "/users": {
                "get": {
                    "parameters": [
                        {"name": "limit", "required": True},
                    ]
                }
            }
        }
    }

    result = compare_specs(base, candidate)

    assert result["has_breaking_changes"]

def test_additive_optional_field_is_non_breaking():
    base = {
        "paths": {
            "/users": {
                "get": {
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {"type": "object"}
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    candidate = {
        "paths": {
            "/users": {
                "get": {
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "object",
                                        "properties": {
                                            "name": {"type": "string"}
                                        },
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    result = compare_specs(base, candidate)

    assert not result["has_breaking_changes"]

def test_nested_schema_changes_are_detected():
    base = {
        "paths": {
            "/users": {
                "post": {
                    "requestBody": {
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "profile": {
                                            "type": "object",
                                            "properties": {
                                                "role": {
                                                    "enum": ["a", "b"]
                                                }
                                            },
                                        }
                                    },
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    candidate = {
        "paths": {
            "/users": {
                "post": {
                    "requestBody": {
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "profile": {
                                            "type": "object",
                                            "properties": {
                                                "role": {"enum": ["a"]}
                                            },
                                        }
                                    },
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    result = compare_specs(base, candidate)

    assert result["has_breaking_changes"]
    assert any(
        change["kind"] == "narrowed_enum"
        for change in result["changes"]
    )
