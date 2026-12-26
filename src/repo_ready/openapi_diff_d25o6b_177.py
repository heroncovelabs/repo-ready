"""Compare two OpenAPI 3.x spec subsets and classify breaking changes.

Pure standard library.  :func:`compare_specs` takes a ``base`` and a
``candidate`` document (mappings, as returned by :func:`json.loads`) and
returns a :class:`DiffResult` with deterministically sorted
:class:`ChangeRecord` entries and a ``has_breaking_changes`` gate verdict.

Compared surfaces:

* paths and HTTP methods under each path item;
* parameters (path-level overridden by operation-level, keyed by ``in`` and
  ``name``): a newly required parameter, or an optional one made required,
  is breaking; a removed parameter is breaking only when it was required;
* request body schema ``properties`` (``requestBody.content[*].schema``):
  a newly required field, or a removed field, is breaking; an additive
  optional field is not;
* enums on request or response schema properties: a narrowed enum (values
  removed) is breaking when the property is in a request body, and a widened
  enum is not;
* response status codes per operation: a removed status code is breaking;
* response schema ``properties``: a removed property is breaking.

Schemas are walked recursively through ``properties`` and ``items`` so nested
object diffs are reported with dotted field paths.  Local ``$ref`` pointers
(``#/...``) are resolved against the document that contains them.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = [
    "BREAKING",
    "NON_BREAKING",
    "ChangeRecord",
    "DiffResult",
    "compare_specs",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}
_MAX_REF_DEPTH = 64


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and candidate specs.

    ``severity`` is :data:`BREAKING` or :data:`NON_BREAKING`.  ``method`` is
    ``None`` for path-level changes.  ``location`` is the parameter ``in``
    value for parameter changes, and ``subject`` names the schema field,
    enum or status code concerned (``None`` when not applicable).
    """

    severity: str
    kind: str
    path: str
    method: str | None
    subject: str | None
    message: str

    def to_dict(self) -> dict[str, object]:
        return {
            "severity": self.severity,
            "kind": self.kind,
            "path": self.path,
            "method": self.method,
            "subject": self.subject,
            "message": self.message,
        }


@dataclass(frozen=True)
class DiffResult:
    """Sorted change records plus the gate verdict."""

    changes: tuple[ChangeRecord, ...] = field(default_factory=tuple)

    @property
    def breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(c for c in self.changes if c.severity == BREAKING)

    @property
    def non_breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(c for c in self.changes if c.severity == NON_BREAKING)

    @property
    def has_breaking_changes(self) -> bool:
        return any(c.severity == BREAKING for c in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [c.to_dict() for c in self.changes],
        }


# ---------------------------------------------------------------------------
# Input validation and $ref resolution
# ---------------------------------------------------------------------------


def _load(document: object, label: str) -> Mapping:
    if isinstance(document, (str, bytes, bytearray)):
        try:
            document = json.loads(document)
        except ValueError as error:
            raise ValueError(f"{label} is not valid JSON: {error}") from None
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a JSON object, got {type(document).__name__}")
    return document


def _resolve(root: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name.

    The depth limit guards against reference cycles, which would otherwise
    loop forever.
    """
    depth = 0
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        depth += 1
        if depth > _MAX_REF_DEPTH:
            raise ValueError(f"{label}: $ref chain too deep or circular at {ref!r}")
        target: object = root
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            target = target[token]
        node = target
    return node


def _paths(root: Mapping, label: str) -> Mapping:
    paths = root.get("paths")
    if paths is None:
        return {}
    if not isinstance(paths, Mapping):
        raise ValueError(f"{label}: 'paths' must be an object")
    for path, item in paths.items():
        if not isinstance(item, Mapping):
            raise ValueError(f"{label}: path item {path!r} must be an object")
    return paths


# ---------------------------------------------------------------------------
# Parameter extraction
# ---------------------------------------------------------------------------


def _parameters(root: Mapping, declared: object, label: str) -> dict[tuple[str, str], bool]:
    """Map each parameter's ``(location, name)`` to whether it is required."""
    if declared is None:
        return {}
    if not isinstance(declared, list):
        raise ValueError(f"{label}: 'parameters' must be an array")
    result: dict[tuple[str, str], bool] = {}
    for entry in declared:
        parameter = _resolve(root, entry, label)
        if not isinstance(parameter, Mapping):
            raise ValueError(f"{label}: parameter must be an object, got {parameter!r}")
        name, location = parameter.get("name"), parameter.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
        # Path parameters are always required (OpenAPI rule).
        result[(location, name)] = location == "path" or parameter.get("required") is True
    return result


def _effective_parameters(
    root: Mapping, item: Mapping, operation: Mapping, label: str
) -> dict[tuple[str, str], bool]:
    shared = _parameters(root, item.get("parameters"), label)
    own = _parameters(root, operation.get("parameters"), label)
    return {**shared, **own}


# ---------------------------------------------------------------------------
# Schema extraction
# ---------------------------------------------------------------------------


def _request_schema(root: Mapping, operation: Mapping, label: str) -> object:
    body = _resolve(root, operation.get("requestBody"), label)
    if body is None:
        return None
    if not isinstance(body, Mapping):
        raise ValueError(f"{label}: requestBody must be an object")
    content = body.get("content")
    if not isinstance(content, Mapping):
        return None
    media = content.get("application/json")
    if media is None:
        return None
    media = _resolve(root, media, label)
    if not isinstance(media, Mapping):
        raise ValueError(f"{label}: media type must be an object")
    return _resolve(root, media.get("schema"), label)


def _response_schemas(root: Mapping, operation: Mapping, label: str) -> dict[str, object]:
    """Map each status code to its ``application/json`` schema (or ``None``)."""
    responses = _resolve(root, operation.get("responses"), label)
    if responses is None:
        return {}
    if not isinstance(responses, Mapping):
        raise ValueError(f"{label}: 'responses' must be an object")
    result: dict[str, object] = {}
    for code, response in responses.items():
        response = _resolve(root, response, f"{label} {code}")
        if not isinstance(response, Mapping):
            raise ValueError(f"{label}: response {code!r} must be an object")
        schema = None
        content = response.get("content")
        if isinstance(content, Mapping) and isinstance(content.get("application/json"), Mapping):
            media = content["application/json"]
            schema = _resolve(root, media.get("schema"), label)
        result[str(code)] = schema
    return result


def _schema_fields(
    root: Mapping, schema: object, prefix: str, label: str, depth: int = 0
) -> dict[str, dict]:
    """Flatten object ``properties`` (recursively) to dotted field paths.

    Each value holds ``required`` (bool) and ``enum`` (frozenset or None).
    Array ``items`` are walked under the same prefix plus ``[]``.
    """
    if depth > _MAX_REF_DEPTH:
        raise ValueError(f"{label}: schema nesting too deep")
    schema = _resolve(root, schema, label)
    if not isinstance(schema, Mapping):
        return {}
    fields: dict[str, dict] = {}
    required_names = schema.get("required") or []
    if not isinstance(required_names, list):
        raise ValueError(f"{label}: schema 'required' must be an array")
    properties = schema.get("properties") or {}
    if not isinstance(properties, Mapping):
        raise ValueError(f"{label}: schema 'properties' must be an object")
    for name, sub in properties.items():
        sub = _resolve(root, sub, label)
        if not isinstance(sub, Mapping):
            raise ValueError(f"{label}: property {name!r} must be an object")
        dotted = f"{prefix}.{name}" if prefix else name
        enum = sub.get("enum")
        fields[dotted] = {
            "required": name in required_names,
            "enum": frozenset(enum) if isinstance(enum, list) else None,
        }
        fields.update(_schema_fields(root, sub, dotted, label, depth + 1))
    # Array items: the element's fields sit under the same prefix; nested
    # arrays are marked with "[]" so their paths stay distinct.
    items = _resolve(root, schema.get("items"), label)
    if isinstance(items, Mapping):
        item_prefix = f"{prefix}[]" if prefix else ""
        fields.update(_schema_fields(root, items, item_prefix, label, depth + 1))
    return fields


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def _record(
    severity: str, kind: str, path: str, method: str | None, subject: str | None, message: str
) -> ChangeRecord:
    return ChangeRecord(severity, kind, path, method, subject, message)


def _compare_parameters(
    path: str, method: str, old: dict, new: dict, out: list[ChangeRecord]
) -> None:
    route = f"{method.upper()} {path}"
    for key, required in sorted(new.items()):
        location, name = key
        subject = f"{location}:{name}"
        if key not in old:
            if required:
                out.append(_record(BREAKING, "required_parameter_added", path, method, subject,
                                   f"{route} adds required {location} parameter {name!r}"))
            else:
                out.append(_record(NON_BREAKING, "optional_parameter_added", path, method, subject,
                                   f"{route} adds optional {location} parameter {name!r}"))
        elif required and not old[key]:
            out.append(_record(BREAKING, "parameter_became_required", path, method, subject,
                               f"{route} makes {location} parameter {name!r} required"))
        elif not required and old[key]:
            out.append(_record(NON_BREAKING, "parameter_became_optional", path, method, subject,
                               f"{route} makes {location} parameter {name!r} optional"))
    for key in sorted(set(old) - set(new)):
        location, name = key
        out.append(_record(NON_BREAKING, "parameter_removed", path, method, f"{location}:{name}",
                           f"{route} removes {location} parameter {name!r}"))


def _compare_fields(
    path: str,
    method: str,
    old: dict,
    new: dict,
    side: str,
    out: list[ChangeRecord],
) -> None:
    """Compare flattened schema fields of one side (``request`` or ``response``).

    Breaking: a newly required request field, a removed response property,
    and a narrowed enum (values removed, or an enum added where none was).
    Non-breaking: an added optional field, a removed request field, an added
    response property, and a widened enum.
    """
    route = f"{method.upper()} {path}"
    for name in sorted(new):
        now = new[name]
        before = old.get(name)
        if before is None:
            if side == "request" and now["required"]:
                out.append(_record(BREAKING, "request_field_required", path, method, name,
                                   f"{route} adds required request field {name!r}"))
            else:
                out.append(_record(NON_BREAKING, f"{side}_field_added", path, method, name,
                                   f"{route} adds {side} field {name!r}"))
        else:
            if side == "request" and now["required"] and not before["required"]:
                out.append(_record(BREAKING, "request_field_required", path, method, name,
                                   f"{route} makes request field {name!r} required"))
            _compare_enum(path, method, name, before, now, out)
    for name in sorted(set(old) - set(new)):
        if side == "response":
            out.append(_record(BREAKING, "response_field_removed", path, method, name,
                               f"{route} removes response field {name!r}"))
        else:
            out.append(_record(NON_BREAKING, "request_field_removed", path, method, name,
                               f"{route} removes request field {name!r}"))


def _compare_enum(
    path: str, method: str, name: str, before: dict | None, now: dict, out: list[ChangeRecord]
) -> None:
    route = f"{method.upper()} {path}"
    old_enum = before["enum"] if before is not None else None
    new_enum = now["enum"]
    if new_enum is None or old_enum == new_enum:
        return
    if old_enum is None:
        # An enum where none was accepted before rejects previously valid values.
        out.append(_record(BREAKING, "enum_narrowed", path, method, name,
                           f"{route} constrains field {name!r} to an enum"))
    elif old_enum - new_enum:
        # Any value that used to be accepted and is now gone is a narrowing.
        out.append(_record(BREAKING, "enum_narrowed", path, method, name,
                           f"{route} narrows enum of field {name!r}"))
    else:
        out.append(_record(NON_BREAKING, "enum_widened", path, method, name,
                           f"{route} widens enum of field {name!r}"))


def _compare_responses(
    root_old: Mapping, root_new: Mapping, path: str, method: str,
    old_op: Mapping, new_op: Mapping, out: list[ChangeRecord],
) -> None:
    route = f"{method.upper()} {path}"
    old_codes = _response_schemas(root_old, old_op, f"before {route}")
    new_codes = _response_schemas(root_new, new_op, f"after {route}")
    for code in sorted(set(old_codes) - set(new_codes)):
        out.append(_record(BREAKING, "status_code_removed", path, method, code,
                           f"{route} removes status code {code}"))
    for code in sorted(set(new_codes) - set(old_codes)):
        out.append(_record(NON_BREAKING, "status_code_added", path, method, code,
                           f"{route} adds status code {code}"))
    for code in sorted(set(old_codes) & set(new_codes)):
        old_fields = _schema_fields(root_old, old_codes[code], "", f"before {route}")
        new_fields = _schema_fields(root_new, new_codes[code], "", f"after {route}")
        _compare_response_fields(path, method, code, old_fields, new_fields, out)


def _compare_response_fields(
    path: str, method: str, code: str, old: dict, new: dict, out: list[ChangeRecord]
) -> None:
    route = f"{method.upper()} {path}"
    for name in sorted(new):
        if name not in old:
            out.append(_record(NON_BREAKING, "response_field_added", path, method, name,
                               f"{route} {code} adds response field {name!r}"))
        else:
            _compare_enum(path, method, name, old[name], new[name], out)
    for name in sorted(set(old) - set(new)):
        out.append(_record(BREAKING, "response_field_removed", path, method, name,
                           f"{route} {code} removes response field {name!r}"))


def _sort_key(change: ChangeRecord) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.kind,
        change.subject or "",
        change.severity,
        change.message,
    )


def compare_specs(base: object, candidate: object) -> DiffResult:
    """Compare ``base`` with ``candidate`` and classify every difference.

    Args:
        base: The previous document, as a mapping or JSON text.
        candidate: The new document, as a mapping or JSON text.

    Returns:
        A :class:`DiffResult` whose ``changes`` are sorted by path, method,
        kind, subject, severity and message.  ``has_breaking_changes`` is true
        when any change is breaking.  Identical specs yield no changes.

    Raises:
        TypeError: When a document is not a JSON object.
        ValueError: When a document is not valid JSON, or a section it needs
            is malformed, or a ``$ref`` is not local, unresolvable or cyclic.
    """
    old_root = _load(base, "base")
    new_root = _load(candidate, "candidate")
    old_paths = _paths(old_root, "base")
    new_paths = _paths(new_root, "candidate")
    out: list[ChangeRecord] = []

    for path in sorted(set(old_paths) - set(new_paths)):
        out.append(_record(BREAKING, "path_removed", path, None, None, f"path {path} was removed"))
    for path in sorted(set(new_paths) - set(old_paths)):
        out.append(_record(NON_BREAKING, "path_added", path, None, None, f"path {path} was added"))

    for path in sorted(set(old_paths) & set(new_paths)):
        old_item, new_item = old_paths[path], new_paths[path]
        old_methods = {m for m in HTTP_METHODS if m in old_item}
        new_methods = {m for m in HTTP_METHODS if m in new_item}
        for method in sorted(old_methods - new_methods, key=_METHOD_ORDER.get):
            out.append(_record(BREAKING, "operation_removed", path, method, None,
                               f"operation {method.upper()} {path} was removed"))
        for method in sorted(new_methods - old_methods, key=_METHOD_ORDER.get):
            out.append(_record(NON_BREAKING, "operation_added", path, method, None,
                               f"operation {method.upper()} {path} was added"))
        for method in sorted(old_methods & new_methods, key=_METHOD_ORDER.get):
            label_old, label_new = f"base {path} {method}", f"candidate {path} {method}"
            old_op = _mapping(old_item[method], label_old)
            new_op = _mapping(new_item[method], label_new)
            _compare_parameters(
                path, method,
                _effective_parameters(old_root, old_item, old_op, label_old),
                _effective_parameters(new_root, new_item, new_op, label_new),
                out,
            )
            _compare_fields(
                path, method,
                _schema_fields(old_root, _request_schema(old_root, old_op, label_old), "", label_old),
                _schema_fields(new_root, _request_schema(new_root, new_op, label_new), "", label_new),
                "request", out,
            )
            _compare_responses(old_root, new_root, path, method, old_op, new_op, out)

    ordered = tuple(sorted(out, key=_sort_key))
    return DiffResult(changes=ordered)


def _mapping(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value
