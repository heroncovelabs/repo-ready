"""Compare two OpenAPI 3.x spec subsets and classify breaking changes.

Pure standard library.  :func:`compare_openapi` takes a ``base`` and a
``candidate`` document (mappings, as returned by :func:`json.loads`) and
returns a :class:`DiffReport` with:

* ``changes``: deterministic, sorted :class:`ChangeRecord` tuples.
* ``has_breaking_changes``: ``True`` when any change is breaking.

Breaking changes:

``path_removed``
    A path present in base but absent from candidate.
``method_removed``
    An HTTP method declared on a kept path in base but not in candidate.
``required_param_added``
    A parameter that is required in candidate and was absent or optional in
    base.  Path parameters are always required.
``required_field_added``
    A request body schema property that is required in candidate and was
    absent or optional in base.
``enum_narrowed``
    An enum on a request or response schema property lost values.
``response_property_removed``
    A response schema property present in base but absent in candidate.
``response_status_removed``
    A response status code declared in base but absent in candidate.

Non-breaking changes (reported with ``breaking=False``):

``path_added``, ``method_added``, ``param_added`` (optional),
``response_property_added`` and ``request_field_added`` (optional),
``response_status_added``, ``enum_widened``.

Nested object schemas (``properties`` within ``properties``) and array
``items`` are compared recursively.  Local ``$ref`` pointers (``#/...``)
are resolved against the document that contains them.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import FrozenSet, Optional, Tuple

__all__ = ["ChangeRecord", "DiffReport", "compare_openapi"]

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}
_MAX_REF_DEPTH = 32


@dataclass(frozen=True)
class ChangeRecord:
    """One change between two spec documents.

    ``location`` is the path/location for the change (for example a field
    name, a parameter location or a response status).  Unused fields are
    ``None``.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    subject: str | None
    message: str

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "breaking": self.breaking,
            "path": self.path,
            "method": self.method,
            "subject": self.subject,
            "message": self.message,
        }


@dataclass(frozen=True)
class DiffReport:
    """Result of :func:`compare_openapi`."""

    changes: tuple[ChangeRecord, ...]
    has_breaking_changes: bool

    def breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------


def _load(document: object, label: str) -> Mapping:
    if isinstance(document, (str, bytes, bytearray)):
        try:
            document = json.loads(document)
        except ValueError as error:
            raise ValueError(f"{label} is not valid JSON: {error}") from None
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return document


def _mapping(value: object, label: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _resolve(root: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers in ``root`` starting from ``node``."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen or len(seen) >= _MAX_REF_DEPTH:
            raise ValueError(f"{label}: circular or too deep $ref {ref!r}")
        seen.add(ref)
        target: object = root
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            target = target[token]
        node = target
    return node


# ---------------------------------------------------------------------------
# Extraction helpers
# ---------------------------------------------------------------------------


def _paths(document: Mapping, label: str) -> Mapping:
    paths = document.get("paths")
    if paths is None:
        return {}
    paths = _mapping(paths, f"{label}: 'paths'")
    for path, item in paths.items():
        _mapping(item, f"{label}: path item {path!r}")
    return paths


def _parameters(root: Mapping, declared: object, label: str) -> dict[tuple[str, str], bool]:
    """Map ``(location, name)`` to whether the parameter is required."""
    if declared is None:
        return {}
    if not isinstance(declared, list):
        raise ValueError(f"{label}: 'parameters' must be an array")
    result: dict[tuple[str, str], bool] = {}
    for entry in declared:
        parameter = _resolve(root, entry, label)
        parameter = _mapping(parameter, f"{label}: parameter")
        name, location = parameter.get("name"), parameter.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
        required = location == "path" or parameter.get("required") is True
        result[(location, name)] = required
    return result


def _operations(root: Mapping, item: Mapping, label: str) -> dict[str, dict[tuple[str, str], bool]]:
    """Map each declared method of ``item`` to its effective parameters."""
    shared = _parameters(root, item.get("parameters"), label)
    operations: dict[str, dict[tuple[str, str], bool]] = {}
    for method in HTTP_METHODS:
        if method not in item:
            continue
        operation = _mapping(item[method], f"{label} {method}")
        own = _parameters(root, operation.get("parameters"), f"{label} {method}")
        operations[method] = {**shared, **own}
    return operations


# ---------------------------------------------------------------------------
# Schema helpers (placeholder, completed below)
# ---------------------------------------------------------------------------

# Each flattened field maps its dotted key (array items use ``[]``) to
# ``(required, enum)``, where ``enum`` is a frozenset of values or ``None``.
_Field = Tuple[bool, Optional[FrozenSet[str]]]


def _schema_node(root: Mapping, node: object, label: str) -> Mapping:
    resolved = _resolve(root, node, label)
    if not isinstance(resolved, Mapping):
        raise ValueError(f"{label}: schema must be an object")
    return resolved


def _flatten(
    root: Mapping,
    node: object,
    label: str,
    prefix: str = "",
    depth: int = 0,
) -> dict[str, _Field]:
    """Flatten an object schema's properties (recursively) into fields."""
    fields: dict[str, _Field] = {}
    if depth > _MAX_REF_DEPTH:
        return fields
    schema = _schema_node(root, node, label)

    required = schema.get("required") or []
    if not isinstance(required, list) or not all(isinstance(r, str) for r in required):
        raise ValueError(f"{label}: 'required' must be a list of strings")
    required_set = set(required)

    properties = schema.get("properties") or {}
    _mapping(properties, f"{label}: 'properties'")
    for name, sub in properties.items():
        key = f"{prefix}{name}"
        sub_schema = _schema_node(root, sub, f"{label} {key}")
        enum = sub_schema.get("enum")
        enum_value = None
        if enum is not None:
            if not isinstance(enum, list):
                raise ValueError(f"{label} {key}: 'enum' must be an array")
            enum_value = frozenset(json.dumps(v, sort_keys=True) for v in enum)
        fields[key] = (name in required_set, enum_value)
        fields.update(_flatten(root, sub_schema, label, f"{key}.", depth + 1))
        items = sub_schema.get("items")
        if items is not None:
            fields.update(_flatten(root, items, label, f"{key}[].", depth + 1))
    return fields


def _media_schema(root: Mapping, content: object, label: str) -> object:
    """Pick the schema of one media type: JSON when present, else the first."""
    if content is None:
        return None
    content = _mapping(content, f"{label}: 'content'")
    if not content:
        return None
    media = "application/json" if "application/json" in content else sorted(content)[0]
    entry = _mapping(content[media], f"{label} {media}")
    return entry.get("schema")


def _request_schema(root: Mapping, operation: Mapping, label: str) -> object:
    body = operation.get("requestBody")
    if body is None:
        return None
    body = _mapping(_resolve(root, body, label), f"{label}: requestBody")
    return _media_schema(root, body.get("content"), f"{label} requestBody")


def _responses(root: Mapping, operation: Mapping, label: str) -> dict[str, object]:
    """Map each status code of ``operation`` to its response schema (or None)."""
    raw = operation.get("responses")
    if raw is None:
        return {}
    raw = _mapping(raw, f"{label}: 'responses'")
    result: dict[str, object] = {}
    for status, response in raw.items():
        response = _mapping(_resolve(root, response, f"{label} {status}"), f"{label} {status}")
        result[str(status)] = _media_schema(
            root, response.get("content"), f"{label} {status}"
        )
    return result


def _enum_change(base: frozenset | None, cand: frozenset | None) -> tuple[str, frozenset]:
    """Return ``("narrowed"|"widened"|"", changed_values)`` for two enums."""
    if base == cand or (base is None and cand is None):
        return "", frozenset()
    if base is None:
        return "narrowed", frozenset()
    if cand is None:
        return "widened", frozenset()
    removed = base - cand
    if removed:
        return "narrowed", removed
    if cand - base:
        return "widened", cand - base
    return "", frozenset()


def _sort_key(change: ChangeRecord) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.kind,
        change.subject or "",
        change.message,
    )


def _change(kind: str, breaking: bool, path: str, method: str | None,
            subject: str | None, message: str) -> ChangeRecord:
    return ChangeRecord(kind, breaking, path, method, subject, message)


def _compare_fields(
    out: list[ChangeRecord],
    path: str,
    method: str,
    side: str,
    base: Mapping[str, _Field],
    cand: Mapping[str, _Field],
    *,
    is_request: bool,
) -> None:
    """Compare flattened fields of one schema (request or response side)."""
    for key in sorted(cand):
        cand_required, cand_enum = cand[key]
        if key not in base:
            if is_request:
                if cand_required:
                    out.append(_change(
                        "required_field_added", True, path, method, key,
                        f"{method.upper()} {path}: request field {key!r} is now required"))
                else:
                    out.append(_change(
                        "request_field_added", False, path, method, key,
                        f"{method.upper()} {path}: optional request field {key!r} added"))
            else:
                out.append(_change(
                    "response_property_added", False, path, method, key,
                    f"{method.upper()} {path}: response property {key!r} added"))
            continue
        base_required, base_enum = base[key]
        if is_request and cand_required and not base_required:
            out.append(_change(
                "required_field_added", True, path, method, key,
                f"{method.upper()} {path}: request field {key!r} became required"))
        direction, values = _enum_change(base_enum, cand_enum)
        if direction == "narrowed":
            shown = ", ".join(sorted(values)) if values else "constraint added"
            out.append(_change(
                "enum_narrowed", True, path, method, key,
                f"{method.upper()} {path}: {side} enum of {key!r} narrowed ({shown})"))
        elif direction == "widened":
            out.append(_change(
                "enum_widened", False, path, method, key,
                f"{method.upper()} {path}: {side} enum of {key!r} widened"))

    if not is_request:
        for key in sorted(set(base) - set(cand)):
            out.append(_change(
                "response_property_removed", True, path, method, key,
                f"{method.upper()} {path}: response property {key!r} was removed"))


def _compare_operation(
    out: list[ChangeRecord],
    root_old: Mapping,
    root_new: Mapping,
    path: str,
    method: str,
    old_op: Mapping,
    new_op: Mapping,
    old_params: dict,
    new_params: dict,
) -> None:
    route = f"{method.upper()} {path}"
    label = f"{route}"

    for (location, name) in sorted(new_params):
        required = new_params[(location, name)]
        subject = f"{location}:{name}"
        if (location, name) not in old_params:
            if required:
                out.append(_change(
                    "required_param_added", True, path, method, subject,
                    f"{route}: new required {location} parameter {name!r}"))
            else:
                out.append(_change(
                    "param_added", False, path, method, subject,
                    f"{route}: new optional {location} parameter {name!r}"))
        elif required and not old_params[(location, name)]:
            out.append(_change(
                "required_param_added", True, path, method, subject,
                f"{route}: {location} parameter {name!r} became required"))

    old_body = _request_schema(root_old, old_op, f"before {label}")
    new_body = _request_schema(root_new, new_op, f"after {label}")
    if old_body is not None and new_body is not None:
        _compare_fields(
            out, path, method, "request",
            _flatten(root_old, old_body, f"before {label} request"),
            _flatten(root_new, new_body, f"after {label} request"),
            is_request=True,
        )
    elif new_body is not None:
        _compare_fields(
            out, path, method, "request", {},
            _flatten(root_new, new_body, f"after {label} request"),
            is_request=True,
        )

    old_responses = _responses(root_old, old_op, f"before {label}")
    new_responses = _responses(root_new, new_op, f"after {label}")
    for status in sorted(set(old_responses) - set(new_responses)):
        out.append(_change(
            "response_status_removed", True, path, method, status,
            f"{route}: response status {status} was removed"))
    for status in sorted(set(new_responses) - set(old_responses)):
        out.append(_change(
            "response_status_added", False, path, method, status,
            f"{route}: response status {status} was added"))
    for status in sorted(set(old_responses) & set(new_responses)):
        old_schema = old_responses[status]
        new_schema = new_responses[status]
        if old_schema is None or new_schema is None:
            continue
        _compare_fields(
            out, path, method, f"response {status}",
            _flatten(root_old, old_schema, f"before {label} {status}"),
            _flatten(root_new, new_schema, f"after {label} {status}"),
            is_request=False,
        )


def compare_openapi(base: object, candidate: object) -> DiffReport:
    """Compare ``base`` with ``candidate`` and classify every change.

    Args:
        base: The previous spec, as a mapping or JSON text.
        candidate: The new spec, as a mapping or JSON text.

    Returns:
        A :class:`DiffReport` whose ``changes`` are sorted deterministically
        and whose ``has_breaking_changes`` is true when any change is breaking.
        Identical documents yield no changes and a false verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a document is not valid JSON or is malformed, or a
            ``$ref`` is non-local, unresolved or circular.
    """
    old_root = _load(base, "base")
    new_root = _load(candidate, "candidate")
    old_paths = _paths(old_root, "base")
    new_paths = _paths(new_root, "candidate")
    changes: list[ChangeRecord] = []

    for path in sorted(set(old_paths) - set(new_paths)):
        changes.append(_change("path_removed", True, path, None, None,
                               f"path {path} was removed"))
    for path in sorted(set(new_paths) - set(old_paths)):
        changes.append(_change("path_added", False, path, None, None,
                               f"path {path} was added"))

    for path in sorted(set(old_paths) & set(new_paths)):
        old_ops = _operations(old_root, old_paths[path], f"base {path}")
        new_ops = _operations(new_root, new_paths[path], f"candidate {path}")
        for method in sorted(set(old_ops) - set(new_ops), key=_METHOD_ORDER.get):
            changes.append(_change("method_removed", True, path, method, None,
                                   f"operation {method.upper()} {path} was removed"))
        for method in sorted(set(new_ops) - set(old_ops), key=_METHOD_ORDER.get):
            changes.append(_change("method_added", False, path, method, None,
                                   f"operation {method.upper()} {path} was added"))
        for method in sorted(set(old_ops) & set(new_ops), key=_METHOD_ORDER.get):
            old_item = _mapping(old_paths[path][method], f"base {path} {method}")
            new_item = _mapping(new_paths[path][method], f"candidate {path} {method}")
            _compare_operation(
                changes, old_root, new_root, path, method,
                old_item, new_item, old_ops[method], new_ops[method],
            )

    ordered = tuple(sorted(changes, key=_sort_key))
    return DiffReport(
        changes=ordered,
        has_breaking_changes=any(change.breaking for change in ordered),
    )
