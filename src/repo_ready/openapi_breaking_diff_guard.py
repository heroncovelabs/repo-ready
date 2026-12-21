"""Guard OpenAPI diffs against breaking changes to paths, request bodies and responses.

Pure standard library.  :func:`checkOpenApiBreakingDiff` compares an older
and a newer OpenAPI 3 (or Swagger 2) document, given as mappings, JSON text
or bytes, and returns an :class:`OpenApiDiffReport` holding one
:class:`OpenApiDiffFinding` per breaking change.  The guard protects the
contract a public repo or a private repo makes to its clients: a path that
used to work keeps working, and a request that used to be accepted is still
accepted.

The guard reports these breaking changes:

``path_removed``
    A path (or top-level webhook) that ``before`` declares and ``after``
    does not.  Its operations are not reported separately.  Paths are paired
    by shape: literal segments compare in lower case and template segments
    (``{id}``, ``{slug}``) compare as equal, so ``/users/{id}`` renamed to
    ``/users/{slug}`` is a kept path while ``/users/{id}`` renamed to
    ``/accounts/{id}`` is a removed path.
``operation_removed``
    An HTTP method that a kept path no longer declares.
``status_code_changed``
    A kept operation declared a status code that it no longer declares.
    Status codes come from the operation's ``responses`` object (keys such
    as ``"200"`` or the wildcard ``"2XX"``) and from its ``x-status-code``
    extension; a path item's ``responses`` and ``x-status-code`` count for
    every operation of the path that declares neither of its own.  A
    concrete code stays declared when it is listed or when a wildcard that
    covers it is declared on both sides.  New status codes are compatible.
``response_removed``
    A status code that had a response object before is no longer answered
    by any response object of the operation (unless its only response was a
    headers-only entry carrying ``x-include-status-code``).  Each response
    object in ``responses`` answers its key when that key is a concrete
    code, or the concrete codes in its own ``statusCode`` field instead.
``response_body_removed``
    A kept response lost its body: one of its media types (a key of
    ``content``) is gone, a kept media type no longer describes a schema, or
    a Swagger 2 ``schema`` is gone.
``response_field_removed``
    A response schema no longer declares a field (a ``properties`` entry),
    a response schema no longer requires a field it required before, or a
    Swagger 2 response ``headers`` entry is gone.
``response_field_type_changed``
    A kept response field changed its type in a way that is not a widening,
    or its schema is now reached through a different ``$ref`` chain (or
    through none) than before.
``response_field_enum_narrowed``
    A kept response field accepts fewer ``enum`` values than before.
``request_field_removed``
    A request schema no longer declares a field.  A caller that still sends
    the field fails validation under ``additionalProperties: false`` and has
    it dropped under the default, so both are reported.
``request_field_became_required``
    A field an existing caller may omit is now listed under ``required``,
    whether it was declared optionally before or is newly declared.
``request_field_type_changed``
    A request field changed its type without widening, or its schema is now
    reached through a different ``$ref`` chain (or through none).
``request_field_enum_narrowed``
    A request field accepts fewer ``enum`` values than before.
``request_constraint_tightened``
    ``pattern``, ``multipleOf``, ``uniqueItems`` or ``format`` was added or
    changed on a kept request field, or a bound was added or moved inward:
    ``minimum``, ``minLength``, ``minItems`` and ``minProperties`` may only
    go down and ``maximum``, ``maxLength``, ``maxItems`` and ``maxProperties``
    may only go up for a caller to remain accepted.
``request_body_required``
    An optional request body is now required.
``request_body_removed``
    An operation that had a request body before no longer accepts one.
``request_body_type_changed``
    A request body lost a media type.  A lost JSON media type (an
    ``application/json`` or ``+json`` name) is compatible when some JSON
    media type remains, because the same document re-serialised is still
    accepted.
``required_parameter_added``
    A kept operation now requires a parameter it used to accept without: a
    new required parameter or an optional one that became required.  Path
    parameters are always required.
``enum_removed``
    A kept parameter lost a value its ``enum`` used to accept.
``parameter_mode_changed``
    A kept parameter was removed or moved to another ``in`` location.

Only changes between ``before`` and ``after`` matter: a removal for a
declaration the old document never had is not reported, a new operation is
never breaking, and a removed status code is not reported again when the
whole operation is removed.  The documents are read only and are never
mutated.

Schemas are read through local ``$ref`` pointers (``#/components/schemas/...``
and ``#/definitions/...``), resolved in the document that holds the
reference; path items, parameters, responses and request bodies follow
local pointers too.  A reference that recurses back to a schema already
being expanded on the current path stops the walk at that level rather than
raising.  External pointers, unresolved pointers and reference cycles
outside that recursion raise ``ValueError``.  A branch where either side is
a boolean schema is not walked.

Findings are sorted by path, then method in :data:`HTTP_METHODS` order (a
missing method first), then kind in :data:`FINDING_KINDS` order, then
location, name and message, so the result depends only on the documents'
content and not on the order of their keys.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "FINDING_KINDS",
    "HTTP_METHODS",
    "OpenApiDiffFinding",
    "OpenApiDiffReport",
    "checkOpenApiBreakingDiff",
]

#: Kinds of breaking change, in the order they are reported for one operation.
FINDING_KINDS = (
    "path_removed",
    "operation_removed",
    "status_code_changed",
    "response_removed",
    "response_body_removed",
    "response_field_removed",
    "response_field_type_changed",
    "response_field_enum_narrowed",
    "request_field_removed",
    "request_field_became_required",
    "request_field_type_changed",
    "request_field_enum_narrowed",
    "request_constraint_tightened",
    "request_body_required",
    "request_body_removed",
    "request_body_type_changed",
    "required_parameter_added",
    "enum_removed",
    "parameter_mode_changed",
)
_KIND_ORDER: dict[str, int] = {
    kind: index for index, kind in enumerate(FINDING_KINDS)
}

#: HTTP methods a path item declares, in reporting order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER: dict[str, int] = {
    method: index for index, method in enumerate(HTTP_METHODS)
}

#: Path segments that name a JSON structure instead of a route literal.
_RESERVED_SEGMENTS = frozenset(
    ("content", "parameters", "properties", "requestbody", "responses", "schema")
)

_TEMPLATE_SEGMENT = re.compile(r"\{[^{}/]+\}")
_STATUS_KEY = re.compile(r"^[1-5](?:[0-9]{2}|[xX]{2})$")

_LOWER_BOUNDS = ("minimum", "minLength", "minItems", "minProperties")
_UPPER_BOUNDS = ("maximum", "maxLength", "maxItems", "maxProperties")
_EXACT_KEYWORDS = ("format", "multipleOf", "pattern", "uniqueItems")

_WILDCARD_SUFFIX = "xx"
_ANY_TYPE = "*"


@dataclass(frozen=True)
class OpenApiDiffFinding:
    """One breaking change between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, ``None`` for ``path_removed``.
    ``location`` is the parameter's ``in`` value for parameter findings, a
    media type for body findings that name one, the subject ``"request"`` or
    ``"response"`` for other body and schema findings, and ``None``
    otherwise.  ``name`` is the parameter name for parameter findings, the
    status code for status findings, and the dotted field path
    (``user.email``) for schema findings; ``None`` when not applicable.
    """

    kind: str
    path: str
    method: str | None
    location: str | None
    name: str | None
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """The breaking changes found by :func:`checkOpenApiBreakingDiff`."""

    findings: tuple[OpenApiDiffFinding, ...]

    @property
    def breaking(self) -> bool:
        """Whether the change breaks clients; an empty report is compatible."""
        return bool(self.findings)

    def to_dict(self) -> dict[str, object]:
        return {
            "breaking": self.breaking,
            "findings": [finding.to_dict() for finding in self.findings],
        }


class _Document:
    """A parsed document: its root JSON object and its role in messages."""

    __slots__ = ("root", "label")

    def __init__(self, root: Mapping, label: str) -> None:
        self.root = root
        self.label = label


class _Schema:
    """A schema resolved to a document, with the references being expanded.

    ``refs`` names the local reference pointers on the current path from the
    schema that started the walk, so a pointer met again stops the walk
    instead of expanding forever.
    """

    __slots__ = ("document", "node", "refs", "where")

    def __init__(
        self, document: _Document, node: object, refs: tuple[str, ...], where: str
    ) -> None:
        self.document = document
        self.node = node
        self.refs = refs
        self.where = where

    @property
    def recursive(self) -> bool:
        """Whether the schema stopped at a reference that was already open."""
        return isinstance(self.node, Mapping) and "$ref" in self.node

    def child(self, value: object, where: str) -> "_Schema":
        """Return ``value`` as a schema reached from this one."""
        return _follow(self.document, value, self.refs, where)


def _load(document: object, label: str) -> _Document:
    if isinstance(document, (str, bytes, bytearray)):
        try:
            document = json.loads(document)
        except ValueError as error:
            raise ValueError(f"{label} is not valid JSON: {error}") from None
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a JSON object, got {type(document).__name__}")
    return _Document(document, label)


def _pointer(document: _Document, ref: str, where: str) -> object:
    node: object = document.root
    for token in ref[2:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or token not in node:
            raise ValueError(f"{where}: unresolved $ref {ref!r}")
        node = node[token]
    return node


def _ref_pointer(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.startswith("#/"):
        raise ValueError(f"{where}: only local $ref pointers are supported, got {value!r}")
    return value


def _resolve_object(document: _Document, node: object, where: str) -> Mapping:
    """Follow local references until an object is reached, rejecting cycles."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = _ref_pointer(node["$ref"], where)
        if ref in seen:
            raise ValueError(f"{where}: circular $ref {ref!r}")
        seen.add(ref)
        node = _pointer(document, ref, where)
    if not isinstance(node, Mapping):
        raise ValueError(f"{where}: expected an object, got {node!r}")
    return node


def _as_object(document: _Document, node: object, where: str) -> Mapping:
    """Follow local references to an object, tolerating non-object values.

    A reference that resolves to something other than an object (or that
    stays a reference because it cycles) is treated as an empty object: it
    declares nothing, so the guard reports what it lost rather than raising.
    """
    try:
        return _resolve_object(document, node, where)
    except ValueError:
        if not isinstance(node, Mapping) or "$ref" not in node:
            raise
        return {}


def _follow(
    document: _Document, node: object, refs: tuple[str, ...], where: str
) -> _Schema:
    """Resolve ``node`` as a schema, adding each local reference to ``refs``.

    A reference already in ``refs`` recurses; ``_Schema.recursive`` is then
    true and comparisons skip that branch.
    """
    while isinstance(node, Mapping) and "$ref" in node:
        ref = _ref_pointer(node["$ref"], where)
        if ref in refs:
            return _Schema(document, node, refs, where)
        node = _pointer(document, ref, where)
        if not isinstance(node, (Mapping, bool)):
            raise ValueError(f"{where}: $ref {ref!r} does not name a schema")
        refs = (*refs, ref)
    if not isinstance(node, (Mapping, bool)):
        raise ValueError(f"{where}: schema must be an object or a boolean, got {node!r}")
    return _Schema(document, node, refs, where)


def _canonical(value: object) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    except TypeError:
        return repr(value)


def _status_code(value: object) -> str | None:
    """Return a response key as a lower-case status code or wildcard."""
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return None
    text = str(value).strip()
    if not _STATUS_KEY.match(text):
        return None
    return text.lower()


def _response_answer(key: str, response: object, label: str) -> set[str]:
    """Return the status codes one response object answers.

    A response answers its key when that key is a concrete code.  Its
    ``statusCode`` field, when present, names the concrete code(s) instead
    and overrides the key.
    """
    declared = response.get("statusCode") if isinstance(response, Mapping) else None
    if declared is None:
        return set() if _is_wildcard(key) else {key}
    entries = declared if isinstance(declared, list) else [declared]
    codes: set[str] = set()
    for entry in entries:
        code = _status_code(entry)
        if code is None or _is_wildcard(code):
            raise ValueError(f"{label}: statusCode value {entry!r} is not a concrete status code")
        codes.add(code)
    return codes


def _is_wildcard(code: str) -> bool:
    return code.endswith(_WILDCARD_SUFFIX)


def _shape(path: str) -> tuple[str, ...]:
    """Return the comparable shape of a path: lower-case literals, equal templates."""
    return tuple(
        "{}" if _TEMPLATE_SEGMENT.fullmatch(segment) else segment.lower()
        for segment in path.split("/")
    )


def _paths(document: _Document) -> dict[str, Mapping]:
    """Return the path items of a document's ``paths`` and ``webhooks``."""
    collected: dict[str, Mapping] = {}
    for section in ("paths", "webhooks"):
        declared = document.root.get(section)
        if declared is None:
            continue
        if not isinstance(declared, Mapping):
            raise ValueError(f"{document.label}: '{section}' must be an object")
        for path, item in declared.items():
            if section == "paths":
                if not isinstance(path, str) or not path.startswith("/"):
                    raise ValueError(f"{document.label}: path {path!r} must start with '/'")
                if any(
                    segment.lower() in _RESERVED_SEGMENTS
                    for segment in path.split("/")
                    if segment
                ):
                    continue
            elif not isinstance(path, str) or not path.strip():
                raise ValueError(f"{document.label}: webhook name {path!r} must be a non-empty string")
            else:
                path = "/" + path.lstrip("/")
            if not isinstance(item, Mapping):
                raise ValueError(f"{document.label}: path item {path!r} must be an object")
            collected.setdefault(
                path, _resolve_object(document, item, f"{document.label}: path item {path!r}")
            )
    return collected


def _operations(item: Mapping, label: str) -> dict[str, Mapping]:
    operations: dict[str, Mapping] = {}
    for method in HTTP_METHODS:
        operation = item.get(method)
        if operation is None:
            continue
        if not isinstance(operation, Mapping):
            raise ValueError(f"{label}: operation {method} must be an object")
        operations[method] = operation
    return operations


def _declared_codes(
    item: Mapping, operation: Mapping, label: str
) -> dict[str, object]:
    """Return the status codes an operation declares, each mapped to its response.

    The operation's ``responses`` and ``x-status-code`` apply when it declares
    either; otherwise the path item's ``responses`` and ``x-status-code`` are
    inherited.  A code declared only through ``x-status-code`` maps to ``None``.
    """
    own = "responses" in operation or "x-status-code" in operation
    source = operation if own else item
    codes: dict[str, object] = {}
    declared = source.get("responses")
    if declared is not None:
        if not isinstance(declared, Mapping):
            raise ValueError(f"{label}: 'responses' must be an object")
        for raw, response in declared.items():
            code = _status_code(raw)
            if code is None:
                raise ValueError(f"{label}: response key {raw!r} is not a status code")
            codes.setdefault(code, response)
    extension = source.get("x-status-code")
    if extension is not None:
        entries = [extension] if isinstance(extension, str) else extension
        if not isinstance(entries, list):
            raise ValueError(f"{label}: 'x-status-code' must be a string or an array")
        for raw in entries:
            code = _status_code(raw)
            if code is None:
                raise ValueError(f"{label}: 'x-status-code' entry {raw!r} is not a status code")
            codes.setdefault(code, None)
    return codes


def _is_json_media(media: str) -> bool:
    base = media.split(";", 1)[0].strip().lower()
    return base == "application/json" or base.endswith("+json")


def _content(response: Mapping, label: str) -> dict[str, Mapping]:
    """Return ``response['content']`` as a media-type map, empty when absent."""
    declared = response.get("content")
    if declared is None:
        return {}
    if not isinstance(declared, Mapping):
        raise ValueError(f"{label}: 'content' must be an object")
    result: dict[str, Mapping] = {}
    for media, entry in declared.items():
        if not isinstance(media, str):
            raise ValueError(f"{label}: media type {media!r} must be a string")
        if entry is None:
            entry = {}
        if not isinstance(entry, Mapping):
            raise ValueError(f"{label}: media type object {media!r} must be an object")
        result[media] = entry
    return result


def _parameter_map(
    document: _Document, declared: object, label: str
) -> dict[tuple[str, str], Mapping]:
    if declared is None:
        return {}
    if not isinstance(declared, list):
        raise ValueError(f"{label}: 'parameters' must be an array")
    result: dict[tuple[str, str], Mapping] = {}
    for entry in declared:
        parameter = _resolve_object(document, entry, label)
        name, location = parameter.get("name"), parameter.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(f"{label}: parameter needs string 'name' and 'in': {parameter!r}")
        result[(location, name)] = parameter
    return result


def _type_set(schema: _Schema) -> set[str]:
    """Return the JSON types a schema accepts; an absent ``type`` accepts all."""
    node = schema.node
    if not isinstance(node, Mapping):
        return {_ANY_TYPE}
    declared = node.get("type")
    if isinstance(declared, str):
        return {declared.strip().lower()}
    if (
        isinstance(declared, list)
        and declared
        and all(isinstance(item, str) for item in declared)
    ):
        return {item.strip().lower() for item in declared}
    return {_ANY_TYPE}


def _accepts(types: set[str], allowed: set[str]) -> bool:
    """Whether every type in ``types`` is accepted by ``allowed``."""
    if _ANY_TYPE in types or _ANY_TYPE in allowed:
        return True
    return all(
        name in allowed or (name == "integer" and "number" in allowed)
        for name in types
    )


def _type_text(types: set[str]) -> str:
    return "any type" if _ANY_TYPE in types else "/".join(sorted(types))


def _properties(schema: _Schema) -> dict[str, object]:
    node = schema.node
    if not isinstance(node, Mapping) or node.get("properties") is None:
        return {}
    properties = node["properties"]
    if not isinstance(properties, Mapping):
        raise ValueError(f"{schema.where}: 'properties' must be an object")
    return {str(name): value for name, value in properties.items()}


def _required_names(schema: _Schema) -> set[str]:
    node = schema.node
    if not isinstance(node, Mapping) or node.get("required") is None:
        return set()
    required = node["required"]
    if not isinstance(required, list):
        raise ValueError(f"{schema.where}: 'required' must be an array of field names")
    return {entry for entry in required if isinstance(entry, str)}


def _enum_values(schema: _Schema) -> list[str] | None:
    node = schema.node
    if not isinstance(node, Mapping) or "enum" not in node:
        return None
    values = node["enum"]
    if not isinstance(values, list):
        raise ValueError(f"{schema.where}: 'enum' must be an array")
    return sorted({_canonical(value) for value in values})


def _tightened_keyword(keyword: str, old: object, new: object) -> str | None:
    """Describe a bound or keyword that is stricter for callers, else ``None``."""
    if old == new or new is None:
        return None
    old_number = isinstance(old, (int, float)) and not isinstance(old, bool)
    new_number = isinstance(new, (int, float)) and not isinstance(new, bool)
    if keyword in _LOWER_BOUNDS or keyword in _UPPER_BOUNDS:
        if old is None:
            return f"{keyword} was added as {_canonical(new)}" if new_number else None
        if old_number and new_number:
            if keyword in _LOWER_BOUNDS and new > old:
                return f"{keyword} was raised from {_canonical(old)} to {_canonical(new)}"
            if keyword in _UPPER_BOUNDS and new < old:
                return f"{keyword} was lowered from {_canonical(old)} to {_canonical(new)}"
            return None
        return f"{keyword} changed from {_canonical(old)} to {_canonical(new)}"
    if keyword == "uniqueItems":
        return "now requires unique items" if new is True else None
    if keyword == "multipleOf":
        if old is None:
            return f"multipleOf was added as {_canonical(new)}"
        if old_number and new_number and old and new:
            # Every old multiple stays valid when the old value is a multiple
            # of the new one.
            if old % new == 0:
                return None
            return f"multipleOf changed from {_canonical(old)} to {_canonical(new)}"
    if keyword == "format":
        if not isinstance(new, str):
            return None
        if old is None:
            return f"format was added as {_canonical(new)}"
        if isinstance(old, str):
            if old.strip().lower() == new.strip().lower():
                return None
            return f"format changed from {_canonical(old)} to {_canonical(new)}"
    if old is None:
        return f"{keyword} was added as {_canonical(new)}"
    return f"{keyword} changed from {_canonical(old)} to {_canonical(new)}"


def _sort_key(finding: OpenApiDiffFinding) -> tuple[str, int, int, str, str, str]:
    return (
        finding.path,
        -1 if finding.method is None else _METHOD_ORDER.get(finding.method, len(HTTP_METHODS)),
        _KIND_ORDER.get(finding.kind, len(FINDING_KINDS)),
        finding.location or "",
        finding.name or "",
        finding.message,
    )


class _Checker:
    """Walks two documents in lockstep and records every breaking change."""

    def __init__(self) -> None:
        self.findings: list[OpenApiDiffFinding] = []
        self._seen: set[tuple] = set()

    def add(
        self,
        kind: str,
        path: str,
        method: str | None,
        location: str | None,
        name: str | None,
        message: str,
    ) -> None:
        key = (kind, path, method, location, name, message)
        if key in self._seen:
            return
        self._seen.add(key)
        self.findings.append(OpenApiDiffFinding(kind, path, method, location, name, message))

    # -- documents and paths -------------------------------------------------

    def compare_paths(self, before: _Document, after: _Document) -> None:
        old_paths = _paths(before)
        new_paths = _paths(after)
        old_by_shape: dict[tuple[str, ...], list[str]] = {}
        new_by_shape: dict[tuple[str, ...], list[str]] = {}
        for path in sorted(old_paths):
            old_by_shape.setdefault(_shape(path), []).append(path)
        for path in sorted(new_paths):
            new_by_shape.setdefault(_shape(path), []).append(path)
        for shape, old_group in old_by_shape.items():
            new_group = new_by_shape.get(shape)
            if new_group is None:
                for old_path in old_group:
                    self.add(
                        "path_removed", old_path, None, None, None,
                        f"path {old_path} was removed",
                    )
                continue
            for old_path, new_path in zip(old_group, new_group):
                self.compare_path(
                    old_path, old_paths[old_path], new_path, new_paths[new_path], before, after
                )

    def compare_path(
        self,
        old_path: str,
        old_item: Mapping,
        new_path: str,
        new_item: Mapping,
        before: _Document,
        after: _Document,
    ) -> None:
        old_operations = _operations(old_item, f"before {old_path}")
        new_operations = _operations(new_item, f"after {new_path}")
        for method in HTTP_METHODS:
            old_operation = old_operations.get(method)
            new_operation = new_operations.get(method)
            route = f"{method.upper()} {new_path}"
            if old_operation is None and new_operation is None:
                continue
            if old_operation is not None and new_operation is None:
                self.add(
                    "operation_removed", old_path, method, None, None,
                    f"operation {route} was removed",
                )
                continue
            if old_operation is None:
                # A new method on a kept path breaks nothing an existing
                # caller relies on; its declarations are only validated.
                _declared_codes(new_item, new_operation, f"after {route}")
                self.validate_operation(after, new_operation, f"after {route}")
                continue
            self.compare_operation(
                old_path, method, old_item, old_operation,
                new_item, new_operation, route, before, after,
            )

    # -- operations ----------------------------------------------------------

    def validate_operation(self, document: _Document, operation: Mapping, label: str) -> None:
        if operation.get("parameters") is not None:
            _parameter_map(document, operation["parameters"], label)
        body = operation.get("requestBody")
        if body is not None:
            if not isinstance(body, Mapping):
                raise ValueError(f"{label}: 'requestBody' must be an object")
            _content(_resolve_object(document, body, f"{label} requestBody"), f"{label} requestBody")

    def compare_operation(
        self,
        path: str,
        method: str,
        old_item: Mapping,
        old_operation: Mapping,
        new_item: Mapping,
        new_operation: Mapping,
        route: str,
        before: _Document,
        after: _Document,
    ) -> None:
        self.compare_status_codes(
            path, method, old_item, old_operation, new_item, new_operation, route
        )
        self.compare_responses(
            path, method, old_item, old_operation, new_item, new_operation, route, before, after
        )
        self.compare_parameters(
            path, method, old_item, old_operation, new_item, new_operation, route, before, after
        )
        self.compare_request_body(path, method, old_operation, new_operation, route, before, after)

    # -- status codes --------------------------------------------------------

    def compare_status_codes(
        self,
        path: str,
        method: str,
        old_item: Mapping,
        old_operation: Mapping,
        new_item: Mapping,
        new_operation: Mapping,
        route: str,
    ) -> None:
        old_codes = _declared_codes(old_item, old_operation, f"before {route}")
        new_codes = _declared_codes(new_item, new_operation, f"after {route}")
        for code in sorted(old_codes):
            if _is_wildcard(code) or code in new_codes:
                continue
            wildcard = code[0] + _WILDCARD_SUFFIX
            if wildcard in old_codes and wildcard in new_codes:
                continue
            self.add(
                "status_code_changed", path, method, None, code,
                f"operation {route} no longer declares status code {code}",
            )

    # -- parameters ----------------------------------------------------------

    def compare_parameters(
        self,
        path: str,
        method: str,
        old_item: Mapping,
        old_operation: Mapping,
        new_item: Mapping,
        new_operation: Mapping,
        route: str,
        before: _Document,
        after: _Document,
    ) -> None:
        old_parameters = {
            **_parameter_map(before, old_item.get("parameters"), f"before {route} path item"),
            **_parameter_map(before, old_operation.get("parameters"), f"before {route}"),
        }
        new_parameters = {
            **_parameter_map(after, new_item.get("parameters"), f"after {route} path item"),
            **_parameter_map(after, new_operation.get("parameters"), f"after {route}"),
        }
        old_locations: dict[str, list[str]] = {}
        for location, name in old_parameters:
            old_locations.setdefault(name, []).append(location)
        new_locations: dict[str, list[str]] = {}
        for location, name in new_parameters:
            new_locations.setdefault(name, []).append(location)

        for (location, name), old_param in sorted(old_parameters.items()):
            new_param = new_parameters.get((location, name))
            if new_param is None:
                if name in new_locations:
                    for new_location in sorted(new_locations[name]):
                        self.add(
                            "parameter_mode_changed", path, method, location, name,
                            f"operation {route} parameter {name!r} moved from {location} to {new_location}",
                        )
                else:
                    self.add(
                        "parameter_mode_changed", path, method, location, name,
                        f"operation {route} no longer declares {location} parameter {name!r}",
                    )
                continue
            if _is_required(new_param) and not _is_required(old_param):
                self.add(
                    "required_parameter_added", path, method, location, name,
                    f"operation {route} now requires {location} parameter {name!r}",
                )
            self.compare_parameter_schema(
                path, method, location, name, route, old_param, new_param, before, after
            )

        for (location, name), old_param in sorted(old_parameters.items()):
            if (location, name) not in new_parameters:
                self._validate_parameter_schema(old_param, before, f"before {route} parameter {name!r}")

        for (location, name), new_param in sorted(new_parameters.items()):
            if location == "path" or (location, name) in old_parameters or name in old_locations:
                continue
            if _is_required(new_param):
                self.add(
                    "required_parameter_added", path, method, location, name,
                    f"operation {route} now requires {location} parameter {name!r}",
                )

    def compare_parameter_schema(
        self,
        path: str,
        method: str,
        location: str,
        name: str,
        route: str,
        old_param: Mapping,
        new_param: Mapping,
        before: _Document,
        after: _Document,
    ) -> None:
        old_schema = old_param.get("schema")
        new_schema = new_param.get("schema")
        if isinstance(old_schema, bool) or isinstance(new_schema, bool):
            return
        if old_schema is None:
            if new_schema is not None:
                self.add(
                    "request_constraint_tightened", path, method, location, name,
                    f"operation {route} {location} parameter {name!r} is now constrained by a schema",
                )
            return
        old_value = _follow(before, old_schema, (), f"before {route} parameter {name!r}")
        if new_schema is None:
            return
        new_value = _follow(after, new_schema, (), f"after {route} parameter {name!r}")
        old_enum = _enum_values(old_value)
        new_enum = _enum_values(new_value)
        if old_enum is not None and new_enum is not None:
            removed = sorted(set(old_enum) - set(new_enum))
            if removed:
                self.add(
                    "enum_removed", path, method, location, name,
                    f"operation {route} {location} parameter {name!r} no longer accepts enum values {', '.join(removed)}",
                )

    def _validate_parameter_schema(self, parameter: Mapping, document: _Document, where: str) -> None:
        schema = parameter.get("schema")
        if schema is not None and not isinstance(schema, bool):
            _follow(document, schema, (), where)

    # -- request body --------------------------------------------------------

    def compare_request_body(
        self,
        path: str,
        method: str,
        old_operation: Mapping,
        new_operation: Mapping,
        route: str,
        before: _Document,
        after: _Document,
    ) -> None:
        old_declared = old_operation.get("requestBody")
        new_declared = new_operation.get("requestBody")
        old_body = (
            _resolve_object(before, old_declared, f"before {route} requestBody")
            if old_declared is not None
            else None
        )
        new_body = (
            _resolve_object(after, new_declared, f"after {route} requestBody")
            if new_declared is not None
            else None
        )
        if old_body is None and new_body is None:
            return
        if old_body is not None and new_body is None:
            self.add(
                "request_body_removed", path, method, "request",
                None, f"operation {route} no longer accepts a request body",
            )
            return
        if new_body is None:
            return
        if new_body.get("required") is True and (
            old_body is None or old_body.get("required") is not True
        ):
            self.add(
                "request_body_required", path, method, "request", None,
                f"operation {route} request body is now required",
            )
        if old_body is None:
            _content(new_body, f"after {route} requestBody")
            return
        old_media = _content(old_body, f"before {route} requestBody")
        new_media = _content(new_body, f"after {route} requestBody")
        new_accepts_json = any(_is_json_media(media) for media in new_media)
        for media in sorted(old_media):
            if media in new_media:
                continue
            if _is_json_media(media) and new_accepts_json:
                continue
            self.add(
                "request_body_type_changed", path, method, media, None,
                f"operation {route} no longer accepts request body media type {media}",
            )
        for media in sorted(set(old_media) & set(new_media)):
            old_schema = old_media[media].get("schema")
            new_schema = new_media[media].get("schema")
            if isinstance(old_schema, bool) or isinstance(new_schema, bool):
                continue
            if new_schema is None:
                continue
            if old_schema is None:
                self.add(
                    "request_constraint_tightened", path, method, media, None,
                    f"operation {route} request body {media} is now constrained by a schema",
                )
                continue
            self.compare_request_object(
                _follow(before, old_schema, (), f"before {route} requestBody {media}"),
                _follow(after, new_schema, (), f"after {route} requestBody {media}"),
                path, method, media, f"{route} request body {media}", "",
            )

    # -- responses -----------------------------------------------------------

    def compare_responses(
        self,
        path: str,
        method: str,
        old_item: Mapping,
        old_operation: Mapping,
        new_item: Mapping,
        new_operation: Mapping,
        route: str,
        before: _Document,
        after: _Document,
    ) -> None:
        old_declared = old_operation.get("responses")
        if old_declared is None:
            old_declared = old_item.get("responses")
        if old_declared is None:
            return
        new_declared = new_operation.get("responses")
        if new_declared is None:
            new_declared = new_item.get("responses")
        old_responses = _response_map(old_declared, f"before {route} responses")
        new_responses = _response_map(new_declared, f"after {route} responses")

        for key, old_response in sorted(old_responses.items()):
            new_response = new_responses.get(key)
            if new_response is not None:
                if isinstance(old_response, Mapping) and isinstance(new_response, Mapping):
                    self.compare_response(
                        path, method, key, route, old_response, new_response, before, after
                    )
                continue
            if _is_wildcard(key):
                # A wildcard key is a template, not a response of its own.
                continue
            new_answers = {
                answer
                for other, response in new_responses.items()
                for answer in _response_answer(other, response, f"after {route}")
            }
            if key in new_answers:
                continue
            self.add(
                "response_removed", path, method, "status", key,
                f"operation {route} no longer declares a response for status code {key}",
            )

        # A response that changed key (a response re-keyed from a concrete
        # code to a wildcard, or a body moved from "default" to "200") keeps
        # its contract when both sides have exactly one response object.
        if len(old_responses) == 1 and len(new_responses) == 1:
            old_key, old_response = next(iter(old_responses.items()))
            new_key, new_response = next(iter(new_responses.items()))
            if (
                old_key != new_key
                and isinstance(old_response, Mapping)
                and isinstance(new_response, Mapping)
            ):
                self.compare_response(
                    path, method, new_key, route, old_response, new_response, before, after
                )

    def compare_response(
        self,
        path: str,
        method: str,
        code: str,
        route: str,
        old_response: Mapping,
        new_response: Mapping,
        before: _Document,
        after: _Document,
    ) -> None:
        old_obj = _as_object(before, old_response, f"before {route} response {code}")
        new_obj = _as_object(after, new_response, f"after {route} response {code}")
        old_media = _content(old_obj, f"before {route} response {code}")
        new_media = _content(new_obj, f"after {route} response {code}")
        if old_media and not new_media:
            self.add(
                "response_body_removed", path, method, "response", code,
                f"response {code} of operation {route} no longer returns a body",
            )
        else:
            for media in sorted(old_media):
                if media not in new_media:
                    self.add(
                        "response_body_removed", path, method, "response", code,
                        f"response {code} of operation {route} no longer returns {media}",
                    )
        for media in sorted(set(old_media) & set(new_media)):
            old_schema = old_media[media].get("schema")
            new_schema = new_media[media].get("schema")
            if isinstance(old_schema, bool) or isinstance(new_schema, bool):
                continue
            if new_schema is None and old_schema is not None:
                self.add(
                    "response_body_removed", path, method, media, code,
                    f"response {code} of operation {route} no longer describes a schema for {media}",
                )
                continue
            if old_schema is None or new_schema is None:
                continue
            self.compare_response_schema(
                _follow(before, old_schema, (), f"before {route} response {code} {media}"),
                _follow(after, new_schema, (), f"after {route} response {code} {media}"),
                path, method, code, route, media, "",
            )
        if not old_media and not new_media:
            old_schema = old_obj.get("schema")
            new_schema = new_obj.get("schema")
            if isinstance(old_schema, bool) or isinstance(new_schema, bool):
                pass
            elif old_schema is not None and new_schema is None:
                self.add(
                    "response_body_removed", path, method, "response", code,
                    f"response {code} of operation {route} no longer returns a body",
                )
            elif old_schema is not None and new_schema is not None:
                self.compare_response_schema(
                    _follow(before, old_schema, (), f"before {route} response {code}"),
                    _follow(after, new_schema, (), f"after {route} response {code}"),
                    path, method, code, route, "response", "",
                )
        old_headers = old_obj.get("headers")
        new_headers = new_obj.get("headers")
        if isinstance(old_headers, Mapping) and isinstance(new_headers, Mapping):
            for name in sorted(set(old_headers) - set(new_headers)):
                self.add(
                    "response_field_removed", path, method, "header", str(name),
                    f"response {code} of operation {route} no longer declares header {name!r}",
                )

    # -- response schemas ----------------------------------------------------

    def compare_response_schema(
        self,
        old_schema: _Schema,
        new_schema: _Schema,
        path: str,
        method: str,
        code: str,
        route: str,
        location: str,
        prefix: str,
    ) -> None:
        if old_schema.recursive or new_schema.recursive:
            return
        old_node, new_node = old_schema.node, new_schema.node
        if not isinstance(old_node, Mapping) or not isinstance(new_node, Mapping):
            return
        if old_schema.refs != new_schema.refs:
            # The schema is now reached through a different local reference
            # (or through none), so its fields may have moved too.
            target = new_schema.refs[-1] if new_schema.refs else None
            self._schema_reference_changed(
                path, method, route, code, location, prefix, target
            )
            return
        if _canonical(old_node) == _canonical(new_node):
            return
        old_props = _properties(old_schema)
        new_props = _properties(new_schema)
        old_required = _required_names(old_schema)
        new_required = _required_names(new_schema)
        if not prefix and not old_props and not new_props and (
            "properties" not in old_node and "properties" not in new_node
        ):
            self._compare_response_root(
                old_schema, new_schema, path, method, code, route, location, prefix
            )
            return
        for name in sorted(set(old_props) - set(new_props)):
            field = prefix + name
            self.add(
                "response_field_removed", path, method, location, field,
                f"response {code} of operation {route} no longer declares field {field!r}",
            )
        for name in sorted(old_required - new_required):
            if name in old_props and name in new_props:
                field = prefix + name
                self.add(
                    "response_field_removed", path, method, location, field,
                    f"response {code} of operation {route} field {field!r} is no longer required",
                )
        for name in sorted(set(old_props) & set(new_props)):
            field = prefix + name
            self.compare_response_field(
                old_schema.child(old_props[name], f"{old_schema.where}/properties/{name}"),
                new_schema.child(new_props[name], f"{new_schema.where}/properties/{name}"),
                path, method, code, route, location, field,
            )

    def _compare_response_root(
        self,
        old_schema: _Schema,
        new_schema: _Schema,
        path: str,
        method: str,
        code: str,
        route: str,
        location: str,
        prefix: str,
    ) -> None:
        """Compare a response schema that is not an object with fields."""
        old_types = _type_set(old_schema)
        new_types = _type_set(new_schema)
        if not _accepts(old_types, new_types):
            self.add(
                "response_field_type_changed", path, method, location, None,
                f"response {code} of operation {route} changed type from {_type_text(old_types)} to {_type_text(new_types)}",
            )
        old_node = old_schema.node if isinstance(old_schema.node, Mapping) else {}
        new_node = new_schema.node if isinstance(new_schema.node, Mapping) else {}
        old_items = old_node.get("items")
        new_items = new_node.get("items")
        if (
            old_items is not None
            and new_items is not None
            and not isinstance(old_items, bool)
            and not isinstance(new_items, bool)
        ):
            self.compare_response_field(
                old_schema.child(old_items, f"{old_schema.where}/items"),
                new_schema.child(new_items, f"{new_schema.where}/items"),
                path, method, code, route, location, "[]",
            )

    def _schema_reference_changed(
        self,
        path: str,
        method: str,
        route: str,
        code: str,
        location: str,
        prefix: str,
        ref: str | None,
    ) -> None:
        field = prefix.rstrip(".") or None
        target = f" into {ref!r}" if ref else ""
        if field is None:
            message = f"response {code} of operation {route} changed its schema reference{target}"
        else:
            message = (
                f"response {code} of operation {route} field {field!r}"
                f" changed its schema reference{target}"
            )
        self.add("response_field_type_changed", path, method, location, field, message)

    def compare_response_field(
        self,
        old_prop: _Schema,
        new_prop: _Schema,
        path: str,
        method: str,
        code: str,
        route: str,
        location: str,
        field: str,
    ) -> None:
        if old_prop.recursive or new_prop.recursive:
            return
        if old_prop.refs != new_prop.refs:
            target = new_prop.refs[-1] if new_prop.refs else None
            self.add(
                "response_field_type_changed", path, method, location, field,
                f"response {code} of operation {route} field {field!r} changed its schema reference"
                + (f" into {target!r}" if target else ""),
            )
            return
        old_types = _type_set(old_prop)
        new_types = _type_set(new_prop)
        if not _accepts(old_types, new_types):
            self.add(
                "response_field_type_changed", path, method, location, field,
                f"response {code} of operation {route} field {field!r} changed type from {_type_text(old_types)} to {_type_text(new_types)}",
            )
        old_enum = _enum_values(old_prop)
        new_enum = _enum_values(new_prop)
        if old_enum is not None and new_enum is not None:
            removed = sorted(set(old_enum) - set(new_enum))
            if removed:
                self.add(
                    "response_field_enum_narrowed", path, method, location, field,
                    f"response {code} of operation {route} field {field!r} no longer accepts enum values {', '.join(removed)}",
                )
        if isinstance(old_prop.node, Mapping) and isinstance(new_prop.node, Mapping):
            if "properties" in old_prop.node or "properties" in new_prop.node:
                self.compare_response_schema(
                    old_prop, new_prop, path, method, code, route, location, field + "."
                )
            old_items = old_prop.node.get("items")
            new_items = new_prop.node.get("items")
            if (
                old_items is not None
                and new_items is not None
                and not isinstance(old_items, bool)
                and not isinstance(new_items, bool)
            ):
                self.compare_response_field(
                    old_prop.child(old_items, f"{old_prop.where}/items"),
                    new_prop.child(new_items, f"{new_prop.where}/items"),
                    path, method, code, route, location, field + "[]",
                )

    # -- request schemas -----------------------------------------------------

    def compare_request_object(
        self,
        old_schema: _Schema,
        new_schema: _Schema,
        path: str,
        method: str,
        location: str | None,
        route: str,
        prefix: str,
    ) -> None:
        """Compare an object schema of a request body."""
        if old_schema.recursive or new_schema.recursive:
            return
        old_node, new_node = old_schema.node, new_schema.node
        if not isinstance(old_node, Mapping) or not isinstance(new_node, Mapping):
            return
        if old_schema.refs != new_schema.refs:
            self.add(
                "request_field_type_changed", path, method, location, prefix.rstrip(".") or None,
                f"{route} schema reference changed",
            )
            return
        if _canonical(old_node) == _canonical(new_node):
            return
        old_props = _properties(old_schema)
        new_props = _properties(new_schema)
        old_required = _required_names(old_schema)
        new_required = _required_names(new_schema)
        for field_name in sorted(set(old_props) - set(new_props)):
            self.add(
                "request_field_removed", path, method, location, prefix + field_name,
                f"{route} no longer accepts field {prefix + field_name!r}",
            )
        for field_name in sorted(set(new_props) - set(old_props)):
            if field_name in new_required and field_name not in old_required:
                self.add(
                    "request_field_became_required", path, method, location, prefix + field_name,
                    f"{route} adds required field {prefix + field_name!r}",
                )
        for field_name in sorted(set(old_props) & set(new_props)):
            field = prefix + field_name
            if field_name in new_required and field_name not in old_required:
                self.add(
                    "request_field_became_required", path, method, location, field,
                    f"{route} now requires field {field!r}",
                )
            self.compare_request_field(
                old_schema.child(old_props[field_name], f"{old_schema.where}/properties/{field_name}"),
                new_schema.child(new_props[field_name], f"{new_schema.where}/properties/{field_name}"),
                path, method, location, field, route,
            )
        if not old_props and not new_props and not (
            "properties" in old_node or "properties" in new_node
        ):
            self.compare_request_field(old_schema, new_schema, path, method, location, None, route)

    def compare_request_field(
        self,
        old_field: _Schema,
        new_field: _Schema,
        path: str,
        method: str,
        location: str | None,
        field: str | None,
        route: str,
    ) -> None:
        if old_field.recursive or new_field.recursive:
            return
        if old_field.refs != new_field.refs:
            self.add(
                "request_field_type_changed", path, method, location, field,
                _field_message(route, field, "changed its schema reference"),
            )
            return
        old_types = _type_set(old_field)
        new_types = _type_set(new_field)
        if not _accepts(old_types, new_types):
            self.add(
                "request_field_type_changed", path, method, location, field,
                _field_message(route, field, f"changed type from {_type_text(old_types)} to {_type_text(new_types)}"),
            )
        old_enum = _enum_values(old_field)
        new_enum = _enum_values(new_field)
        if old_enum is not None and new_enum is not None:
            removed = sorted(set(old_enum) - set(new_enum))
            if removed:
                self.add(
                    "request_field_enum_narrowed", path, method, location, field,
                    _field_message(route, field, f"no longer accepts enum values {', '.join(removed)}"),
                )
        old_node = old_field.node if isinstance(old_field.node, Mapping) else {}
        new_node = new_field.node if isinstance(new_field.node, Mapping) else {}
        for keyword in (*_LOWER_BOUNDS, *_UPPER_BOUNDS, *_EXACT_KEYWORDS):
            description = _tightened_keyword(keyword, old_node.get(keyword), new_node.get(keyword))
            if description is not None:
                self.add(
                    "request_constraint_tightened", path, method, location, field,
                    _field_message(route, field, description),
                )
        old_items = old_node.get("items")
        new_items = new_node.get("items")
        if (
            old_items is not None
            and new_items is not None
            and not isinstance(old_items, bool)
            and not isinstance(new_items, bool)
        ):
            self.compare_request_field(
                old_field.child(old_items, f"{old_field.where}/items"),
                new_field.child(new_items, f"{new_field.where}/items"),
                path, method, location, (field + "[]") if field else None, route,
            )
        if "properties" in old_node or "properties" in new_node:
            self.compare_request_object(
                old_field, new_field, path, method, location, route,
                (field + ".") if field else "",
            )
        old_additional = old_node.get("additionalProperties")
        new_additional = new_node.get("additionalProperties")
        if isinstance(old_additional, Mapping) and isinstance(new_additional, Mapping):
            self.compare_request_field(
                old_field.child(old_additional, f"{old_field.where}/additionalProperties"),
                new_field.child(new_additional, f"{new_field.where}/additionalProperties"),
                path, method, location, (field + ".*") if field else None, route,
            )


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _field_message(route: str, field: str | None, text: str) -> str:
    if field is None:
        return f"{route} {text}"
    return f"{route} field {field!r} {text}"


def _response_map(declared: object, label: str) -> dict[str, object]:
    if declared is None:
        return {}
    if not isinstance(declared, Mapping):
        raise ValueError(f"{label}: 'responses' must be an object")
    result: dict[str, object] = {}
    for raw, response in declared.items():
        key = _status_code(raw)
        if key is None:
            raise ValueError(f"{label}: response key {raw!r} is not a status code")
        if isinstance(response, Mapping) and response.get("x-include-status-code") is True:
            # A headers-only descriptor of a status code; it answers no code.
            continue
        result.setdefault(key, response)
    return result


def checkOpenApiBreakingDiff(before: object, after: object) -> OpenApiDiffReport:
    """Return the breaking changes from OpenAPI document ``before`` to ``after``.

    Args:
        before: The previous document, as a mapping, JSON text or bytes.
        after: The new document, as a mapping, JSON text or bytes.

    Returns:
        An :class:`OpenApiDiffReport`; ``report.breaking`` is false when
        ``after`` is compatible with ``before``.

    Raises:
        TypeError: When a document is not a JSON object (a mapping, or text
            that parses to one).
        ValueError: When a document is not valid JSON, its ``paths``,
            ``webhooks``, a path item, an operation, a ``responses`` object,
            a schema or a parameter is malformed, or a ``$ref`` is not local,
            cannot be resolved or is circular.
    """
    checker = _Checker()
    before_doc = _load(before, "before")
    after_doc = _load(after, "after")
    checker.compare_paths(before_doc, after_doc)
    return OpenApiDiffReport(tuple(sorted(checker.findings, key=_sort_key)))
