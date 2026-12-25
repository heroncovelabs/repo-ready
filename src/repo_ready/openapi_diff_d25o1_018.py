"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` compares a ``base`` document with
a ``candidate`` across a subset of the specification:

* paths and their HTTP methods,
* operation parameters (path-level merged with operation-level, keyed by
  ``in`` and ``name``; path parameters are always required),
* request body schemas, per media type present in both documents,
* response status codes, and response schemas per media type.

Schemas are compared recursively through ``properties`` and ``items``; local
``$ref`` pointers are resolved and recursive schemas are visited once.

Breaking changes (:data:`BREAKING`):

``path_removed``, ``method_removed``
    An endpoint the base declares and the candidate does not.
``required_parameter_added``, ``parameter_became_required``
    A parameter the candidate requires that the base did not.
``request_field_required_added``, ``request_field_became_required``
    A request schema property clients must now send.
``response_field_removed``
    A response schema property clients may rely on.
``response_status_removed``
    A response status code the candidate no longer documents.
``enum_narrowed``
    A schema whose ``enum`` lost values or gained an ``enum`` restriction.
``type_changed``
    A schema whose ``type`` changed.

Non-breaking changes (:data:`NON_BREAKING`) are the additive counterparts:
``path_added``, ``method_added``, ``optional_parameter_added``,
``request_field_optional_added``, ``request_field_removed``,
``response_field_added``, ``response_status_added`` and ``enum_widened``.

Changes are sorted by path, method (in :data:`HTTP_METHODS` order, path-level
changes first), location, kind and message, so the result depends only on the
documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ApiChange",
    "DiffReport",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ApiChange:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level changes.
    ``location`` names what changed inside the operation, for example
    ``parameters.query.limit``, ``requestBody.application/json.address.city``
    or ``responses.200.application/json.items[].id``; it is ``""`` for
    endpoint-level changes.
    """

    path: str
    method: str
    location: str
    kind: str
    severity: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class DiffReport:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.severity == BREAKING for change in self.changes)

    @property
    def breaking(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.severity == BREAKING)

    @property
    def non_breaking(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.severity == NON_BREAKING)


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


def _resolve(document: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"circular $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolved $ref {ref!r}")
            node = node[token]
    return node


def _content(document: Mapping, body: object) -> Mapping:
    """Return the ``content`` media-type map of a request body or response."""
    return _mapping(_mapping(_resolve(document, body)).get("content"))


def _responses(operation: Mapping) -> dict[str, object]:
    """Map an operation's status codes, as strings, to their responses."""
    return {str(code): body for code, body in _mapping(operation.get("responses")).items()}


def _sort_key(change: ApiChange) -> tuple:
    return (
        change.path,
        _METHOD_ORDER.get(change.method, -1),
        change.location,
        change.kind,
        change.message,
    )


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(
        self, severity: str, kind: str, path: str, method: str, location: str, message: str
    ) -> None:
        self.changes.append(ApiChange(path, method, location, kind, severity, message))

    def paths(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(old_paths) - set(new_paths)):
            self.add(BREAKING, "path_removed", path, "", "", f"path {path} was removed")
        for path in sorted(set(new_paths) - set(old_paths)):
            self.add(NON_BREAKING, "path_added", path, "", "", f"path {path} was added")
        for path in sorted(set(old_paths) & set(new_paths)):
            self.methods(path, _mapping(old_paths[path]), _mapping(new_paths[path]))

    def methods(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            old_op, new_op = old_item.get(method), new_item.get(method)
            if old_op is None and new_op is None:
                continue
            if new_op is None:
                self.add(BREAKING, "method_removed", path, method, "", f"{route} was removed")
            elif old_op is None:
                self.add(NON_BREAKING, "method_added", path, method, "", f"{route} was added")
            else:
                old_op, new_op = _mapping(old_op), _mapping(new_op)
                self.parameters(path, method, old_item, old_op, new_item, new_op)
                self.request_body(path, method, old_op, new_op)
                self.responses(path, method, old_op, new_op)

    def _effective_parameters(
        self, document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared if isinstance(declared, list) else ():
                parameter = _mapping(_resolve(document, entry))
                name, location = parameter.get("name"), parameter.get("in")
                if isinstance(name, str) and isinstance(location, str):
                    result[(location, name)] = parameter
        return result

    def parameters(
        self,
        path: str,
        method: str,
        old_item: Mapping,
        old_op: Mapping,
        new_item: Mapping,
        new_op: Mapping,
    ) -> None:
        old_params = self._effective_parameters(self.base, old_item, old_op)
        new_params = self._effective_parameters(self.candidate, new_item, new_op)

        def required(key: tuple[str, str], parameter: Mapping) -> bool:
            return key[0] == "path" or parameter.get("required") is True

        for key in sorted(new_params):
            location, name = key
            where = f"parameters.{location}.{name}"
            new_required = required(key, new_params[key])
            if key not in old_params:
                if new_required:
                    self.add(
                        BREAKING, "required_parameter_added", path, method, where,
                        f"new required {location} parameter {name!r}",
                    )
                else:
                    self.add(
                        NON_BREAKING, "optional_parameter_added", path, method, where,
                        f"new optional {location} parameter {name!r}",
                    )
                continue
            if new_required and not required(key, old_params[key]):
                self.add(
                    BREAKING, "parameter_became_required", path, method, where,
                    f"{location} parameter {name!r} is now required",
                )
            self.schema(
                path, method, where,
                old_params[key].get("schema"), new_params[key].get("schema"),
                request=True, active=frozenset(),
            )

    def request_body(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old_content = _content(self.base, old_op.get("requestBody"))
        new_content = _content(self.candidate, new_op.get("requestBody"))
        for media in sorted(set(old_content) & set(new_content)):
            self.schema(
                path, method, f"requestBody.{media}",
                _mapping(old_content[media]).get("schema"),
                _mapping(new_content[media]).get("schema"),
                request=True, active=frozenset(),
            )

    def responses(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old_responses = _responses(old_op)
        new_responses = _responses(new_op)
        for code in sorted(set(old_responses) - set(new_responses)):
            self.add(
                BREAKING, "response_status_removed", path, method, f"responses.{code}",
                f"response status {code} was removed",
            )
        for code in sorted(set(new_responses) - set(old_responses)):
            self.add(
                NON_BREAKING, "response_status_added", path, method, f"responses.{code}",
                f"response status {code} was added",
            )
        for code in sorted(set(old_responses) & set(new_responses)):
            old_content = _content(self.base, old_responses[code])
            new_content = _content(self.candidate, new_responses[code])
            for media in sorted(set(old_content) & set(new_content)):
                self.schema(
                    path, method, f"responses.{code}.{media}",
                    _mapping(old_content[media]).get("schema"),
                    _mapping(new_content[media]).get("schema"),
                    request=False, active=frozenset(),
                )

    def schema(
        self,
        path: str,
        method: str,
        where: str,
        old: object,
        new: object,
        *,
        request: bool,
        active: frozenset,
    ) -> None:
        old, new = _resolve(self.base, old), _resolve(self.candidate, new)
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return
        visit = (id(old), id(new))
        if visit in active:
            return
        active = active | {visit}

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(
                BREAKING, "type_changed", path, method, where,
                f"type changed from {old_type!r} to {new_type!r}",
            )
        self._enum(path, method, where, old.get("enum"), new.get("enum"))

        old_props, new_props = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(set(new_props) - set(old_props)):
            field = f"{where}.{name}"
            if not request:
                self.add(
                    NON_BREAKING, "response_field_added", path, method, field,
                    f"response field {name!r} was added",
                )
            elif name in new_required:
                self.add(
                    BREAKING, "request_field_required_added", path, method, field,
                    f"new required request field {name!r}",
                )
            else:
                self.add(
                    NON_BREAKING, "request_field_optional_added", path, method, field,
                    f"new optional request field {name!r}",
                )
        for name in sorted(set(old_props) - set(new_props)):
            field = f"{where}.{name}"
            if request:
                self.add(
                    NON_BREAKING, "request_field_removed", path, method, field,
                    f"request field {name!r} was removed",
                )
            else:
                self.add(
                    BREAKING, "response_field_removed", path, method, field,
                    f"response field {name!r} was removed",
                )
        for name in sorted(set(old_props) & set(new_props)):
            field = f"{where}.{name}"
            if request and name in new_required and name not in old_required:
                self.add(
                    BREAKING, "request_field_became_required", path, method, field,
                    f"request field {name!r} is now required",
                )
            self.schema(
                path, method, field, old_props[name], new_props[name],
                request=request, active=active,
            )

        if "items" in old and "items" in new:
            self.schema(
                path, method, f"{where}[]", old["items"], new["items"],
                request=request, active=active,
            )

    def _enum(self, path: str, method: str, where: str, old: object, new: object) -> None:
        if not isinstance(new, list):
            if isinstance(old, list):
                self.add(
                    NON_BREAKING, "enum_widened", path, method, where,
                    "enum restriction was removed",
                )
            return
        if not isinstance(old, list):
            self.add(BREAKING, "enum_narrowed", path, method, where, "enum restriction was added")
            return
        removed = [value for value in old if value not in new]
        added = [value for value in new if value not in old]
        if removed:
            self.add(
                BREAKING, "enum_narrowed", path, method, where,
                f"enum values removed: {', '.join(map(repr, removed))}",
            )
        if added:
            self.add(
                NON_BREAKING, "enum_widened", path, method, where,
                f"enum values added: {', '.join(map(repr, added))}",
            )


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffReport:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The current document, as a mapping (for example from
            :func:`json.loads`).
        candidate: The proposed document.

    Returns:
        A :class:`DiffReport` whose ``changes`` are sorted deterministically and
        whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, cannot be resolved or is
            circular.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.paths()
    return DiffReport(tuple(sorted(differ.changes, key=_sort_key)))
