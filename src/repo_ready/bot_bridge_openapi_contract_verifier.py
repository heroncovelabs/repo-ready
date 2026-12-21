"""Verify a Bot Bridge OpenAPI document against a required contract.

Pure standard library.  :func:`verify_bot_bridge_contract` checks that an
OpenAPI 3 document, as returned by :func:`json.loads` or given as JSON text,
declares every required endpoint and HTTP method, and that each such
operation documents an error response whose JSON body matches the error
envelope: an object schema with the required properties, each of the
expected type.

Local ``$ref`` pointers such as ``#/components/schemas/Error`` are resolved;
a reference cycle or an unresolvable pointer is reported as a violation and
never raises.  Findings are sorted by path, method, then kind, so the result
depends only on the inputs.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

__all__ = [
    "DEFAULT_ENVELOPE",
    "HTTP_METHODS",
    "VIOLATION_KINDS",
    "ContractReport",
    "ContractViolation",
    "RequiredEndpoint",
    "verify_bot_bridge_contract",
]

#: HTTP methods an OpenAPI path item may declare.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Violation kinds, in report order for one operation.
VIOLATION_KINDS = (
    "invalid_document",
    "missing_path",
    "missing_method",
    "missing_error_response",
    "invalid_error_envelope",
)
_KIND_ORDER = {kind: index for index, kind in enumerate(VIOLATION_KINDS)}
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

#: Default error envelope: property name -> JSON schema type.
DEFAULT_ENVELOPE: Mapping[str, str] = {"code": "string", "message": "string"}

_JSON_TYPES = frozenset(
    {"string", "integer", "number", "boolean", "object", "array", "null"}
)
_ERROR_STATUS = re.compile(r"^(default|[45][0-9]{2}|[45]XX)$", re.IGNORECASE)
_MAX_REF_DEPTH = 32


@dataclass(frozen=True)
class RequiredEndpoint:
    """A path and HTTP method the contract requires."""

    path: str
    method: str


@dataclass(frozen=True)
class ContractViolation:
    """One way the document departs from the contract."""

    kind: str
    path: str | None
    method: str | None
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ContractReport:
    """Outcome of a verification: ``ok`` is true when nothing was violated."""

    ok: bool
    checked: int
    violations: tuple[ContractViolation, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "ok": self.ok,
            "checked": self.checked,
            "violations": [v.to_dict() for v in self.violations],
        }


def _load(document: object) -> Mapping | None:
    if isinstance(document, (str, bytes, bytearray)):
        try:
            document = json.loads(document)
        except ValueError:
            return None
    return document if isinstance(document, Mapping) else None


def _resolve(root: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers; raise ValueError when impossible."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"unsupported $ref {ref!r}")
        if ref in seen or len(seen) >= _MAX_REF_DEPTH:
            raise ValueError(f"$ref cycle at {ref}")
        seen.add(ref)
        target: object = root
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or part not in target:
                raise ValueError(f"unresolvable $ref {ref}")
            target = target[part]
        node = target
    return node


def _normalize_endpoints(endpoints: Sequence[object]) -> list[RequiredEndpoint]:
    if isinstance(endpoints, (str, bytes)) or not isinstance(endpoints, Sequence):
        raise TypeError("required_endpoints must be a sequence")
    result: dict[tuple[str, str], RequiredEndpoint] = {}
    for item in endpoints:
        if isinstance(item, RequiredEndpoint):
            path, method = item.path, item.method
        elif (
            isinstance(item, Sequence)
            and not isinstance(item, (str, bytes))
            and len(item) == 2
        ):
            path, method = item
        else:
            raise ValueError(f"invalid required endpoint: {item!r}")
        if not isinstance(path, str) or not path.startswith("/"):
            raise ValueError(f"endpoint path must start with '/': {path!r}")
        if not isinstance(method, str) or method.strip().lower() not in _METHOD_ORDER:
            raise ValueError(f"unsupported HTTP method: {method!r}")
        method = method.strip().lower()
        result[(path, method)] = RequiredEndpoint(path, method)
    return sorted(result.values(), key=lambda e: (e.path, _METHOD_ORDER[e.method]))


def _validate_envelope(envelope: Mapping[str, str]) -> dict[str, str]:
    if not isinstance(envelope, Mapping):
        raise TypeError("envelope must be a mapping")
    for name, type_name in envelope.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"invalid envelope property name: {name!r}")
        if type_name not in _JSON_TYPES:
            raise ValueError(f"unsupported envelope type: {type_name!r}")
    return dict(envelope)


def _envelope_problem(
    root: Mapping, response: object, envelope: Mapping[str, str]
) -> str | None:
    try:
        response = _resolve(root, response)
        if not isinstance(response, Mapping):
            return "response is not an object"
        content = response.get("content")
        if not isinstance(content, Mapping):
            return "response has no content"
        media = content.get("application/json")
        if not isinstance(media, Mapping):
            return "response has no application/json content"
        schema = _resolve(root, media.get("schema"))
        if not isinstance(schema, Mapping):
            return "response has no schema"
        if schema.get("type") != "object":
            return "schema type is not object"
        properties = schema.get("properties")
        if not isinstance(properties, Mapping):
            return "schema has no properties"
        required = schema.get("required")
        required_names = set(required) if isinstance(required, list) else set()
        problems: list[str] = []
        for name in sorted(envelope):
            if name not in properties:
                problems.append(f"missing property {name!r}")
                continue
            prop = _resolve(root, properties[name])
            actual = prop.get("type") if isinstance(prop, Mapping) else None
            if actual != envelope[name]:
                problems.append(
                    f"property {name!r} should be {envelope[name]}, found {actual}"
                )
            if name not in required_names:
                problems.append(f"property {name!r} is not required")
        return "; ".join(problems) if problems else None
    except ValueError as error:
        return str(error)


def verify_bot_bridge_contract(
    document: object,
    required_endpoints: Sequence[object],
    envelope: Mapping[str, str] = DEFAULT_ENVELOPE,
) -> ContractReport:
    """Check ``document`` against the required endpoints and error envelope.

    ``required_endpoints`` holds :class:`RequiredEndpoint` values or
    ``(path, method)`` pairs; methods are case-insensitive.  Raises
    ``TypeError`` or ``ValueError`` for malformed arguments, never for a
    malformed document, which is reported as ``invalid_document``.
    """
    endpoints = _normalize_endpoints(required_endpoints)
    wanted = _validate_envelope(envelope)
    root = _load(document)
    paths = root.get("paths") if root is not None else None
    if root is None or not isinstance(paths, Mapping):
        message = (
            "document is not a JSON object"
            if root is None
            else "document has no paths object"
        )
        violation = ContractViolation("invalid_document", None, None, message)
        return ContractReport(False, len(endpoints), (violation,))

    violations: list[ContractViolation] = []
    for endpoint in endpoints:
        try:
            item = _resolve(root, paths.get(endpoint.path))
        except ValueError:
            item = None
        if not isinstance(item, Mapping):
            violations.append(
                ContractViolation(
                    "missing_path", endpoint.path, None, "path is not declared"
                )
            )
            continue
        operation = item.get(endpoint.method)
        if not isinstance(operation, Mapping):
            violations.append(
                ContractViolation(
                    "missing_method",
                    endpoint.path,
                    endpoint.method,
                    "method is not declared",
                )
            )
            continue
        responses = operation.get("responses")
        errors = (
            sorted(
                ((str(c), r) for c, r in responses.items() if _ERROR_STATUS.match(str(c))),
                key=lambda pair: pair[0],
            )
            if isinstance(responses, Mapping)
            else []
        )
        if not errors:
            violations.append(
                ContractViolation(
                    "missing_error_response",
                    endpoint.path,
                    endpoint.method,
                    "no 4xx, 5xx or default response is declared",
                )
            )
            continue
        for code, response in errors:
            problem = _envelope_problem(root, response, wanted)
            if problem:
                violations.append(
                    ContractViolation(
                        "invalid_error_envelope",
                        endpoint.path,
                        endpoint.method,
                        f"response {code}: {problem}",
                    )
                )

    violations.sort(
        key=lambda v: (
            v.path or "",
            _METHOD_ORDER.get(v.method or "", -1),
            _KIND_ORDER[v.kind],
            v.message,
        )
    )
    return ContractReport(not violations, len(endpoints), tuple(violations))
