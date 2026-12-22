"""MobileEnv's HTTP: one call with its answer bounded and no redirect followed, its JSON,
a failed answer as a MobileEnvError, when a call goes again under its key, and the shapes both answers carry (a
reset's launch result, an AX element).
Stdlib only.
"""

from __future__ import annotations

import dataclasses
import http.client
import json
import urllib.error
import urllib.request
from typing import Any, Mapping

from bearer import TOKEN_OPENER
from mobile_types import MobileEnvError

RETRY_BUDGET_S = 60.0  # the API's idempotency window: a retry after it may run the action again
RETRYABLE = (502, 503, 504)  # a gateway's or a host's moment: the same call again succeeds
# An answer is read this far at most: the live runs' screenshots were 103 KB at most, so this
# leaves a full-size one and a full tree room and stops a body that never ends.
MAX_ANSWER = 32 << 20


@dataclasses.dataclass
class Answer:
    status: int
    body: bytes
    headers: Mapping[str, str]


def request(method: str, url: str, headers: Mapping[str, str], body: bytes | None, timeout: float,
            max_answer: int = MAX_ANSWER) -> Answer:
    req = urllib.request.Request(url, data=body, method=method, headers=dict(headers))
    try:
        with TOKEN_OPENER.open(req, timeout=timeout) as resp:  # the caller's own base URL
            body = resp.read(max_answer)
            if resp.length and len(body) < max_answer:  # read(amt) returns a body cut short of its Content-Length
                raise ConnectionError(f"the answer was cut after {len(body)} bytes")
            return Answer(resp.status, body, dict(resp.headers.items()))
    except urllib.error.HTTPError as e:
        with e:
            try:
                body = e.read(MAX_ANSWER)
            except http.client.HTTPException:
                body = b""  # its status still answers; a cut body loses only its words
            return Answer(e.code, body, dict(e.headers.items()) if e.headers else {})
    except http.client.HTTPException as e:  # a chunked answer cut mid-body (IncompleteRead) is no OSError
        raise ConnectionError(f"the answer was cut: {e!r}") from e


def parse_json(body: bytes, where: str) -> Any:
    try:
        return json.loads(body) if body else {}
    except ValueError as e:
        raise MobileEnvError(f"{where}: the answer is not JSON: {body[:200]!r}") from e


def check_launch(steps: Any, where: str) -> None:
    """A reset's launch answers its result inside a 200: one not ok fails the reset."""
    s = steps[0] if isinstance(steps, list) and steps and isinstance(steps[0], dict) else {}
    if not s.get("ok"):
        raise MobileEnvError(f"{where}: the reset's launch failed: {s.get('error') or 'no result'} {s.get('detail', '')}"
                             .strip(), code=str(s.get("error") or ""))


def error_of(a: Answer, where: str) -> MobileEnvError:
    code, message, retry = "", a.body.decode("utf-8", "replace").strip()[:500], 0.0
    try:
        j = json.loads(a.body)
        if isinstance(j, dict):  # the API's ErrorBody: {error, code?, retryAfterS?}
            code = str(j.get("code") or "")
            message = str(j.get("error") or message)
            retry = float(j.get("retryAfterS") or 0)
    except (ValueError, TypeError):
        pass
    if not retry:
        retry = _seconds(a.headers.get("Retry-After", ""))
    return MobileEnvError(f"{where}: {a.status} {code} {message}".strip(), a.status, code, retry)


def _seconds(v: str) -> float:
    try:
        return max(0.0, float(v))
    except ValueError:
        return 0.0  # an HTTP date, which no DraftVM route sends: the caller's own backoff


def element(e: Mapping[str, Any], frame: dict[str, int]) -> dict[str, Any]:
    """An AX element as the API gives it to a policy, its frame in screenshot pixels."""
    return {
        "ref": e.get("ref", ""), "id": e.get("id", ""), "role": e.get("role", ""), "label": e.get("label", ""),
        "value": e.get("value", ""), "disabled": bool(e.get("disabled")), "system": bool(e.get("system")),
        "frame": frame,
    }


def retry_wait(a: Answer | None, err: MobileEnvError) -> float | None:
    """Seconds to wait before the same call again under its key, or None when it is the caller's to act on: a cut
    connection, a 502, 503 or 504 (Retry-After when given), and a 409 not_ready carrying retryAfterS."""
    if a is None:
        return 0.0
    if a.status in RETRYABLE:
        return _seconds(a.headers.get("Retry-After", "0"))
    if a.status == 409 and err.code == "not_ready" and err.retry_after_s > 0:
        return err.retry_after_s
    return None
